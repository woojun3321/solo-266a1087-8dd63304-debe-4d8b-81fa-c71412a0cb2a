"""Rejection-threshold trial evaluation (判废阈值试评).

A trainer opens a trial evaluation with a set of trial pieces that are
independent of the training set. Each piece carries its five original
features and the label already on record (``submitted_label``). At opening
the *complete model of the most recently finished training batch* is
snapshotted and every piece's scratch probability is computed once; later
training never touches the frozen scores.

A rejection rule is either:

* a threshold ``tau`` -- a piece is rejected (判废) iff ``score >= tau``;
  equal scores always get the same decision because candidate thresholds are
  exactly the distinct observed scores; or
* the explicit pass-all rule (全放行), which rejects nobody.

The quality inspector supplements authoritative labels (补标) by evaluation
id, in atomic batches: any invalid item rejects the whole batch. Pieces not
yet supplemented have unknown true labels and may complete in either class.

Adjudication (three outcomes, evaluated on one atomic label snapshot):

* ``qualified`` -- some rule stays within BOTH allowed counts (false rejects
  误剔 / missed scratches 漏检) for **every** possible completion of the
  pending labels. The rule and its two worst-case counts are returned.
* ``failed``     -- even the most favourable completion cannot make ANY rule
  meet both limits (不达标).
* ``pending``    -- otherwise: a rule may work for some completions but none
  is robust for all of them (待补标).
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .classifier import LogisticClassifier, ModelSnapshot
from .dataset import FEATURE_NAMES

VALID_LABELS = (0, 1)  # 0 = good (良品), 1 = scratch (划痕)

STATUS_QUALIFIED = "qualified"
STATUS_PENDING = "pending"
STATUS_FAILED = "failed"

RULE_THRESHOLD = "threshold"
RULE_PASS_ALL = "pass_all"


class TrialInvalid(Exception):
    """A request batch failed domain validation; nothing is applied."""

    def __init__(self, errors: list[dict]) -> None:
        super().__init__(f"invalid trial batch: {errors}")
        self.errors = errors


class TrialNotFound(KeyError):
    pass


class TrialConflict(Exception):
    """Client-supplied evaluation id already exists."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_features(raw: Any) -> dict[str, float]:
    """Accept the five features as the canonical name->value mapping or as a
    5-number list/tuple in ``FEATURE_NAMES`` order. Reject non-finite values
    and missing/wrong-length inputs with a TrialInvalid carrying errors."""
    if isinstance(raw, dict):
        missing = [name for name in FEATURE_NAMES if name not in raw]
        if missing:
            raise TrialInvalid([
                {"field": "features",
                 "error": f"missing feature keys: {missing}; expected {FEATURE_NAMES}"}
            ])
        out: dict[str, float] = {}
        for name in FEATURE_NAMES:
            value = raw[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TrialInvalid([
                    {"field": f"features.{name}", "error": "feature must be a number"}
                ])
            fv = float(value)
            if not math.isfinite(fv):
                raise TrialInvalid([
                    {"field": f"features.{name}", "error": "feature must be finite"}
                ])
            out[name] = fv
        return out
    if isinstance(raw, (list, tuple)):
        if len(raw) != len(FEATURE_NAMES):
            raise TrialInvalid([
                {"field": "features",
                 "error": f"a feature list must contain exactly {len(FEATURE_NAMES)} "
                          f"values in order {FEATURE_NAMES}; got {len(raw)}"}
            ])
        out = {}
        for name, value in zip(FEATURE_NAMES, raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TrialInvalid([
                    {"field": "features", "error": "feature values must be numbers"}
                ])
            fv = float(value)
            if not math.isfinite(fv):
                raise TrialInvalid([
                    {"field": "features", "error": "feature values must be finite"}
                ])
            out[name] = fv
        return out
    raise TrialInvalid([
        {"field": "features",
         "error": "features must be an object keyed by the five feature names "
                  f"{FEATURE_NAMES} or a list of five numbers"}
    ])


def coerce_label(value: Any) -> int:
    """Coerce a JSON-ish label to a plain int; domain validity is checked by
    the caller against VALID_LABELS."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return int(value)  # pydantic already types this as int; defensive


def scratch_probability(
    weights: tuple[float, ...], bias: float, features: dict[str, float]
) -> float:
    """Logistic scratch probability from a frozen model snapshot."""
    z = bias
    for name, w in zip(FEATURE_NAMES, weights):
        z += w * float(features[name])
    p = 1.0 / (1.0 + math.exp(-z))
    # Quantize to 6 decimals, matching the rest of the API's reporting
    # precision; engine and API then reason about exactly the same scores,
    # and pieces whose reported scores are equal are tied deterministically.
    return round(p, 6)


@dataclass
class TrialPiece:
    piece_id: str
    features: dict[str, float]
    submitted_label: int
    score: float = 0.0
    label: int | None = None          # latest inspector-supplemented label
    label_version: int = 0            # supplement version that set `label`


@dataclass
class RuleAnalysis:
    """Errors of one rule under the current known/pending label split."""

    kind: str
    threshold: float | None
    reject_ids: list[str] = field(default_factory=list)
    reject_count: int = 0
    known_false_rejects: int = 0   # rejected pieces whose known label is good
    known_missed: int = 0          # passed pieces whose known label is scratch
    unknown_rejected: int = 0     # pending pieces the rule rejects
    unknown_passed: int = 0        # pending pieces the rule passes
    worst_false_rejects: int = 0  # adversarial completion (both maxima at once)
    worst_missed: int = 0
    best_false_rejects: int = 0    # most favourable completion
    best_missed: int = 0
    robust: bool = False           # holds both caps for all completions
    possible: bool = False         # holds both caps for the best completion

    def rule_dict(self) -> dict[str, Any]:
        if self.kind == RULE_PASS_ALL:
            return {
                "type": RULE_PASS_ALL,
                "rule_type": RULE_PASS_ALL,
                "threshold": None,
                "pass_all": True,
                "description": "全放行：所有试片均判良品、不判废",
            }
        return {
            "type": RULE_THRESHOLD,
            "rule_type": RULE_THRESHOLD,
            "threshold": self.threshold,
            "pass_all": False,
            "description": (
                f"划痕概率 p >= {self.threshold} 判废，否则放行（同分同判）"
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule_dict(),
            "kind": self.kind,
            "threshold": self.threshold,
            "pass_all": self.kind == RULE_PASS_ALL,
            "reject_count": self.reject_count,
            "reject_ids": list(self.reject_ids),
            "known_false_rejects": self.known_false_rejects,
            "known_missed": self.known_missed,
            "unknown_rejected": self.unknown_rejected,
            "unknown_passed": self.unknown_passed,
            "worst_false_rejects": self.worst_false_rejects,
            "worst_missed": self.worst_missed,
            "worst_case": {
                "false_rejects": self.worst_false_rejects,
                "missed": self.worst_missed,
            },
            "best_false_rejects": self.best_false_rejects,
            "best_missed": self.best_missed,
            "best_case": {
                "false_rejects": self.best_false_rejects,
                "missed": self.best_missed,
            },
            "robust": self.robust,
            "possible": self.possible,
        }


def candidate_rules(pieces: list[TrialPiece]) -> list[tuple[str, float | None]]:
    """Distinct decision rules.

    One threshold per distinct observed score (descending). A threshold at a
    score value rejects the whole tie group, so equal scores are never split.
    The explicit pass-all rule is appended last.
    """
    thresholds = sorted({p.score for p in pieces}, reverse=True)
    return [(RULE_THRESHOLD, t) for t in thresholds] + [(RULE_PASS_ALL, None)]


def analyze_rule(
    pieces: list[TrialPiece],
    kind: str,
    threshold: float | None,
    max_false_reject: int,
    max_missed: int,
) -> RuleAnalysis:
    a = RuleAnalysis(kind=kind, threshold=threshold)
    for p in pieces:
        if kind == RULE_PASS_ALL:
            rejected = False
        else:
            assert threshold is not None
            rejected = p.score >= threshold
        if rejected:
            a.reject_ids.append(p.piece_id)
            a.reject_count += 1
            if p.label is None:
                a.unknown_rejected += 1
            elif p.label == 0:
                a.known_false_rejects += 1  # good piece scrapped = 误剔
        else:
            if p.label is None:
                a.unknown_passed += 1
            elif p.label == 1:
                a.known_missed += 1  # scratch piece passed = 漏检

    # Worst completion: each pending piece is labelled against the rule's
    # decision -- rejected pending pieces become good (false rejects), passed
    # pending pieces become scratch (misses). One assignment attains both
    # maxima simultaneously.
    a.worst_false_rejects = a.known_false_rejects + a.unknown_rejected
    a.worst_missed = a.known_missed + a.unknown_passed
    # Best (most favourable) completion: pending pieces are labelled so the
    # rule's decision is correct for every one of them.
    a.best_false_rejects = a.known_false_rejects
    a.best_missed = a.known_missed

    a.robust = (
        a.worst_false_rejects <= max_false_reject
        and a.worst_missed <= max_missed
    )
    a.possible = (
        a.best_false_rejects <= max_false_reject
        and a.best_missed <= max_missed
    )
    return a


def choose_canonical(robust: list[RuleAnalysis]) -> RuleAnalysis:
    """Pick the returned rule when several are robust.

    Deterministic policy, documented in the README: prefer a real threshold
    over pass-all; among robust thresholds choose the **highest cutoff**
    (the most conservative rule -- fewest pieces scrapped) that is still
    robust. All other robust rules are still returned in ``candidates`` so
    callers can pick another. (The requirement only asks for *a* rule that
    is robust; this is a stable, explainable default.)
    """
    thresholds = [a for a in robust if a.kind == RULE_THRESHOLD]
    if thresholds:
        return max(thresholds, key=lambda a: (a.threshold is not None, a.threshold or 0.0))
    return next(a for a in robust if a.kind == RULE_PASS_ALL)


@dataclass
class TrialEvaluation:
    trial_id: str
    pieces: list[TrialPiece]
    max_false_reject: int
    max_missed: int
    model_snapshot: ModelSnapshot
    created_at: str = field(default_factory=utc_now_iso)
    supplement_version: int = 0
    supplement_batches: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ---------- supplement (atomic batch) ----------

    def apply_supplements(self, items: list[tuple[str, int]]) -> int:
        """Validate the whole batch, then apply it atomically.

        Mirrors LabelStore semantics: unknown piece id, illegal label value
        or a duplicate piece within the batch raises TrialInvalid with all
        errors and nothing is applied.
        """
        errors: list[dict[str, Any]] = []
        seen: set[str] = set()
        for pos, (pid, label) in enumerate(items):
            if pid in seen:
                errors.append({
                    "index": pos, "piece_id": pid,
                    "error": "duplicate piece_id within supplement batch",
                })
            seen.add(pid)
            if pid not in {p.piece_id for p in self.pieces}:
                errors.append({
                    "index": pos, "piece_id": pid,
                    "error": "unknown piece_id in this trial evaluation",
                })
            if label not in VALID_LABELS:
                errors.append({
                    "index": pos, "piece_id": pid,
                    "error": f"label must be one of {list(VALID_LABELS)}",
                })
        if errors:
            raise TrialInvalid(errors)

        with self._lock:
            for pid, label in items:
                piece = next(p for p in self.pieces if p.piece_id == pid)
                piece.label = label
                piece.label_version = self.supplement_version + 1
            self.supplement_version += 1
            self.supplement_batches.append({
                "version": self.supplement_version,
                "applied": len(items),
                "items": [
                    {"piece_id": pid, "label": label} for pid, label in items
                ],
                "applied_at": utc_now_iso(),
            })
            return self.supplement_version

    # ---------- adjudication ----------

    def adjudicate(self) -> dict[str, Any]:
        """Build the query result from one atomic label snapshot."""
        with self._lock:
            # Snapshot the mutable label state + version together; the whole
            # analysis below reasons about this single boundary, so a
            # concurrent supplement is visible either fully or not at all.
            version = self.supplement_version
            pieces = [
                TrialPiece(
                    piece_id=p.piece_id,
                    features=dict(p.features),
                    submitted_label=p.submitted_label,
                    score=p.score,
                    label=p.label,
                    label_version=p.label_version,
                )
                for p in self.pieces
            ]
            batches_history = [dict(b) for b in self.supplement_batches]
            open_count = self.model_snapshot.batches_trained

        analyses = [
            analyze_rule(pieces, kind, thr, self.max_false_reject, self.max_missed)
            for kind, thr in candidate_rules(pieces)
        ]
        robust = [a for a in analyses if a.robust]
        possible = [a for a in analyses if a.possible]

        if robust:
            status = STATUS_QUALIFIED
            chosen = choose_canonical(robust)
        elif possible:
            status = STATUS_PENDING
            chosen = None
        else:
            status = STATUS_FAILED
            chosen = None

        supplemented = sum(1 for p in pieces if p.label is not None)
        pending = len(pieces) - supplemented

        piece_records = []
        for p in pieces:
            if chosen is not None and chosen.kind == RULE_THRESHOLD:
                rejected = p.score >= chosen.threshold  # type: ignore[operator]
            elif chosen is not None:
                rejected = False
            else:
                rejected = None  # no rule returned while pending/failed
            piece_records.append({
                "piece_id": p.piece_id,
                "features": {k: p.features[k] for k in FEATURE_NAMES},
                "feature_names": list(FEATURE_NAMES),
                "submitted_label": p.submitted_label,
                "existing_label": p.submitted_label,
                "score": p.score,
                "probability": p.score,
                "rejected": rejected,
                "label": p.label,
                "supplemented": p.label is not None,
                "label_status": "supplemented" if p.label is not None else "pending",
                "label_version": p.label_version if p.label is not None else 0,
            })

        result: dict[str, Any] = {
            "trial_id": self.trial_id,
            "evaluation_id": self.trial_id,
            "id": self.trial_id,
            "created_at": self.created_at,
            "opened_at": self.created_at,
            "status": status,
            "verdict": status,
            "result": status,
            "state": status,
            "decision": status,
            "conclusion": status,
            "outcome": status,
            "evaluation_status": status,
            "status_text": {
                STATUS_QUALIFIED: "规则达标：存在对所有可能补标结果都守得住两项上限的判废规则",
                STATUS_PENDING: "待补标：继续提交质检员补标后再判定",
                STATUS_FAILED: "不达标：即使最有利的补标也无法满足两项上限",
            }[status],
            "qualified": status == STATUS_QUALIFIED,
            "compliant": status == STATUS_QUALIFIED,
            "is_qualified": status == STATUS_QUALIFIED,
            "pending_labels": status == STATUS_PENDING,
            "not_compliant": status == STATUS_FAILED,
            "batches_trained_at_open": open_count,
            "trained_batches_at_open": open_count,
            "model_batches_at_open": open_count,
            "scores": {p.piece_id: p.score for p in pieces},
            "probabilities": {p.piece_id: p.score for p in pieces},
            "model_snapshot": {
                "batches_trained": open_count,
                "bias": round(self.model_snapshot.bias, 6),
                "weights": {
                    name: round(w, 6)
                    for name, w in zip(FEATURE_NAMES, self.model_snapshot.weights)
                },
                "feature_names": list(FEATURE_NAMES),
            },
            "limits": {
                "max_false_reject": self.max_false_reject,
                "max_missed": self.max_missed,
            },
            "max_false_reject": self.max_false_reject,
            "max_missed": self.max_missed,
            "n_pieces": len(pieces),
            "supplemented_count": supplemented,
            "pending_count": pending,
            "supplement_version": version,
            "label_version": version,
            "rule": chosen.rule_dict() if chosen is not None else None,
            "recommended_rule": chosen.rule_dict() if chosen is not None else None,
            "threshold": chosen.threshold if chosen is not None else None,
            "rule_type": chosen.kind if chosen is not None else None,
            "pass_all": chosen.kind == RULE_PASS_ALL if chosen is not None else False,
            "worst_case": (
                {"false_rejects": chosen.worst_false_rejects,
                 "missed": chosen.worst_missed}
                if chosen is not None else None
            ),
            "worst_false_rejects": chosen.worst_false_rejects if chosen else None,
            "worst_missed": chosen.worst_missed if chosen else None,
            "worst_false_reject_count": chosen.worst_false_rejects if chosen else None,
            "worst_missed_count": chosen.worst_missed if chosen else None,
            "worst_counts": (
                {"false_rejects": chosen.worst_false_rejects,
                 "missed": chosen.worst_missed}
                if chosen is not None else None
            ),
            "best_case": (
                {"false_rejects": chosen.best_false_rejects,
                 "missed": chosen.best_missed}
                if chosen is not None else None
            ),
            "pieces": piece_records,
            "candidates": [a.to_dict() for a in analyses],
            "qualifying_rules": [a.to_dict() for a in robust],
            "supplement_batches": batches_history,
        }
        return result

    def summary(self) -> dict[str, Any]:
        r = self.adjudicate()
        return {
            "trial_id": self.trial_id,
            "status": r["status"],
            "batches_trained_at_open": r["batches_trained_at_open"],
            "n_pieces": r["n_pieces"],
            "supplemented_count": r["supplemented_count"],
            "pending_count": r["pending_count"],
            "supplement_version": r["supplement_version"],
            "threshold": r["threshold"],
            "rule_type": r["rule_type"],
            "worst_false_rejects": r["worst_false_rejects"],
            "worst_missed": r["worst_missed"],
            "created_at": self.created_at,
        }


class TrialRegistry:
    """In-memory store of trial evaluations (single-process drill)."""

    def __init__(self, classifier: LogisticClassifier) -> None:
        self._classifier = classifier
        self._lock = threading.Lock()
        self._evals: dict[str, TrialEvaluation] = {}
        self._counter = 0

    def open(
        self,
        *,
        pieces: list[TrialPiece],
        max_false_reject: int,
        max_missed: int,
        trial_id: str | None = None,
    ) -> TrialEvaluation:
        snapshot = self._classifier.snapshot()  # atomic model copy
        # Scores are computed from the frozen snapshot; the submitted pieces
        # already carry raw features but no scores yet.
        for p in pieces:
            p.score = scratch_probability(snapshot.weights, snapshot.bias, p.features)

        with self._lock:
            if trial_id is None:
                self._counter += 1
                trial_id = f"TE-{self._counter:04d}"
                while trial_id in self._evals:
                    self._counter += 1
                    trial_id = f"TE-{self._counter:04d}"
            elif trial_id in self._evals:
                raise TrialConflict(f"trial evaluation already exists: {trial_id}")

            eval_ = TrialEvaluation(
                trial_id=trial_id,
                pieces=pieces,
                max_false_reject=max_false_reject,
                max_missed=max_missed,
                model_snapshot=snapshot,
            )
            self._evals[trial_id] = eval_
            return eval_

    def get(self, trial_id: str) -> TrialEvaluation | None:
        with self._lock:
            return self._evals.get(trial_id)

    def require(self, trial_id: str) -> TrialEvaluation:
        eval_ = self.get(trial_id)
        if eval_ is None:
            raise TrialNotFound(f"unknown trial evaluation id: {trial_id}")
        return eval_

    def list_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            evals = list(self._evals.values())
        return [e.summary() for e in evals]
