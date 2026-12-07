"""FastAPI surface for the single-machine training drill.

Roles:
  * quality inspector -> POST /corrections (atomic batch label fixes)
  * quality inspector -> POST /trials/{id}/supplements (atomic trial 补标)
  * trainer           -> POST /train/next-batch, POST /train/reset
  * trainer           -> POST /trials (open a rejection-threshold trial)
  * anyone            -> GET /metrics/*, /train/status, /model, /samples, /trials/*
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .classifier import LogisticClassifier
from .config import Settings
from .dataset import FEATURE_NAMES, Dataset
from .label_store import CorrectionInvalid, LabelStore
from .metrics import MetricsRegistry
from .schemas import CorrectionRequest, SupplementRequest, TrialCreateRequest
from .service import EpochExhausted, TrainingService
from .trial import (
    TrialConflict,
    TrialInvalid,
    TrialNotFound,
    TrialPiece,
    TrialRegistry,
    VALID_LABELS,
    coerce_label,
    normalize_features,
)


def create_app(settings: Settings) -> FastAPI:
    metrics = MetricsRegistry()
    dataset = Dataset(settings.dataset_path, settings.read_delay_ms, metrics)
    labels = LabelStore(dataset.initial_labels)
    classifier = LogisticClassifier(
        len(FEATURE_NAMES),
        lr=settings.lr,
        inner_epochs=settings.inner_epochs,
        feature_names=FEATURE_NAMES,
    )
    service = TrainingService(
        dataset, labels, classifier, metrics,
        batch_size=settings.batch_size,
        prefetch_depth=settings.prefetch_depth,
    )
    trials = TrialRegistry(classifier)

    app = FastAPI(title="scratch-inspection training drill")
    app.state.settings = settings
    app.state.dataset = dataset
    app.state.labels = labels
    app.state.classifier = classifier
    app.state.metrics = metrics
    app.state.service = service
    app.state.trials = trials

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/config")
    def config() -> dict:
        return {
            "dataset_path": settings.dataset_path,
            "batch_size": settings.batch_size,
            "prefetch_depth": settings.prefetch_depth,
            "read_delay_ms": settings.read_delay_ms,
            "feature_names": FEATURE_NAMES,
            "valid_labels": list(LabelStore.VALID_LABELS),
        }

    @app.get("/samples")
    def samples() -> dict:
        current, version = labels.get_all()
        return {
            "label_version": version,
            "order": list(dataset.order),
            "labels": current,
        }

    @app.get("/labels/{sample_id}")
    def label_of(sample_id: str) -> dict:
        value = labels.get(sample_id)
        if value is None:
            raise HTTPException(404, f"unknown sample_id: {sample_id}")
        _, version = labels.get_all()
        return {"sample_id": sample_id, "label": value, "label_version": version}

    @app.post("/corrections", status_code=200)
    def corrections(req: CorrectionRequest) -> dict:
        """Apply a batch of label corrections atomically (inspector).

        If any item is invalid the whole batch is rejected and nothing is
        applied. Never waits for in-flight prefetches.
        """
        try:
            version = labels.apply_corrections(
                [(c.sample_id, c.label) for c in req.corrections],
                dataset.sample_ids,
            )
        except CorrectionInvalid as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "correction batch rejected: at least one invalid "
                              "item; nothing was applied",
                    "errors": exc.errors,
                },
            )
        return {
            "applied": len(req.corrections),
            "label_version": version,
        }

    @app.post("/train/next-batch")
    def next_batch() -> dict:
        """Take the next batch (trainer). Labels are snapshotted at take time."""
        try:
            return service.take_next()
        except EpochExhausted as exc:
            raise HTTPException(409, str(exc))

    @app.post("/train/reset")
    def reset() -> dict:
        return service.reset_epoch()

    @app.get("/train/status")
    def status() -> dict:
        return service.status()

    @app.get("/metrics/batches")
    def metric_batches() -> dict:
        return {"batches": metrics.batches()}

    @app.get("/metrics/reads")
    def metric_reads() -> dict:
        return metrics.reads()

    @app.get("/model")
    def model() -> dict:
        return classifier.state()

    # ===================================================================
    # Rejection-threshold trial evaluation (判废阈值试评)
    # ===================================================================

    def _open_trial(req: TrialCreateRequest) -> dict:
        """Open a trial: freeze the latest completed-batch model, score all
        pieces once, and return the first adjudication."""
        pieces: list[TrialPiece] = []
        errors: list[dict] = []
        seen: set[str] = set()
        for pos, item in enumerate(req.pieces):
            pid = item.piece_id.strip()
            if not pid:
                errors.append({"index": pos, "piece_id": item.piece_id,
                               "error": "piece_id must not be empty"})
            if pid in seen:
                errors.append({"index": pos, "piece_id": pid,
                               "error": "duplicate piece_id within trial submission"})
            seen.add(pid)
            try:
                features = normalize_features(item.features)
            except TrialInvalid as exc:
                for e in exc.errors:
                    e.setdefault("index", pos)
                    e.setdefault("piece_id", pid)
                errors.extend(exc.errors)
                continue
            label = coerce_label(item.label)
            if label not in VALID_LABELS:
                errors.append({
                    "index": pos, "piece_id": pid,
                    "error": f"label must be one of {list(VALID_LABELS)} "
                             "(0=good, 1=scratch)",
                })
            pieces.append(TrialPiece(
                piece_id=pid, features=features, submitted_label=label,
            ))
        if errors:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "trial submission rejected: at least one invalid "
                              "item; no trial evaluation was opened",
                    "errors": errors,
                },
            )
        try:
            eval_ = trials.open(
                pieces=pieces,
                max_false_reject=req.max_false_reject,
                max_missed=req.max_missed,
                trial_id=req.evaluation_id,
            )
        except TrialConflict as exc:
            raise HTTPException(409, str(exc))
        return eval_.adjudicate()

    def _supplement_trial(trial_id: str, req: SupplementRequest) -> dict:
        """Apply one atomic inspector supplement batch and return the fresh
        adjudication. Any invalid item -> 422 and nothing is applied."""
        try:
            eval_ = trials.require(trial_id)
        except TrialNotFound as exc:
            raise HTTPException(404, str(exc))
        items = [(it.piece_id.strip(), coerce_label(it.label))
                 for it in req.supplements]
        try:
            version = eval_.apply_supplements(items)
        except TrialInvalid as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "supplement batch rejected: at least one invalid "
                              "item; nothing was applied",
                    "errors": exc.errors,
                },
            )
        result = eval_.adjudicate()
        return {
            "applied": len(items),
            "supplement_version": version,
            "label_version": version,
            "trial_id": trial_id,
            "status": result["status"],
            "trial": result,
            "evaluation": result,
        }

    def _get_trial(trial_id: str) -> dict:
        try:
            eval_ = trials.require(trial_id)
        except TrialNotFound as exc:
            raise HTTPException(404, str(exc))
        return eval_.adjudicate()

    def _list_trials() -> dict:
        summaries = trials.list_summaries()
        return {"trials": summaries, "evaluations": summaries, "count": len(summaries)}

    # Canonical paths + a few natural aliases for the same contract.
    app.post("/trials")(_open_trial)
    app.post("/trial-evaluations")(_open_trial)
    app.post("/trial")(_open_trial)
    app.get("/trials")(_list_trials)
    app.get("/trials/{trial_id}")(_get_trial)
    app.get("/trial-evaluations/{trial_id}")(_get_trial)
    app.get("/trial/{trial_id}")(_get_trial)
    app.post("/trials/{trial_id}/supplements")(_supplement_trial)
    app.post("/trials/{trial_id}/supplement")(_supplement_trial)
    app.post("/trials/{trial_id}/labels")(_supplement_trial)
    app.post("/trial-evaluations/{trial_id}/supplements")(_supplement_trial)
    app.post("/trial-evaluations/{trial_id}/labels")(_supplement_trial)
    app.post("/trial/{trial_id}/supplements")(_supplement_trial)
    app.post("/trial/{trial_id}/labels")(_supplement_trial)

    @app.post("/trial-supplements")
    def supplement_by_body(req: SupplementRequest) -> dict:
        if not req.trial_id:
            raise HTTPException(
                400,
                "trial_id (or evaluation_id) is required in the request body "
                "for POST /trial-supplements",
            )
        return _supplement_trial(req.trial_id, req)

    @app.post("/trial-labels")
    def supplement_labels_by_body(req: SupplementRequest) -> dict:
        if not req.trial_id:
            raise HTTPException(
                400,
                "trial_id (or evaluation_id) is required in the request body "
                "for POST /trial-labels",
            )
        return _supplement_trial(req.trial_id, req)

    return app


app = create_app(Settings.from_env())
