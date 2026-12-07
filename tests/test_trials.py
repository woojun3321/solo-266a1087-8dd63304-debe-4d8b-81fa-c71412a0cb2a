"""Tests for the rejection-threshold trial evaluation API (判废阈值试评)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.classifier import ModelSnapshot
from app.trial import (
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_QUALIFIED,
    TrialEvaluation,
    TrialPiece,
    analyze_rule,
    candidate_rules,
    normalize_features,
    scratch_probability,
)

DATASET = str(Path(__file__).resolve().parent.parent / "data" / "samples.jsonl")
FEATURE_KEYS = ["length_mm", "width_mm", "depth_um", "contrast", "edge_sharpness"]

# The fixed 12-piece demo set (also shipped as examples/trial_payload.json).
DEMO_PIECES = [
    ("T01", {"length_mm": 0.20, "width_mm": 0.30, "depth_um": 0.20,
             "contrast": 0.25, "edge_sharpness": 0.20}, 0),
    ("T02", {"length_mm": 0.35, "width_mm": 0.25, "depth_um": 0.30,
             "contrast": 0.20, "edge_sharpness": 0.30}, 0),
    ("T03", {"length_mm": 0.45, "width_mm": 0.40, "depth_um": 0.35,
             "contrast": 0.40, "edge_sharpness": 0.35}, 0),
    ("T04", {"length_mm": 0.50, "width_mm": 0.55, "depth_um": 0.50,
             "contrast": 0.50, "edge_sharpness": 0.50}, 0),
    ("T05", {"length_mm": 0.55, "width_mm": 0.50, "depth_um": 0.55,
             "contrast": 0.55, "edge_sharpness": 0.45}, 1),
    ("T06", {"length_mm": 0.60, "width_mm": 0.65, "depth_um": 0.60,
             "contrast": 0.60, "edge_sharpness": 0.65}, 1),
    ("T07", {"length_mm": 0.70, "width_mm": 0.75, "depth_um": 0.70,
             "contrast": 0.75, "edge_sharpness": 0.70}, 1),
    ("T08", {"length_mm": 0.80, "width_mm": 0.70, "depth_um": 0.80,
             "contrast": 0.80, "edge_sharpness": 0.75}, 1),
    ("T09", {"length_mm": 0.90, "width_mm": 0.85, "depth_um": 0.90,
             "contrast": 0.85, "edge_sharpness": 0.90}, 1),
    ("T10", {"length_mm": 0.15, "width_mm": 0.20, "depth_um": 0.10,
             "contrast": 0.15, "edge_sharpness": 0.10}, 0),
    ("T11", {"length_mm": 0.68, "width_mm": 0.62, "depth_um": 0.70,
             "contrast": 0.66, "edge_sharpness": 0.72}, 1),
    ("T12", {"length_mm": 0.42, "width_mm": 0.38, "depth_um": 0.44,
             "contrast": 0.36, "edge_sharpness": 0.40}, 0),
]
BATCH1_IDS = ["T01", "T02", "T03", "T05", "T06", "T07", "T08", "T09", "T10", "T11"]
BATCH1_LABELS = {pid: lab for pid, _f, lab in DEMO_PIECES}


def make_app(read_delay_ms: int = 0, inner_epochs: int = 25):
    settings = Settings(
        dataset_path=DATASET,
        batch_size=8,
        prefetch_depth=2,
        read_delay_ms=read_delay_ms,
        lr=0.5,
        inner_epochs=inner_epochs,
    )
    return create_app(settings)


def client(read_delay_ms: int = 0, inner_epochs: int = 25) -> TestClient:
    return TestClient(make_app(read_delay_ms, inner_epochs))


def train(c: TestClient, n: int) -> None:
    for _ in range(n):
        r = c.post("/train/next-batch")
        assert r.status_code == 200, r.text


def demo_body(max_fr: int = 1, max_missed: int = 2) -> dict:
    return {
        "pieces": [
            {"piece_id": pid, "features": feats, "label": lab}
            for pid, feats, lab in DEMO_PIECES
        ],
        "max_false_reject": max_fr,
        "max_missed": max_missed,
    }


def supplement(c: TestClient, tid: str, items: list[dict], wrapper: str = "supplements"):
    return c.post(f"/trials/{tid}/supplements", json={wrapper: items})


# ---------- opening / model snapshot / frozen scores ----------

def test_open_snapshots_latest_completed_batch_and_reports_count():
    app = make_app()
    c = TestClient(app)
    train(c, 2)
    snap = app.state.classifier.snapshot()
    assert snap.batches_trained == 2

    feats = DEMO_PIECES[0][1]
    expected = scratch_probability(snap.weights, snap.bias, feats)
    r = c.post("/trials", json={
        "max_false_reject": 3, "max_missed": 3,
        "pieces": [{"piece_id": "X1", "features": feats, "label": 0}],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["batches_trained_at_open"] == 2
    assert body["model_snapshot"]["batches_trained"] == 2
    assert body["pieces"][0]["score"] == expected
    assert 0.0 <= body["pieces"][0]["score"] <= 1.0
    assert body["pieces"][0]["features"] == feats
    assert body["pieces"][0]["submitted_label"] == 0


def test_scores_freeze_while_training_continues():
    c = client()
    train(c, 1)
    t = c.post("/trials", json=demo_body()).json()
    tid = t["trial_id"]
    scores_at_open = [p["score"] for p in t["pieces"]]
    assert t["batches_trained_at_open"] == 1

    train(c, 3)  # subsequent training proceeds normally
    assert c.get("/model").json()["batches_trained"] == 4

    q = c.get(f"/trials/{tid}").json()
    assert q["batches_trained_at_open"] == 1  # opening count frozen
    assert [p["score"] for p in q["pieces"]] == scores_at_open  # scores frozen


def test_open_without_any_completed_batch_still_works_and_reports_zero():
    c = client()
    t = c.post("/trials", json={
        "max_false_reject": 1, "max_missed": 1,
        "pieces": [{"piece_id": "Z1",
                    "features": [0.1, 0.2, 0.3, 0.4, 0.5], "label": 0}],
    }).json()
    assert t["batches_trained_at_open"] == 0
    # zero-weight model -> sigmoid(0) = 0.5 for every piece
    assert t["pieces"][0]["score"] == 0.5


# ---------- tie handling ----------

def test_equal_scores_get_equal_decision():
    c = client()
    train(c, 1)
    feats = {"length_mm": 0.5, "width_mm": 0.5, "depth_um": 0.5,
             "contrast": 0.5, "edge_sharpness": 0.5}
    r = c.post("/trials", json={
        "max_false_reject": 2, "max_missed": 0,
        "pieces": [
            {"piece_id": "A", "features": feats, "label": 0},
            {"piece_id": "B", "features": dict(feats), "label": 0},
        ],
    })
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["status"] == STATUS_QUALIFIED
    assert t["rule"]["type"] == "threshold"
    scores = [p["score"] for p in t["pieces"]]
    assert scores[0] == scores[1]
    assert t["threshold"] == scores[0]  # threshold at the shared score -> >=
    assert all(p["rejected"] for p in t["pieces"])  # 同分同判


def test_candidate_rules_group_ties():
    pieces = [
        TrialPiece("a", {k: 0.0 for k in FEATURE_KEYS}, 0, score=0.8),
        TrialPiece("b", {k: 0.0 for k in FEATURE_KEYS}, 1, score=0.8),
        TrialPiece("c", {k: 0.0 for k in FEATURE_KEYS}, 0, score=0.3),
    ]
    rules = candidate_rules(pieces)
    thresholds = [thr for kind, thr in rules if kind == "threshold"]
    assert thresholds == [0.8, 0.3]  # one candidate per distinct score
    a8 = analyze_rule(pieces, "threshold", 0.8, 99, 99)
    assert a8.reject_ids == ["a", "b"]  # whole tie group moves together


# ---------- creation validation ----------

def test_create_rejects_duplicate_piece_ids_and_never_opens():
    c = client()
    r = c.post("/trials", json={
        "max_false_reject": 1, "max_missed": 1,
        "pieces": [
            {"piece_id": "DUP", "features": dict(zip(FEATURE_KEYS, [0.1] * 5)), "label": 0},
            {"piece_id": "DUP", "features": dict(zip(FEATURE_KEYS, [0.2] * 5)), "label": 1},
        ],
    })
    assert r.status_code == 422
    assert any("duplicate" in e["error"] for e in r.json()["errors"])
    assert c.get("/trials").json()["count"] == 0


@pytest.mark.parametrize("payload_pieces,needle", [
    ([ {"piece_id": "P", "features": {"length_mm": 1}, "label": 0} ],
      "missing feature keys"),
    ([ {"piece_id": "P", "features": [1, 2, 3], "label": 0} ],
      "exactly 5"),
    ([ {"piece_id": "P", "features": "not-a-vector", "label": 0} ],
      "features must be"),
    ([ {"piece_id": "P", "features": [0.1] * 5, "label": 7} ],
      "label must be one of"),
])
def test_create_field_validation(payload_pieces, needle):
    c = client()
    r = c.post("/trials", json={"max_false_reject": 1, "max_missed": 1,
                                "pieces": payload_pieces})
    assert r.status_code == 422
    assert needle in json.dumps(r.json(), ensure_ascii=False)
    assert c.get("/trials").json()["count"] == 0


def test_create_negative_limits_rejected_by_schema():
    c = client()
    r = c.post("/trials", json={"max_false_reject": -1, "max_missed": 1,
                                "pieces": [{"piece_id": "P",
                                            "features": [0.1] * 5, "label": 0}]})
    assert r.status_code == 422


def test_client_supplied_id_conflicts_and_aliases():
    c = client()
    body = {"evaluation_id": "TE-FIXED", "max_false_reject": 1, "max_missed": 1,
            "pieces": [{"piece_id": "P", "features": [0.1] * 5, "label": 0}]}
    assert c.post("/trial-evaluations", json=body).status_code == 200
    assert c.post("/trials", json={**body, "trial_id": "TE-FIXED"}).status_code == 409
    assert c.get("/trial-evaluations/TE-FIXED").status_code == 200
    # body-id supplement alias
    r = c.post("/trial-supplements", json={
        "trial_id": "TE-FIXED", "labels": [{"piece_id": "P", "label": 1}]})
    assert r.status_code == 200
    assert r.json()["supplement_version"] == 1


def test_unknown_trial_returns_404():
    assert client().get("/trials/TE-NOPE").status_code == 404
    c = client()
    r = c.post("/trials/TE-NOPE/supplements",
               json={"supplements": [{"piece_id": "x", "label": 0}]})
    assert r.status_code == 404


# ---------- supplement atomicity ----------

def test_supplement_valid_batch_bumps_version_and_records_history():
    c = client()
    t = c.post("/trials", json={
        "max_false_reject": 5, "max_missed": 5,
        "pieces": [{"piece_id": f"P{i}", "features": [0.1 * i] * 5, "label": 0}
                   for i in range(1, 5)],
    }).json()
    tid = t["trial_id"]
    r = supplement(c, tid, [{"piece_id": "P1", "label": 1},
                           {"piece_id": "P2", "label": 0}])
    assert r.status_code == 200, r.text
    assert r.json()["applied"] == 2
    assert r.json()["supplement_version"] == 1
    q = c.get(f"/trials/{tid}").json()
    assert q["supplement_version"] == 1
    assert q["supplemented_count"] == 2
    by_id = {p["piece_id"]: p for p in q["pieces"]}
    assert by_id["P1"]["label"] == 1 and by_id["P1"]["label_status"] == "supplemented"
    assert by_id["P3"]["label"] is None and by_id["P3"]["label_status"] == "pending"
    assert len(q["supplement_batches"]) == 1
    assert q["supplement_batches"][0]["items"][0]["piece_id"] == "P1"


def test_invalid_supplement_batch_is_wholly_rejected():
    c = client()
    t = c.post("/trials", json={
        "max_false_reject": 5, "max_missed": 5,
        "pieces": [{"piece_id": "P1", "features": [0.2] * 5, "label": 0},
                   {"piece_id": "P2", "features": [0.3] * 5, "label": 0},
                   {"piece_id": "P3", "features": [0.4] * 5, "label": 0}],
    }).json()
    tid = t["trial_id"]
    original_p1 = c.get(f"/trials/{tid}").json()["pieces"][0]["label"]
    r = supplement(c, tid, [
        {"piece_id": "P1", "label": 1},          # valid item that must NOT apply
        {"piece_id": "GHOST", "label": 1},      # unknown piece
        {"piece_id": "P2", "label": 9},         # illegal label
        {"piece_id": "P3", "label": 0},
        {"piece_id": "P3", "label": 1},         # duplicate in batch
    ])
    assert r.status_code == 422
    errors = r.json()["errors"]
    assert any(e["error"].startswith("unknown piece") for e in errors)
    assert any("label must be one of" in e["error"] for e in errors)
    assert any("duplicate" in e["error"] for e in errors)
    q = c.get(f"/trials/{tid}").json()
    assert q["supplement_version"] == 0          # whole batch rolled back
    assert q["supplemented_count"] == 0
    p1 = next(p for p in q["pieces"] if p["piece_id"] == "P1")
    assert p1["label"] == original_p1 is None     # the valid item was not applied
    assert q["supplement_batches"] == []


# ---------- the three verdicts ----------

def test_demo_lifecycle_pending_then_robust_qualified_then_final_rule():
    c = client(inner_epochs=25)
    train(c, 3)  # exactly the scenario recorded in examples/trial_demo.sh

    t0 = c.post("/trials", json=demo_body(max_fr=1, max_missed=2)).json()
    tid = t0["trial_id"]
    assert t0["batches_trained_at_open"] == 3
    assert t0["status"] == STATUS_PENDING
    assert t0["pending_count"] == 12
    # Deterministic score order from the pinned dataset/hyperparameters.
    scores = {p["piece_id"]: p["score"] for p in t0["pieces"]}
    assert scores["T04"] < scores["T05"]   # the borderline cut that matters
    assert scores["T12"] > scores["T03"]

    # First supplement batch: 10 authoritative labels, T04/T12 still pending.
    batch1 = [{"piece_id": pid, "label": BATCH1_LABELS[pid]} for pid in BATCH1_IDS]
    r = supplement(c, tid, batch1)
    assert r.status_code == 200, r.text
    t1 = c.get(f"/trials/{tid}").json()
    assert t1["status"] == STATUS_QUALIFIED          # robust rule exists
    assert t1["supplemented_count"] == 10
    assert t1["pending_count"] == 2
    assert [p["piece_id"] for p in t1["pieces"] if p["label"] is None] == ["T04", "T12"]
    # Canonical highest robust threshold while two pieces remain unknown:
    # tau=0.673527 rejects only known scratches and never the pending goods.
    assert t1["rule"]["type"] == "threshold"
    assert t1["threshold"] == pytest.approx(0.673527, abs=1e-6)
    assert t1["worst_case"] == {"false_rejects": 0, "missed": 2}
    # Every returned qualifying rule really is robust under the engine.
    for q in t1["qualifying_rules"]:
        assert q["worst_false_rejects"] <= 1
        assert q["worst_missed"] <= 2

    # An invalid supplement is rejected wholesale and changes nothing.
    bad = [{"piece_id": "T04", "label": 0},
           {"piece_id": "T04", "label": 1},
           {"piece_id": "GHOST", "label": 1},
           {"piece_id": "T05", "label": 3}]
    r = supplement(c, tid, bad)
    assert r.status_code == 422
    t1b = c.get(f"/trials/{tid}").json()
    assert t1b["supplement_version"] == 1
    assert next(p for p in t1b["pieces"] if p["piece_id"] == "T04")["label"] is None

    # Second batch via the /labels alias + wrapper key "labels".
    r = c.post(f"/trials/{tid}/labels", json={"labels": [
        {"piece_id": "T04", "label": 0}, {"piece_id": "T12", "label": 0}]})
    assert r.status_code == 200, r.text
    t2 = c.get(f"/trial-evaluations/{tid}").json()
    assert t2["status"] == STATUS_QUALIFIED
    assert t2["supplemented_count"] == 12
    assert t2["threshold"] == pytest.approx(0.818708, abs=1e-6)
    assert t2["worst_case"] == {"false_rejects": 0, "missed": 2}
    rejected = {p["piece_id"] for p in t2["pieces"] if p["rejected"]}
    assert rejected == {"T07", "T08", "T09", "T11"}
    # Actual labels agree with the worst case now that nothing is pending.
    for p in t2["pieces"]:
        assert p["label"] is not None

    # More training does not move the frozen trial scores or open batch count.
    frozen = [p["score"] for p in t2["pieces"]]
    train(c, 2)
    assert c.get("/model").json()["batches_trained"] == 5
    t3 = c.get(f"/trials/{tid}").json()
    assert t3["batches_trained_at_open"] == 3
    assert [p["score"] for p in t3["pieces"]] == frozen
    assert t3["status"] == STATUS_QUALIFIED


def test_pass_all_returned_when_it_is_the_only_robust_rule():
    c = client()
    t = c.post("/trials", json={
        "max_false_reject": 0, "max_missed": 3,
        "pieces": [
            {"piece_id": "P1", "features": [0.95] * 5, "label": 1},
            {"piece_id": "P2", "features": [0.05] * 5, "label": 0},
            {"piece_id": "P3", "features": [0.5] * 5, "label": 0},
        ],
    }).json()
    assert t["status"] == STATUS_QUALIFIED
    assert t["rule"]["type"] == "pass_all"
    assert t["threshold"] is None
    assert t["pass_all"] is True
    assert t["worst_case"] == {"false_rejects": 0, "missed": 3}
    assert len(t["qualifying_rules"]) == 1
    assert t["qualifying_rules"][0]["kind"] == "pass_all"


def test_failed_when_even_best_completion_cannot_meet_limits():
    c = client(inner_epochs=25)
    train(c, 1)
    t = c.post("/trials", json={
        "max_false_reject": 0, "max_missed": 0,
        "pieces": [
            {"piece_id": "HIGH_GOOD", "features": [0.95] * 5, "label": 0},
            {"piece_id": "LOW_SCRATCH", "features": [0.05] * 5, "label": 1},
        ],
    }).json()
    tid = t["trial_id"]
    assert t["status"] == STATUS_PENDING  # unknown labels at open
    r = supplement(c, tid, [
        {"piece_id": "HIGH_GOOD", "label": 0},
        {"piece_id": "LOW_SCRATCH", "label": 1},
    ])
    assert r.status_code == 200
    q = c.get(f"/trials/{tid}").json()
    assert q["status"] == STATUS_FAILED
    assert q["rule"] is None
    assert all(not cand["possible"] for cand in q["candidates"])


def test_engine_quantifier_logic_on_synthetic_eval():
    """Direct unit check of worst/best semantics with hand-set scores."""
    snap = ModelSnapshot(weights=(0.0,) * 5, bias=0.0, batches_trained=0)
    pieces = [
        TrialPiece("hi-good", {k: 1.0 for k in FEATURE_KEYS}, 0, score=0.9, label=0),
        TrialPiece("hi-unknown", {k: 1.0 for k in FEATURE_KEYS}, 0, score=0.8, label=None),
        TrialPiece("lo-scratch", {k: 0.0 for k in FEATURE_KEYS}, 1, score=0.2, label=1),
        TrialPiece("lo-unknown", {k: 0.0 for k in FEATURE_KEYS}, 1, score=0.1, label=None),
    ]
    ev = TrialEvaluation(
        trial_id="T-UNIT", pieces=pieces, max_false_reject=1, max_missed=1,
        model_snapshot=snap,
    )
    result = ev.adjudicate()
    # tau=0.8 rejects hi-good (known FR=1) and hi-unknown (pending -> WFR 2);
    # that rule is not robust with A=1. tau=0.2 rejects the two high pieces and
    # lo-scratch; WFR = known hi-good 1 + pending hi-unknown 1 = 2 > 1.
    # Check the returned status is one of the three and candidate math is exact.
    by_thr = {c["threshold"]: c for c in result["candidates"] if c["kind"] == "threshold"}
    c08 = by_thr[0.8]
    assert (c08["known_false_rejects"], c08["unknown_rejected"],
            c08["worst_false_rejects"]) == (1, 1, 2)
    assert c08["known_missed"] == 1          # lo-scratch (0.2 < 0.8) passed
    assert c08["worst_missed"] == 2          # + lo-unknown pending passed
    c02 = by_thr[0.2]
    assert c02["worst_false_rejects"] == 2  # hi-good known + hi-unknown pending
    # tau == 0.2 includes lo-scratch (score exactly 0.2) in the rejection
    # set (>= boundary); only lo-unknown (0.1) is passed and pending.
    assert c02["worst_missed"] == 1
    # No robust rule under caps (1,1) -> but a possible one exists -> pending.
    assert result["status"] == STATUS_PENDING
    assert any(c["possible"] for c in result["candidates"])


# ---------- concurrency / atomic snapshot ----------

def test_concurrent_supplements_and_queries_see_atomic_boundaries():
    c = client(read_delay_ms=0)
    n = 16
    t = c.post("/trials", json={
        "max_false_reject": 100, "max_missed": 100,
        "pieces": [{"piece_id": f"W{i:02d}",
                    "features": [round(i / n, 3)] * 5, "label": 0}
                   for i in range(n)],
    }).json()
    tid = t["trial_id"]
    errors: list[Exception] = []
    stop = threading.Event()
    seen_versions: set[int] = set()

    def writer(i: int) -> None:
        try:
            r = supplement(c, tid, [{"piece_id": f"W{i:02d}", "label": i % 2}])
            if r.status_code != 200:
                errors.append(AssertionError(r.text))
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    def reader() -> None:
        while not stop.is_set():
            try:
                q = c.get(f"/trials/{tid}")
                assert q.status_code == 200
                body = q.json()
                # Every response is internally one coherent snapshot:
                # the counts embedded in pieces match the summary counters.
                embedded = sum(1 for p in body["pieces"] if p["label"] is not None)
                assert embedded == body["supplemented_count"]
                assert body["supplement_version"] == body["label_version"]
                seen_versions.add(body["supplement_version"])
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(4)]
    writers = [threading.Thread(target=writer, args=(i,)) for i in range(n)]
    for rth in readers:
        rth.start()
    for wth in writers:
        wth.start()
    for wth in writers:
        wth.join()
    time.sleep(0.2)  # let readers sample a few more states
    stop.set()
    for rth in readers:
        rth.join()

    assert not errors, errors[:3]
    final = c.get(f"/trials/{tid}").json()
    assert final["supplemented_count"] == n
    assert final["supplement_version"] == n
    assert seen_versions <= set(range(n + 1))
    assert n in seen_versions


def test_feature_normalizer_accepts_dict_and_list():
    feats = {k: i / 10 for i, k in enumerate(FEATURE_KEYS)}
    assert normalize_features(feats) == feats
    assert normalize_features([0.1, 0.2, 0.3, 0.4, 0.5]) == {
        k: v for k, v in zip(FEATURE_KEYS, [0.1, 0.2, 0.3, 0.4, 0.5])
    }
    with pytest.raises(Exception):
        normalize_features({"length_mm": 1.0})
    with pytest.raises(Exception):
        normalize_features([1, 2])
    with pytest.raises(Exception):
        normalize_features([0.1, 0.2, 0.3, 0.4, float("nan")])
    with pytest.raises(Exception):
        normalize_features([0.1, 0.2, 0.3, 0.4, float("inf")])
