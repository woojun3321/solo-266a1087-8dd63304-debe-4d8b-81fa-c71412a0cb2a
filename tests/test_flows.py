"""Key-flow tests for the training drill."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

DATASET = str(Path(__file__).resolve().parent.parent / "data" / "samples.jsonl")
N_SAMPLES = 64
BATCH = 8
N_BATCHES = N_SAMPLES // BATCH


def make_client(read_delay_ms: int = 0, prefetch_depth: int = 2) -> TestClient:
    settings = Settings(
        dataset_path=DATASET,
        batch_size=BATCH,
        prefetch_depth=prefetch_depth,
        read_delay_ms=read_delay_ms,
        inner_epochs=5,
    )
    return TestClient(create_app(settings))


def dataset_order() -> list[str]:
    import json
    order = []
    with open(DATASET) as f:
        for line in f:
            if line.strip():
                order.append(json.loads(line)["sample_id"])
    return order


# ---------- correction atomicity ----------

def test_correction_applies_and_bumps_version():
    c = make_client()
    before = c.get("/labels/s0014").json()
    assert before["label"] == 1  # deliberately mislabeled in the dataset
    r = c.post("/corrections", json={"corrections": [
        {"sample_id": "s0014", "label": 0},
        {"sample_id": "s0045", "label": 1},
    ]})
    assert r.status_code == 200
    body = r.json()
    assert body["applied"] == 2
    assert body["label_version"] == before["label_version"] + 1
    assert c.get("/labels/s0014").json()["label"] == 0
    assert c.get("/labels/s0045").json()["label"] == 1


@pytest.mark.parametrize("bad_item", [
    {"sample_id": "no_such_sample", "label": 1},   # unknown sample
    {"sample_id": "s0001", "label": 7},            # invalid label value
])
def test_invalid_item_rejects_whole_batch(bad_item):
    c = make_client()
    original = c.get("/labels/s0002").json()["label"]
    r = c.post("/corrections", json={"corrections": [
        {"sample_id": "s0002", "label": 1 - original},  # valid item...
        bad_item,                                        # ...plus a bad one
    ]})
    assert r.status_code == 422
    assert r.json()["errors"]
    # atomic: the valid item must NOT have been applied
    assert c.get("/labels/s0002").json()["label"] == original


def test_duplicate_sample_id_rejects_whole_batch():
    c = make_client()
    original = c.get("/labels/s0003").json()["label"]
    r = c.post("/corrections", json={"corrections": [
        {"sample_id": "s0003", "label": 0},
        {"sample_id": "s0003", "label": 1},
    ]})
    assert r.status_code == 422
    assert c.get("/labels/s0003").json()["label"] == original


# ---------- correction vs. slow prefetch ----------

def test_correction_during_slow_prefetch_not_blocked_and_visible_at_take():
    """Prefetch for a batch is issued before the correction and finishes after
    it; the taken batch must still use the corrected (take-time) label, and
    the correction call itself must not wait for the slow read."""
    c = make_client(read_delay_ms=800, prefetch_depth=2)
    # s0014 sits in batch 1 (positions 8..15); its prefetch is already in
    # flight (armed at startup) and takes ~800ms.
    t0 = time.monotonic()
    r = c.post("/corrections", json={"corrections": [
        {"sample_id": "s0014", "label": 0},
    ]})
    correction_s = time.monotonic() - t0
    assert r.status_code == 200
    assert correction_s < 0.4, f"correction blocked on prefetch ({correction_s:.2f}s)"

    c.post("/train/next-batch")  # batch 0
    rec = c.post("/train/next-batch").json()  # batch 1, contains s0014
    assert "s0014" in rec["sample_ids"]
    assert rec["labels_used"]["s0014"] == 0  # take-time label wins
    assert rec["label_version"] == 1


def test_take_waits_for_slow_prefetch_and_records_wait():
    c = make_client(read_delay_ms=600, prefetch_depth=1)
    t0 = time.monotonic()
    rec = c.post("/train/next-batch").json()
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert rec["wait_ms"] >= 500  # really waited on the slow read
    assert elapsed_ms >= rec["wait_ms"]


# ---------- snapshot semantics ----------

def test_batch_labels_frozen_after_take():
    c = make_client()
    rec1 = c.post("/train/next-batch").json()
    sid = rec1["sample_ids"][0]
    used = rec1["labels_used"][sid]
    # correct the label AFTER the batch was taken
    c.post("/corrections", json={"corrections": [
        {"sample_id": sid, "label": 1 - used},
    ]})
    # history is immutable
    batches = c.get("/metrics/batches").json()["batches"]
    assert batches[0]["labels_used"][sid] == used
    # ...while the store reflects the correction for future batches
    assert c.get(f"/labels/{sid}").json()["label"] == 1 - used


def test_epoch_order_and_each_sample_exactly_once():
    c = make_client()
    seen: list[str] = []
    for _ in range(N_BATCHES):
        rec = c.post("/train/next-batch").json()
        seen.extend(rec["sample_ids"])
    assert seen == dataset_order()          # original order preserved
    assert len(set(seen)) == N_SAMPLES      # each sample used exactly once
    # epoch exhausted
    r = c.post("/train/next-batch")
    assert r.status_code == 409


def test_reset_starts_new_epoch_same_order():
    c = make_client()
    for _ in range(N_BATCHES):
        c.post("/train/next-batch")
    st = c.post("/train/reset").json()
    assert st["epoch"] == 2
    assert st["batches_remaining"] == N_BATCHES
    rec = c.post("/train/next-batch").json()
    assert rec["epoch"] == 2
    assert rec["sample_ids"] == dataset_order()[:BATCH]


# ---------- metrics ----------

def test_read_counts_one_per_sample_after_full_epoch():
    c = make_client()
    for _ in range(N_BATCHES):
        c.post("/train/next-batch")
    reads = c.get("/metrics/reads").json()["read_counts"]
    assert set(reads) == set(dataset_order())
    assert all(v == 1 for v in reads.values())


def test_metrics_batches_record_labels_and_waits():
    c = make_client(read_delay_ms=300, prefetch_depth=2)
    c.post("/train/next-batch")
    c.post("/train/next-batch")
    batches = c.get("/metrics/batches").json()["batches"]
    assert len(batches) == 2
    for b in batches:
        assert set(b["labels_used"]) == set(b["sample_ids"])
        assert b["wait_ms"] >= 0
        assert "taken_at" in b


def test_model_trains():
    c = make_client()
    w0 = c.get("/model").json()
    assert w0["batches_trained"] == 0
    c.post("/train/next-batch")
    w1 = c.get("/model").json()
    assert w1["batches_trained"] == 1
    assert any(v != 0 for v in w1["weights"].values())


def test_concurrent_takes_are_serialized():
    c = make_client(read_delay_ms=100)
    results: list[dict] = []

    def take():
        results.append(c.post("/train/next-batch").json())

    threads = [threading.Thread(target=take) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    idxs = sorted(r["batch_index"] for r in results)
    assert idxs == [0, 1, 2]  # no batch taken twice, none skipped
