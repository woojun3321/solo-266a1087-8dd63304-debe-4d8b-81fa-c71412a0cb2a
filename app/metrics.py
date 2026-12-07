"""Thread-safe metrics: per-batch training records and per-sample disk read counts."""
from __future__ import annotations

import threading
from collections import Counter
from datetime import datetime, timezone


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._batches: list[dict] = []
        self._read_counts: Counter[str] = Counter()

    def record_batch(
        self,
        *,
        epoch: int,
        batch_index: int,
        sample_ids: list[str],
        labels_used: dict[str, int],
        label_version: int,
        wait_ms: float,
        loss: float,
    ) -> dict:
        record = {
            "epoch": epoch,
            "batch_index": batch_index,
            "sample_ids": list(sample_ids),
            "labels_used": dict(labels_used),
            "label_version": label_version,
            "wait_ms": round(wait_ms, 2),
            "loss": round(loss, 6),
            "taken_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._batches.append(record)
        return record

    def record_reads(self, sample_ids: list[str]) -> None:
        with self._lock:
            self._read_counts.update(sample_ids)

    def batches(self) -> list[dict]:
        with self._lock:
            return [dict(b) for b in self._batches]

    def reads(self) -> dict:
        with self._lock:
            return {
                "read_counts": dict(self._read_counts),
                "total_reads": sum(self._read_counts.values()),
                "samples_read": len(self._read_counts),
            }
