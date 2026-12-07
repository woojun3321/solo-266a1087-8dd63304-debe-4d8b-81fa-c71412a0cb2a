"""Training orchestration: background prefetch + take-time label snapshot.

Flow per batch:
  1. A background pool prefetches the *features* of upcoming batches from
     (simulated slow) disk. Prefetched data carries NO labels.
  2. When the trainer takes the next batch, we wait for that batch's
     prefetch (recording the wait), then snapshot the *labels* from the
     label store at this exact moment.
  3. The snapshot is frozen into the batch record: later corrections never
     rewrite history, and a stale prefetch issued before a correction can
     never overwrite take-time labels (it only carries features).

One epoch consumes every sample exactly once, in original file order.
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from .classifier import LogisticClassifier
from .dataset import Dataset
from .label_store import LabelStore
from .metrics import MetricsRegistry


class EpochExhausted(Exception):
    pass


class TrainingService:
    def __init__(
        self,
        dataset: Dataset,
        labels: LabelStore,
        classifier: LogisticClassifier,
        metrics: MetricsRegistry,
        batch_size: int = 8,
        prefetch_depth: int = 2,
    ) -> None:
        self._dataset = dataset
        self._labels = labels
        self._clf = classifier
        self._metrics = metrics
        self.batch_size = batch_size
        self.prefetch_depth = prefetch_depth
        self.n_batches = math.ceil(len(dataset.order) / batch_size)
        self._epoch = 1
        self._next_idx = 0
        self._take_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="prefetch")
        self._futures: dict[tuple[int, int], Future] = {}
        self._arm_prefetch()

    # ---------------- prefetch machinery ----------------

    def _batch_ids(self, idx: int) -> list[str]:
        lo = idx * self.batch_size
        return self._dataset.order[lo : lo + self.batch_size]

    def _arm_prefetch(self) -> None:
        """Ensure the next `prefetch_depth` batches of this epoch are being read."""
        upper = min(self._next_idx + self.prefetch_depth, self.n_batches)
        for idx in range(self._next_idx, upper):
            key = (self._epoch, idx)
            if key not in self._futures:
                ids = self._batch_ids(idx)
                self._futures[key] = self._pool.submit(self._dataset.read_samples, ids)

    # ---------------- trainer-facing operations ----------------

    def take_next(self) -> dict:
        with self._take_lock:
            if self._next_idx >= self.n_batches:
                raise EpochExhausted(
                    f"epoch {self._epoch} complete: all {self.n_batches} batches used"
                )
            idx = self._next_idx
            ids = self._batch_ids(idx)
            fut = self._futures.pop((self._epoch, idx), None)
            if fut is None:  # not prefetched (e.g. depth 0): read synchronously
                fut = self._pool.submit(self._dataset.read_samples, ids)

            t0 = time.monotonic()
            features = fut.result()  # wait for the (possibly slow) prefetch
            wait_ms = (time.monotonic() - t0) * 1000.0

            # Labels are resolved NOW, at take time -- not at prefetch time.
            labels_used, label_version = self._labels.snapshot(ids)

            X = [features[sid] for sid in ids]
            y = [labels_used[sid] for sid in ids]
            loss = self._clf.partial_fit(X, y)

            record = self._metrics.record_batch(
                epoch=self._epoch,
                batch_index=idx,
                sample_ids=ids,
                labels_used=labels_used,
                label_version=label_version,
                wait_ms=wait_ms,
                loss=loss,
            )
            self._next_idx += 1
            self._arm_prefetch()
            return record

    def reset_epoch(self) -> dict:
        """Start a new epoch: same original order, every sample used once again."""
        with self._take_lock:
            self._epoch += 1
            self._next_idx = 0
            # Stale in-flight prefetches from the old epoch are dropped; they
            # may still finish their disk read (counted honestly in metrics)
            # but their data is never used.
            self._futures = {
                k: f for k, f in self._futures.items() if k[0] == self._epoch
            }
            self._arm_prefetch()
            return self._status()

    def _status(self) -> dict:
        """Caller must hold _take_lock."""
        return {
            "epoch": self._epoch,
            "next_batch_index": self._next_idx,
            "batches_total": self.n_batches,
            "batches_remaining": self.n_batches - self._next_idx,
            "samples_total": len(self._dataset.order),
            "batch_size": self.batch_size,
            "epoch_complete": self._next_idx >= self.n_batches,
            "prefetch_in_flight": [
                {"epoch": e, "batch_index": i}
                for (e, i), f in sorted(self._futures.items())
                if not f.done()
            ],
        }

    def status(self) -> dict:
        with self._take_lock:
            return self._status()
