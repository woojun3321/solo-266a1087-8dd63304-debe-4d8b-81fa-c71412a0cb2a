"""Thread-safe label store.

Labels live here, separate from prefetched features. A batch's labels are
resolved (snapshotted) under the lock at the moment the batch is taken for
training -- never at prefetch time -- so a correction that lands while a
slow prefetch is still in flight is reflected in the taken batch.
"""
from __future__ import annotations

import threading


class CorrectionInvalid(Exception):
    def __init__(self, errors: list[dict]) -> None:
        super().__init__(f"invalid correction batch: {errors}")
        self.errors = errors


class LabelStore:
    VALID_LABELS = (0, 1)  # 0 = good, 1 = scratch

    def __init__(self, initial: dict[str, int]) -> None:
        self._lock = threading.Lock()
        self._labels = dict(initial)
        self._version = 0  # bumped once per applied correction batch

    def snapshot(self, ids: list[str]) -> tuple[dict[str, int], int]:
        """Current labels for `ids` plus the store version, atomically."""
        with self._lock:
            return {sid: self._labels[sid] for sid in ids}, self._version

    def get_all(self) -> tuple[dict[str, int], int]:
        with self._lock:
            return dict(self._labels), self._version

    def get(self, sample_id: str) -> int | None:
        with self._lock:
            return self._labels.get(sample_id)

    def apply_corrections(
        self, corrections: list[tuple[str, int]], known_ids: set[str]
    ) -> int:
        """Validate the whole batch, then apply it atomically.

        Any invalid item (unknown sample, invalid label value, duplicate
        sample_id within the request) rejects the entire batch: nothing is
        applied. Never touches the prefetch machinery, so it returns
        immediately even while slow disk reads are in flight.
        """
        errors: list[dict] = []
        seen: set[str] = set()
        for pos, (sid, label) in enumerate(corrections):
            if sid in seen:
                errors.append(
                    {"index": pos, "sample_id": sid,
                     "error": "duplicate sample_id within correction batch"}
                )
            seen.add(sid)
            if sid not in known_ids:
                errors.append(
                    {"index": pos, "sample_id": sid, "error": "unknown sample_id"}
                )
            if label not in self.VALID_LABELS:
                errors.append(
                    {"index": pos, "sample_id": sid,
                     "error": f"label must be one of {list(self.VALID_LABELS)}"}
                )
        if errors:
            raise CorrectionInvalid(errors)
        with self._lock:
            for sid, label in corrections:
                self._labels[sid] = label
            self._version += 1
            return self._version
