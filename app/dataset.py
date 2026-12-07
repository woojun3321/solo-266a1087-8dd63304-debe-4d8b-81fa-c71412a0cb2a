"""Sample dataset on disk (JSONL). Startup builds a lightweight catalog;
training-time reads go back to disk per batch (simulated slow disk) and are
counted per sample."""
from __future__ import annotations

import json
import time
from pathlib import Path

FEATURE_NAMES = ["length_mm", "width_mm", "depth_um", "contrast", "edge_sharpness"]


class Dataset:
    def __init__(self, path: str, read_delay_ms: int = 0, metrics=None) -> None:
        self.path = Path(path)
        self.read_delay_s = read_delay_ms / 1000.0
        self._metrics = metrics
        self.order: list[str] = []          # original file order = epoch order
        self._initial_labels: dict[str, int] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sid = rec["sample_id"]
                self.order.append(sid)
                self._initial_labels[sid] = int(rec["label"])

    @property
    def initial_labels(self) -> dict[str, int]:
        return dict(self._initial_labels)

    @property
    def sample_ids(self) -> set[str]:
        return set(self._initial_labels)

    def read_samples(self, ids: list[str]) -> dict[str, list[float]]:
        """Read feature vectors for `ids` from the JSONL file on disk.

        Every matched sample counts as one disk read. An artificial delay
        simulates a slow disk so prefetch/correction interleavings are
        observable in the drill.
        """
        wanted = set(ids)
        found: dict[str, list[float]] = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sid = rec["sample_id"]
                if sid in wanted:
                    found[sid] = [float(rec["features"][k]) for k in FEATURE_NAMES]
                    if len(found) == len(wanted):
                        break
        if self.read_delay_s > 0:
            time.sleep(self.read_delay_s)  # simulate slow disk
        missing = wanted - found.keys()
        if missing:
            raise KeyError(f"samples not found on disk: {sorted(missing)}")
        if self._metrics is not None:
            self._metrics.record_reads(list(ids))
        return {sid: found[sid] for sid in ids}
