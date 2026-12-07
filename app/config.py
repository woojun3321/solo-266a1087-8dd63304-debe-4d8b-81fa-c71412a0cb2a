"""Runtime settings, overridable via environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    dataset_path: str = "data/samples.jsonl"
    batch_size: int = 8
    prefetch_depth: int = 2
    read_delay_ms: int = 500  # simulated slow disk per batch read
    lr: float = 0.5           # classifier learning rate
    inner_epochs: int = 25    # gradient steps per batch

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            dataset_path=os.getenv("DATASET_PATH", cls.dataset_path),
            batch_size=int(os.getenv("BATCH_SIZE", cls.batch_size)),
            prefetch_depth=int(os.getenv("PREFETCH_DEPTH", cls.prefetch_depth)),
            read_delay_ms=int(os.getenv("READ_DELAY_MS", cls.read_delay_ms)),
            lr=float(os.getenv("LR", cls.lr)),
            inner_epochs=int(os.getenv("INNER_EPOCHS", cls.inner_epochs)),
        )
