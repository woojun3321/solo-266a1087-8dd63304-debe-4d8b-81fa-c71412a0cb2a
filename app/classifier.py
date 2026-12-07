"""Small binary classifier (logistic regression, SGD) trained batch by batch."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelSnapshot:
    """Immutable copy of the complete model after the latest finished batch."""

    weights: tuple[float, ...]
    bias: float
    batches_trained: int


class LogisticClassifier:
    def __init__(self, n_features: int, lr: float = 0.5, inner_epochs: int = 25,
                 feature_names: list[str] | None = None) -> None:
        self._lock = threading.Lock()
        self._w = np.zeros(n_features, dtype=float)
        self._b = 0.0
        self._lr = lr
        self._inner_epochs = inner_epochs
        self._feature_names = feature_names or [f"f{i}" for i in range(n_features)]
        self._batches_trained = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    def partial_fit(self, X: list[list[float]], y: list[int]) -> float:
        Xa = np.asarray(X, dtype=float)
        ya = np.asarray(y, dtype=float)
        with self._lock:
            for _ in range(self._inner_epochs):
                p = self._sigmoid(Xa @ self._w + self._b)
                g = p - ya
                self._w -= self._lr * (Xa.T @ g) / len(ya)
                self._b -= self._lr * float(g.mean())
            p = np.clip(self._sigmoid(Xa @ self._w + self._b), 1e-9, 1 - 1e-9)
            loss = float(-(ya * np.log(p) + (1 - ya) * np.log(1 - p)).mean())
            self._batches_trained += 1
        return loss

    def snapshot(self) -> ModelSnapshot:
        """Return a deep-enough copy of the full current model.

        Used by trial evaluation opening: the trial freezes the model of the
        most recently completed training batch, so later ``partial_fit``
        calls (subsequent training) cannot change trial scores.
        """
        with self._lock:
            return ModelSnapshot(
                weights=tuple(float(w) for w in self._w),
                bias=float(self._b),
                batches_trained=self._batches_trained,
            )

    def state(self) -> dict:
        with self._lock:
            return {
                "weights": {
                    name: round(float(w), 6)
                    for name, w in zip(self._feature_names, self._w)
                },
                "bias": round(self._b, 6),
                "batches_trained": self._batches_trained,
            }
