"""FastAPI surface for the single-machine training drill.

Roles:
  * quality inspector -> POST /corrections (atomic batch label fixes)
  * trainer           -> POST /train/next-batch, POST /train/reset
  * anyone            -> GET /metrics/*, /train/status, /model, /samples
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .classifier import LogisticClassifier
from .config import Settings
from .dataset import FEATURE_NAMES, Dataset
from .label_store import CorrectionInvalid, LabelStore
from .metrics import MetricsRegistry
from .schemas import CorrectionRequest
from .service import EpochExhausted, TrainingService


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

    app = FastAPI(title="scratch-inspection training drill")
    app.state.settings = settings
    app.state.dataset = dataset
    app.state.labels = labels
    app.state.classifier = classifier
    app.state.metrics = metrics
    app.state.service = service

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

    return app


app = create_app(Settings.from_env())
