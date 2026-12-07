from __future__ import annotations

from pydantic import BaseModel, Field


class CorrectionItem(BaseModel):
    sample_id: str = Field(min_length=1)
    label: int  # validated against LabelStore.VALID_LABELS in the route


class CorrectionRequest(BaseModel):
    corrections: list[CorrectionItem] = Field(min_length=1)
