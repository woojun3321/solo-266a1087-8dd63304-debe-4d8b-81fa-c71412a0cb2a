from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, AliasChoices


class CorrectionItem(BaseModel):
    sample_id: str = Field(min_length=1)
    label: int  # validated against LabelStore.VALID_LABELS in the route


class CorrectionRequest(BaseModel):
    corrections: list[CorrectionItem] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Rejection-threshold trial evaluation (判废阈值试评)
#
# The canonical wire contract mirrors the rest of the API (snake_case); the
# AliasChoices keep the endpoints tolerant of a few equally natural key
# spellings used by different clients.
# ---------------------------------------------------------------------------


class TrialPieceIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    piece_id: str = Field(
        min_length=1,
        validation_alias=AliasChoices("piece_id", "id", "sample_id"),
    )
    label: int = Field(
        validation_alias=AliasChoices(
            "label", "existing_label", "original_label", "initial_label", "old_label"
        )
    )
    features: object = Field(
        validation_alias=AliasChoices(
            "features", "feature", "feature_values", "values", "x"
        )
    )


class TrialCreateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    evaluation_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("evaluation_id", "trial_id", "id"),
    )
    pieces: list[TrialPieceIn] = Field(
        min_length=1,
        validation_alias=AliasChoices("pieces", "trial_pieces", "trials", "samples"),
    )
    max_false_reject: int = Field(
        ge=0,
        validation_alias=AliasChoices(
            "max_false_reject",
            "max_false_rejections",
            "max_false_rejection",
            "false_reject_limit",
            "false_reject_allowance",
            "allowed_false_reject",
        ),
    )
    max_missed: int = Field(
        ge=0,
        validation_alias=AliasChoices(
            "max_missed",
            "max_misses",
            "max_miss",
            "miss_limit",
            "max_missed_count",
            "missed_detection_limit",
            "allowed_missed",
        ),
    )


class SupplementItemIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    piece_id: str = Field(
        min_length=1,
        validation_alias=AliasChoices("piece_id", "id", "sample_id", "trial_piece_id"),
    )
    label: int = Field(
        validation_alias=AliasChoices(
            "label", "supplement_label", "new_label", "corrected_label"
        )
    )


class SupplementRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    trial_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("trial_id", "evaluation_id", "id"),
    )
    supplements: list[SupplementItemIn] = Field(
        min_length=1,
        validation_alias=AliasChoices(
            "supplements",
            "labels",
            "items",
            "corrections",
            "updates",
            "supplement_items",
        ),
    )
