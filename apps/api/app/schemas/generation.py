"""Request and response schemas for personalized rewriting."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.profiles import ProfileSampleInput, Readiness
from app.schemas.samples import MAX_SAMPLES_PER_BATCH

MAX_DRAFT_CHARACTERS = 20_000


class RewriteRequest(BaseModel):
    draft: str = Field(
        min_length=1,
        max_length=MAX_DRAFT_CHARACTERS,
        description="Draft text to rewrite while preserving its meaning and details.",
    )
    samples: list[ProfileSampleInput] = Field(
        min_length=1,
        max_length=MAX_SAMPLES_PER_BATCH,
        description="Writing samples used to derive a transient style profile and examples.",
    )

    @field_validator("draft")
    @classmethod
    def draft_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Draft must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def sample_references_must_be_unique(self) -> "RewriteRequest":
        refs = [
            sample.sample_ref or f"sample-{index}"
            for index, sample in enumerate(self.samples, 1)
        ]
        if len(set(refs)) != len(refs):
            raise ValueError("Resolved sample_ref values must be unique within a request.")
        return self


class GenerationWarning(BaseModel):
    code: Literal["insufficient_profile", "no_representative_examples"]
    message: str


class RewriteResponse(BaseModel):
    rewritten_text: str
    profile_readiness: Readiness
    profile_readiness_reason: str | None = None
    model: str
    warnings: list[GenerationWarning] = Field(default_factory=list)
