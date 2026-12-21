"""Isolated qualitative extraction interface; no provider is configured in M2."""

from collections.abc import Sequence
from typing import Protocol

from app.schemas.profiles import QualitativeObservation, QualitativeSampleInput


class QualitativeExtractor(Protocol):
    """Provider boundary for a future evidence-grounded qualitative extractor."""

    def extract(
        self, samples: Sequence[QualitativeSampleInput]
    ) -> list[QualitativeObservation]: ...


class DisabledQualitativeExtractor:
    """Return no interpretive claims until an LLM integration is approved."""

    def extract(
        self, samples: Sequence[QualitativeSampleInput]
    ) -> list[QualitativeObservation]:
        del samples
        return []
