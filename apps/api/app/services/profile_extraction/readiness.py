"""Shared coverage-based readiness decisions for profile and metric groups."""

from dataclasses import dataclass

from app.schemas.profiles import Readiness

SUPPORTED_SAMPLE_COUNT = 3


@dataclass(frozen=True)
class ReadinessDecision:
    readiness: Readiness
    reason: str


def decide_readiness(contributing_sample_count: int, denominator: int) -> ReadinessDecision:
    """Assess metric coverage, not statistical confidence."""
    if contributing_sample_count <= 0 or denominator <= 0:
        return ReadinessDecision(
            readiness="insufficient",
            reason="No eligible observations were available for this metric.",
        )
    if contributing_sample_count < SUPPORTED_SAMPLE_COUNT:
        return ReadinessDecision(
            readiness="provisional",
            reason=(
                f"Measurements use {contributing_sample_count} distinct sample(s); "
                f"at least {SUPPORTED_SAMPLE_COUNT} are required for supported coverage."
            ),
        )
    return ReadinessDecision(
        readiness="supported",
        reason=(
            f"Measurements span at least {SUPPORTED_SAMPLE_COUNT} distinct samples; "
            "this is not a statistical confidence guarantee."
        ),
    )
