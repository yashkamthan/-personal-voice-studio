"""Evidence reference validation against canonical M1 normalized text."""

from collections.abc import Sequence

from app.schemas.profiles import EvidenceReference, EvidenceValidation, ProfileSampleRecord


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def validate_evidence(
    evidence: EvidenceReference,
    samples: Sequence[ProfileSampleRecord],
) -> EvidenceValidation:
    """Check a quoted excerpt against a sample's canonical normalized text.

    Whitespace is collapsed on both sides so line wrapping and paragraph spacing
    differences do not make an otherwise exact quote fail validation.
    """
    sample = next((item for item in samples if item.sample_ref == evidence.sample_ref), None)
    if sample is None:
        return EvidenceValidation(valid=False, reason="unknown_sample_ref")
    quote = _collapse_whitespace(evidence.quote)
    if not quote:
        return EvidenceValidation(valid=False, reason="missing_quote")
    canonical_text = _collapse_whitespace(sample.sample.normalized_text)
    if quote not in canonical_text:
        return EvidenceValidation(valid=False, reason="quote_not_found")
    return EvidenceValidation(valid=True)
