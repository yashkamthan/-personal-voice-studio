"""Orchestrate profile extraction and personalized rewriting."""

from collections.abc import Callable

from fastapi import HTTPException

from app.schemas.generation import GenerationWarning, RewriteRequest, RewriteResponse
from app.schemas.profiles import ProfileExtractionRequest
from app.services.generation.gemini import (
    GeminiRewriteProvider,
    GenerationProviderError,
    get_gemini_provider,
)
from app.services.profile_extraction.processor import extract_writing_profile_with_samples


def rewrite_draft(
    request: RewriteRequest,
    provider_factory: Callable[[], GeminiRewriteProvider] | None = None,
) -> RewriteResponse:
    """Create a transient M2 profile and ask Gemini for one rewrite."""
    profile_request = ProfileExtractionRequest(samples=request.samples)
    profile, records = extract_writing_profile_with_samples(profile_request)
    warnings: list[GenerationWarning] = []
    if profile.readiness != "supported":
        warnings.append(
            GenerationWarning(
                code="insufficient_profile",
                message=(
                    "The writing profile has limited independent sample coverage; style matching "
                    "may be less representative."
                ),
            )
        )
    if not records:
        warnings.append(
            GenerationWarning(
                code="no_representative_examples",
                message="No non-empty unique writing examples were available for generation.",
            )
        )
    try:
        provider = (provider_factory or get_gemini_provider)()
        rewritten = provider.rewrite(request.draft, profile, records)
    except GenerationProviderError as error:
        _raise_http_error(error)
    return RewriteResponse(
        rewritten_text=rewritten,
        profile_readiness=profile.readiness,
        profile_readiness_reason=profile.readiness_reason,
        model=provider.model,
        warnings=warnings,
    )


def _raise_http_error(error: GenerationProviderError) -> None:
    status_and_message = {
        "missing_configuration": (503, "Text generation is not configured."),
        "credentials": (502, "The text generation provider rejected its credentials."),
        "model_unavailable": (503, "The configured text generation model is unavailable."),
        "rate_limit": (429, "The text generation provider is rate limited or quota is exhausted."),
        "temporary_failure": (503, "The text generation provider is temporarily unavailable."),
        "timeout": (504, "The text generation provider timed out."),
        "empty_response": (502, "The text generation provider returned no usable text."),
        "provider_failure": (502, "The text generation provider request failed."),
    }
    status_code, detail = status_and_message.get(
        error.category, (502, "The text generation provider request failed.")
    )
    raise HTTPException(status_code=status_code, detail=detail) from error
