"""Mocked HTTP and adapter tests for personalized rewrite generation."""

import asyncio
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.schemas.profiles import ProfileExtractionRequest, ProfileSampleInput
from app.services.generation import gemini
from app.services.generation.gemini import GenerationProviderError
from app.services.profile_extraction.processor import extract_writing_profile_with_samples

ENDPOINT = "/api/v1/generation/rewrite"


async def _post(payload: dict[str, object]):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(ENDPOINT, json=payload)


class _FakeProvider:
    model = "test-model"

    def __init__(self, output: str = "Rewritten text.", error: str | None = None):
        self.output = output
        self.error = error
        self.calls = 0

    def rewrite(self, draft, profile, samples):
        self.calls += 1
        assert profile.readiness == "provisional"
        assert samples[0].sample.normalized_text == "I write clearly."
        if self.error:
            raise GenerationProviderError(self.error)
        return self.output


def _payload(draft: str = "Make this clearer.") -> dict[str, object]:
    return {
        "draft": draft,
        "samples": [{"text": "I write clearly.", "language": "en"}],
    }


def test_rewrite_endpoint_returns_text_readiness_model_and_warning(monkeypatch) -> None:
    provider = _FakeProvider()
    monkeypatch.setattr("app.services.generation.processor.get_gemini_provider", lambda: provider)

    response = asyncio.run(_post(_payload()))

    assert response.status_code == 200
    assert response.json() == {
        "rewritten_text": "Rewritten text.",
        "profile_readiness": "provisional",
        "profile_readiness_reason": response.json()["profile_readiness_reason"],
        "model": "test-model",
        "warnings": [
            {
                "code": "insufficient_profile",
                "message": (
                    "The writing profile has limited independent sample coverage; style matching "
                    "may be less representative."
                ),
            }
        ],
    }
    assert provider.calls == 1


@pytest.mark.parametrize("draft", ["", "   ", "x" * 20_001])
def test_rewrite_endpoint_rejects_empty_or_oversized_draft(draft: str) -> None:
    response = asyncio.run(_post(_payload(draft)))
    assert response.status_code == 422


def test_rewrite_endpoint_reports_missing_configuration(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = asyncio.run(_post(_payload()))
    assert response.status_code == 503
    assert response.json()["detail"] == "Text generation is not configured."


@pytest.mark.parametrize(
    ("category", "expected_status"),
    [("credentials", 502), ("model_unavailable", 503), ("rate_limit", 429),
     ("timeout", 504), ("temporary_failure", 503), ("empty_response", 502)],
)
def test_rewrite_endpoint_maps_provider_failures(monkeypatch, category, expected_status) -> None:
    provider = _FakeProvider(error=category)
    monkeypatch.setattr("app.services.generation.processor.get_gemini_provider", lambda: provider)

    response = asyncio.run(_post(_payload()))

    assert response.status_code == expected_status
    assert "api_key" not in response.text.casefold()
    assert "credentials" not in response.text.casefold() or category == "credentials"


def test_gemini_adapter_handles_empty_sdk_response(monkeypatch) -> None:
    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text=None)

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(gemini.genai, "Client", lambda **kwargs: FakeClient())
    provider = gemini.GeminiRewriteProvider("not-a-real-key", "test-model")
    profile, samples = extract_writing_profile_with_samples(
        ProfileExtractionRequest(samples=[ProfileSampleInput(text="Sample line.")])
    )
    with pytest.raises(GenerationProviderError, match="empty_response"):
        provider.rewrite("Draft", profile, samples)
