"""HTTP integration coverage for the M2 profile route and the unchanged M1 route."""

import asyncio

from httpx import ASGITransport, AsyncClient

from app.main import app


async def _post(path: str, payload: dict[str, object]):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(path, json=payload)


def test_profile_route_extracts_normal_multi_sample_profile() -> None:
    response = asyncio.run(
        _post(
            "/api/v1/profiles/extract",
            {
                "samples": [
                    {
                        "sample_ref": "mail-one",
                        "text": "I recommend the shorter option. For example, it is clear.",
                        "context": "professional_email",
                        "language": "en",
                    },
                    {
                        "sample_ref": "note-two",
                        "text": "We can explain this simply. What do you think?",
                        "context": "casual_message",
                        "language": "en",
                    },
                ]
            },
        )
    )

    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == "provisional"
    assert body["coverage"]["samples_analyzed"] == 2
    assert [sample["sample_ref"] for sample in body["coverage"]["samples"]] == [
        "mail-one",
        "note-two",
    ]
    assert body["qualitative_observations"] == []
    assert body["quantitative"]["sentence_length"]["sentence_count"] == 4


def test_profile_route_handles_all_empty_and_duplicate_batches() -> None:
    empty_response = asyncio.run(
        _post(
            "/api/v1/profiles/extract",
            {"samples": [{"text": " "}, {"text": "\n\t"}]},
        )
    )
    duplicate_response = asyncio.run(
        _post(
            "/api/v1/profiles/extract",
            {"samples": [{"text": "Same sample."}, {"text": " Same   sample. "}]},
        )
    )

    assert empty_response.status_code == 200
    empty_body = empty_response.json()
    assert empty_body["readiness"] == "insufficient"
    assert empty_body["coverage"]["samples_excluded"] == 2
    assert empty_body["quantitative"]["sentence_length"]["readiness"] == "insufficient"

    assert duplicate_response.status_code == 200
    duplicate_body = duplicate_response.json()
    assert duplicate_body["readiness"] == "insufficient"
    assert duplicate_body["quantitative"]["sentence_length"]["readiness"] == "provisional"
    assert duplicate_body["coverage"]["samples_analyzed"] == 1
    assert duplicate_body["coverage"]["samples"][1]["exclusion_reason"] == "duplicate"
    assert duplicate_body["qualitative_observations"] == []


def test_profile_route_returns_422_for_invalid_request() -> None:
    response = asyncio.run(_post("/api/v1/profiles/extract", {"samples": []}))

    assert response.status_code == 422
    assert response.json()["detail"]


def test_profile_route_rejects_duplicate_refs_and_limits() -> None:
    duplicate_refs = asyncio.run(_post(
        "/api/v1/profiles/extract",
        {"samples": [
            {"sample_ref": "sample-2", "text": "First."},
            {"text": "Second."},
        ]},
    ))
    too_many = asyncio.run(_post(
        "/api/v1/profiles/extract",
        {"samples": [{"text": f"Sample {index}."} for index in range(11)]},
    ))
    too_long = asyncio.run(_post(
        "/api/v1/profiles/extract", {"samples": [{"text": "x" * 100_001}]}
    ))
    assert duplicate_refs.status_code == 422
    assert too_many.status_code == 422
    assert too_long.status_code == 422


def test_openapi_documents_language_sensitive_metric_limits() -> None:
    schema = app.openapi()
    sample_language = schema["components"]["schemas"]["ProfileSampleInput"]["properties"][
        "language"
    ]
    vocabulary_ttr = schema["components"]["schemas"]["VocabularyMetrics"]["properties"][
        "type_token_ratio"
    ]
    word_unit = schema["components"]["schemas"]["WordLengthMetrics"]["properties"]["unit"]
    frequency_scope = schema["components"]["schemas"]["FrequencyMetric"]["properties"][
        "language_scope"
    ]
    assert "not auto-detected" in sample_language["description"]
    assert "sample length" in vocabulary_ttr["description"]
    assert "code points" in word_unit["description"]
    assert "English-only" in frequency_scope["description"]


def test_m1_sample_processing_response_shape_is_unchanged() -> None:
    response = asyncio.run(
        _post(
            "/api/v1/samples/process",
            {"samples": [{"text": "A sentence."}]},
        )
    )

    assert response.status_code == 200
    sample = response.json()["samples"][0]
    assert set(sample) == {
        "source_name",
        "original_text",
        "processed_text",
        "paragraphs",
        "statistics",
        "quality",
        "warnings",
    }
    assert sample["processed_text"] == "A sentence."
