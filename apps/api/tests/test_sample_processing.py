"""Tests for writing-sample processing and its HTTP endpoints."""

import asyncio
import unicodedata

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.main import app
from app.schemas.samples import ProcessBatchRequest, SampleInput
from app.services.sample_processing.extractor import decode_text_file
from app.services.sample_processing.normalizer import normalize_text
from app.services.sample_processing.processor import process_samples
from app.services.sample_processing.segmenter import split_paragraphs, split_sentences
from app.services.sample_processing.statistics import calculate_statistics, count_words


def test_empty_and_whitespace_only_samples_are_flagged_not_rejected() -> None:
    first, second = process_samples([SampleInput(text=""), SampleInput(text=" \t\n ")])

    assert first.quality.is_empty is True
    assert second.quality.is_empty is True
    assert first.quality.is_duplicate is False
    assert second.quality.is_duplicate is False
    assert first.statistics.sentence_count == 0
    assert first.statistics.average_words_per_sentence == 0
    assert first.statistics.average_characters_per_sentence == 0


def test_normal_english_and_paragraphs_preserve_text() -> None:
    text = "I write in my own voice. I like clear sentences!\n\nThis is another paragraph?"

    result = process_samples([SampleInput(text=text)])[0]

    assert result.original_text == text
    assert result.processed_text == text
    assert result.paragraphs == [
        "I write in my own voice. I like clear sentences!",
        "This is another paragraph?",
    ]
    assert result.statistics.sentence_count == 3
    assert result.statistics.paragraph_count == 2


def test_single_line_breaks_remain_inside_a_paragraph() -> None:
    paragraphs = split_paragraphs("First line.\nSecond line.\n\nSecond paragraph.")

    assert paragraphs == ["First line.\nSecond line.", "Second paragraph."]


def test_hindi_mixed_text_and_combining_marks_are_counted() -> None:
    text = "नमस्ते दुनिया। Hello, दुनिया!"

    assert count_words(text) == 4
    assert split_sentences(text) == ["नमस्ते दुनिया।", "Hello, दुनिया!"]
    assert count_words("कि क़िताब") == 2


def test_unicode_is_normalized_to_nfc_and_original_is_preserved() -> None:
    decomposed = "Cafe\u0301 is nice."

    result = process_samples([SampleInput(text=decomposed)])[0]

    assert result.original_text == decomposed
    assert result.processed_text == unicodedata.normalize("NFC", decomposed)
    assert result.warnings[0].code == "text_normalized"


def test_line_endings_and_horizontal_whitespace_are_normalized() -> None:
    original = "  A\t  sentence.  \r\n\r\n  Next\rline.  "

    processed, changed = normalize_text(original)

    assert processed == "A sentence.\n\nNext\nline."
    assert changed is True


def test_contractions_remain_single_words() -> None:
    assert count_words("I'm sure we’re ready; don't worry.") == 6
    assert len(split_sentences("I'm sure we’re ready; don't worry.")) == 1


def test_decimal_numbers_do_not_split_sentences() -> None:
    assert split_sentences("Pi is about 3.14. That is enough.") == [
        "Pi is about 3.14.",
        "That is enough.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Rao spoke to Mr. Shah. They left.",
        "Use e.g. a short example. Then continue.",
        "That is i.e. the point. Another follows.",
        "The U.S. team arrived. They won.",
        '"Dr. Rao spoke." Then she left.',
    ],
)
def test_common_abbreviations_do_not_create_false_sentences(text: str) -> None:
    assert len(split_sentences(text)) == 2


def test_ellipsis_and_mixed_terminal_punctuation_are_single_boundaries() -> None:
    assert split_sentences("Wait... really?! Yes.") == ["Wait...", "really?!", "Yes."]


def test_hindi_danda_and_unterminated_trailing_sentence_are_counted() -> None:
    assert split_sentences("पहला वाक्य। दूसरा वाक्य") == ["पहला वाक्य।", "दूसरा वाक्य"]


def test_duplicates_are_normalized_case_and_punctuation_sensitive() -> None:
    results = process_samples(
        [
            SampleInput(text="Hello, world!"),
            SampleInput(text="  Hello,   world!  "),
            SampleInput(text="hello, world!"),
            SampleInput(text="Hello world!"),
        ]
    )

    assert [sample.quality.is_duplicate for sample in results] == [False, True, False, False]
    assert results[1].warnings[-1].code == "duplicate_sample"


def test_short_sample_is_flagged_but_retained() -> None:
    result = process_samples([SampleInput(text="A short sample.")])[0]

    assert result.processed_text == "A short sample."
    assert result.quality.is_very_short is True
    assert "very_short_sample" in [warning.code for warning in result.warnings]


def test_statistics_use_defined_counts_and_averages() -> None:
    text = "One two. Three!"
    statistics = calculate_statistics(text, split_paragraphs(text))

    assert statistics.character_count == len(text)
    assert statistics.word_count == 3
    assert statistics.sentence_count == 2
    assert statistics.paragraph_count == 1
    assert statistics.average_words_per_sentence == 1.5
    assert statistics.average_characters_per_sentence == 7.0


def test_utf8_and_utf8_bom_files_decode_strictly() -> None:
    assert decode_text_file("नमस्ते".encode()) == "नमस्ते"
    assert decode_text_file(b"\xef\xbb\xbfHello") == "Hello"


def test_invalid_utf8_is_rejected() -> None:
    with pytest.raises(UnicodeDecodeError):
        decode_text_file(b"hello\xff")


def test_request_schema_enforces_nonempty_batches_and_sample_limit() -> None:
    with pytest.raises(ValidationError):
        ProcessBatchRequest(samples=[])
    with pytest.raises(ValidationError):
        ProcessBatchRequest(samples=[SampleInput(text="x") for _ in range(11)])
    with pytest.raises(ValidationError):
        SampleInput(text="x" * 100_001)


async def _request(method: str, path: str, **kwargs):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.request(method, path, **kwargs)


def test_pasted_text_endpoint_returns_validated_response() -> None:
    response = asyncio.run(
        _request(
            "POST",
            "/api/v1/samples/process",
            json={"samples": [{"text": "Hello there."}]},
        )
    )

    assert response.status_code == 200
    body = response.json()
    assert body["samples"][0]["processed_text"] == "Hello there."
    assert body["samples"][0]["statistics"]["sentence_count"] == 1


def test_upload_endpoint_accepts_utf8_and_bom_files() -> None:
    response = asyncio.run(
        _request(
            "POST",
            "/api/v1/samples/upload",
            files=[
                ("files", ("plain.txt", b"Hello.", "text/plain")),
                ("files", ("bom.txt", b"\xef\xbb\xbfNamaste.", "text/plain")),
            ],
        )
    )

    assert response.status_code == 200
    assert [sample["processed_text"] for sample in response.json()["samples"]] == [
        "Hello.",
        "Namaste.",
    ]


def test_upload_endpoint_rejects_invalid_utf8_and_unsupported_format() -> None:
    invalid = asyncio.run(
        _request(
            "POST",
            "/api/v1/samples/upload",
            files=[("files", ("bad.txt", b"bad\xff", "text/plain"))],
        )
    )
    unsupported = asyncio.run(
        _request(
            "POST",
            "/api/v1/samples/upload",
            files=[("files", ("sample.docx", b"not a txt", "application/octet-stream"))],
        )
    )

    assert invalid.status_code == 400
    assert unsupported.status_code == 415


def test_upload_endpoint_rejects_oversized_files() -> None:
    response = asyncio.run(
        _request(
            "POST",
            "/api/v1/samples/upload",
            files=[("files", ("large.txt", b"x" * (1024 * 1024 + 1), "text/plain"))],
        )
    )

    assert response.status_code == 413


def test_health_endpoint_remains_available() -> None:
    response = asyncio.run(_request("GET", "/health"))

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
