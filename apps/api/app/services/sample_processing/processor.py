"""Orchestration for transient writing-sample processing."""

import hashlib
from collections.abc import Sequence

from app.schemas.samples import (
    ProcessedSample,
    ProcessingWarning,
    SampleInput,
    SampleQuality,
)
from app.services.sample_processing.normalizer import normalize_text
from app.services.sample_processing.segmenter import split_paragraph_sentences, split_paragraphs
from app.services.sample_processing.statistics import calculate_statistics

VERY_SHORT_WORD_THRESHOLD = 20


def process_samples(samples: Sequence[SampleInput]) -> list[ProcessedSample]:
    """Normalize, analyze, and flag a batch without retaining it after the call."""
    seen_hashes: set[str] = set()
    results: list[ProcessedSample] = []

    for sample in samples:
        processed_text, was_normalized = normalize_text(sample.text)
        paragraphs = split_paragraphs(processed_text)
        sentences = split_paragraph_sentences(paragraphs)
        statistics = calculate_statistics(processed_text, paragraphs, sentences)
        is_empty = not processed_text.strip()
        digest = hashlib.sha256(processed_text.encode("utf-8")).hexdigest()
        is_duplicate = not is_empty and digest in seen_hashes
        if not is_empty:
            seen_hashes.add(digest)

        warnings: list[ProcessingWarning] = []
        if was_normalized:
            warnings.append(
                ProcessingWarning(
                    code="text_normalized",
                    message=(
                        "Unicode, line endings, or whitespace were normalized; "
                        "original_text preserves the submitted content."
                    ),
                )
            )
        if is_empty:
            warnings.append(
                ProcessingWarning(code="empty_sample", message="The sample contains no text.")
            )
        elif statistics.word_count < VERY_SHORT_WORD_THRESHOLD:
            warnings.append(
                ProcessingWarning(
                    code="very_short_sample",
                    message=(
                        "The sample contains fewer than "
                        f"{VERY_SHORT_WORD_THRESHOLD} words and may be insufficient."
                    ),
                )
            )
        if is_duplicate:
            warnings.append(
                ProcessingWarning(
                    code="duplicate_sample",
                    message="This sample duplicates an earlier normalized sample in this batch.",
                )
            )

        processed = ProcessedSample(
                source_name=sample.source_name,
                original_text=sample.text,
                processed_text=processed_text,
                paragraphs=paragraphs,
                statistics=statistics,
                quality=SampleQuality(
                    is_empty=is_empty,
                    is_very_short=not is_empty
                    and statistics.word_count < VERY_SHORT_WORD_THRESHOLD,
                    is_duplicate=is_duplicate,
                ),
                warnings=warnings,
            )
        processed._sentence_segments = sentences
        results.append(processed)

    return results
