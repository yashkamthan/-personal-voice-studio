"""Tests for the deterministic M2 profile foundation."""

from app.schemas.profiles import (
    EvidenceReference,
    ProfileExtractionRequest,
    ProfileSampleInput,
    ProfileSampleRecord,
    QualitativeSampleInput,
)
from app.schemas.samples import SampleInput
from app.services.profile_extraction.deterministic import (
    ENGLISH_CONTRACTIONS,
    extract_quantitative_profile,
)
from app.services.profile_extraction.evidence import validate_evidence
from app.services.profile_extraction.processor import extract_writing_profile
from app.services.sample_processing.processor import process_samples
from app.services.sample_processing.statistics import count_words
from app.services.sample_processing.tokenization import iter_words


def _record(
    ref: str,
    text: str,
    *,
    context: str | None = None,
    language: str | None = "en",
) -> ProfileSampleRecord:
    sample = process_samples([SampleInput(text=text)])[0]
    return ProfileSampleRecord(
        sample_ref=ref,
        context=context,
        language=language,
        sample=sample,
    )


def test_shared_token_iterator_preserves_m1_word_counts() -> None:
    values = [
        "I'm sure we’re ready; don't worry.",
        "नमस्ते दुनिया। Hello, दुनिया!",
        "कि क़िताब",
        "3.14 and item_2",
        "\u093fword",
    ]

    for text in values:
        assert count_words(text) == len(list(iter_words(text)))
    assert list(iter_words("I'm sure we’re ready; don't worry.")) == [
        "I'm",
        "sure",
        "we’re",
        "ready",
        "don't",
        "worry",
    ]
    assert list(iter_words("नमस्ते दुनिया। Hello, दुनिया!")) == [
        "नमस्ते",
        "दुनिया",
        "Hello",
        "दुनिया",
    ]


def test_m1_sentence_segments_are_reused_without_changing_serialized_fields() -> None:
    sample = process_samples([SampleInput(text="First one. Second one!")])[0]

    assert sample.normalized_text == sample.processed_text
    assert sample.sentence_segments == ["First one.", "Second one!"]
    assert "sentence_segments" not in sample.model_dump()
    assert "normalized_text" not in sample.model_dump()


def test_deterministic_metrics_use_hand_calculated_counts_and_rates() -> None:
    records = [
        _record("a", "I write, and I don't stop. Do you? Great!", context="casual"),
        _record("b", "We write. For example, we write!", context="casual"),
    ]

    profile, _variations = extract_quantitative_profile(records)

    assert profile.sentence_length.mean_words == 3.0
    assert profile.sentence_length.median_words == 2.0
    assert profile.sentence_length.p10_words == 1.0
    assert profile.sentence_length.p90_words == 6.0
    assert profile.sentence_length.sentence_count == 5
    sentence_bands = {item.range: item for item in profile.sentence_length.distribution}
    assert sentence_bands["1-5"].count == 4
    assert sentence_bands["1-5"].proportion == 0.8
    assert profile.paragraph_length.mean_words == 7.5
    paragraph_bands = {item.range: item for item in profile.paragraph_length.distribution}
    assert paragraph_bands["1-25"].count == 2
    assert profile.vocabulary.token_count == 15
    assert profile.vocabulary.unique_token_count == 11
    assert profile.vocabulary.type_token_ratio == 0.7333
    word_length_bands = {item.range: item for item in profile.word_length.distribution}
    assert word_length_bands["1"].count == 2
    assert word_length_bands["7-10"].count == 1
    assert profile.contractions.count == 1
    assert profile.contractions.per_100_words == 6.6667
    assert profile.pronouns.first_person.count == 4
    assert profile.pronouns.second_person.count == 1
    assert profile.questions_and_exclamations.question_sentence_count == 1
    assert profile.questions_and_exclamations.exclamation_sentence_count == 2
    assert profile.questions_and_exclamations.question_sentences_per_100 == 20.0
    assert profile.questions_and_exclamations.exclamation_sentences_per_100 == 40.0
    transitions = {item.expression: item.count for item in profile.transitions.expressions}
    assert transitions["for example"] == 1
    punctuation = {item.mark: item for item in profile.punctuation.marks}
    assert punctuation["."].count == 2
    assert punctuation["."].per_1000_words == 133.3333
    assert punctuation["!"].sentence_ending_share == 0.4
    assert profile.punctuation.sentence_ending_mark_count == 5
    repeated_words = {
        item.expression: item
        for item in profile.repeated_expressions.repeated_content_words
    }
    assert repeated_words["write"].occurrence_count == 3
    assert repeated_words["write"].document_coverage == 2
    repeated_phrases = {
        item.expression: item for item in profile.repeated_expressions.repeated_phrases
    }
    assert repeated_phrases["we write"].occurrence_count == 2
    assert repeated_phrases["we write"].document_coverage == 1
    assert profile.sentence_length.readiness == "provisional"
    assert profile.sentence_length.contributing_sample_count == 2


def test_unlabelled_language_does_not_claim_english_lexical_metrics() -> None:
    profile, _variations = extract_quantitative_profile(
        [_record("a", "I write a short line.", language=None)]
    )

    assert profile.pronouns.readiness == "insufficient"
    assert profile.transitions.readiness == "insufficient"
    assert profile.contractions.readiness == "insufficient"
    assert "explicitly labeled English" in profile.pronouns.reason


def test_explicit_contraction_allowlist_excludes_possessives() -> None:
    record = _record(
        "english-sample",
        "John's note and the company's style changed. I don't agree; we’re ready; it's clear.",
    )

    profile, _variations = extract_quantitative_profile([record])

    assert "don't" in ENGLISH_CONTRACTIONS
    assert "we're" in ENGLISH_CONTRACTIONS
    assert "it's" in ENGLISH_CONTRACTIONS
    assert profile.contractions.count == 3


def test_contractions_case_apostrophes_its_possessives_and_omissions() -> None:
    record = _record(
        "contracted",
        "DON'T don't DoN'T we’re WE’RE We're it's its John's company's "
        "y'all shouldn't've.",
    )
    profile, _ = extract_quantitative_profile([record])
    assert profile.contractions.count == 7


def test_duplicate_and_empty_samples_are_excluded_without_shifting_refs() -> None:
    request = ProfileExtractionRequest(
        samples=[
            ProfileSampleInput(sample_ref="blank", text="", context="casual"),
            ProfileSampleInput(sample_ref="first", text="A real writing sample.", context="email"),
            ProfileSampleInput(
                sample_ref="later-duplicate",
                text="  A   real writing sample.  ",
                context="technical",
            ),
        ]
    )

    profile = extract_writing_profile(request)

    assert [item.sample_ref for item in profile.coverage.samples] == [
        "blank",
        "first",
        "later-duplicate",
    ]
    assert [item.included_in_aggregation for item in profile.coverage.samples] == [
        False,
        True,
        False,
    ]
    assert [item.exclusion_reason for item in profile.coverage.samples] == [
        "empty",
        None,
        "duplicate",
    ]
    assert profile.coverage.contexts == ["casual", "email", "technical"]
    assert profile.coverage.samples_analyzed == 1
    assert profile.coverage.samples_excluded == 2


def test_positional_sample_refs_are_assigned_before_filtering() -> None:
    request = ProfileExtractionRequest(
        samples=[
            ProfileSampleInput(text=""),
            ProfileSampleInput(text="This sample remains at index two."),
        ]
    )

    profile = extract_writing_profile(request)

    assert [item.sample_ref for item in profile.coverage.samples] == ["sample-1", "sample-2"]
    assert profile.coverage.samples[1].included_in_aggregation is True


def test_resolved_sample_ref_collisions_are_rejected() -> None:
    try:
        ProfileExtractionRequest(
            samples=[
                ProfileSampleInput(sample_ref="sample-2", text="First sample."),
                ProfileSampleInput(text="Second sample."),
            ]
        )
    except ValueError as error:
        assert "must be unique" in str(error)
    else:
        raise AssertionError("Expected a collision between supplied and positional refs.")


def test_evidence_validation_accepts_exact_and_whitespace_variants() -> None:
    samples = [_record("sample-a", "A line of text.\n\nA second line.")]

    exact = validate_evidence(
        EvidenceReference(sample_ref="sample-a", quote="A line of text."), samples
    )
    whitespace_variant = validate_evidence(
        EvidenceReference(sample_ref="sample-a", quote="A   line\n of text."), samples
    )

    assert exact.valid is True
    assert whitespace_variant.valid is True


def test_evidence_validation_reports_unknown_ref_and_missing_quote() -> None:
    samples = [_record("sample-a", "A line of text.")]

    unknown = validate_evidence(
        EvidenceReference(sample_ref="sample-missing", quote="A line"), samples
    )
    missing = validate_evidence(EvidenceReference(sample_ref="sample-a", quote=" \n "), samples)

    assert unknown.valid is False
    assert unknown.reason == "unknown_sample_ref"
    assert missing.valid is False
    assert missing.reason == "missing_quote"


def test_evidence_validation_rejects_quote_absent_from_canonical_text() -> None:
    result = validate_evidence(
        EvidenceReference(sample_ref="sample-a", quote="Different wording."),
        [_record("sample-a", "A line of text.")],
    )

    assert result.valid is False
    assert result.reason == "quote_not_found"


def test_context_variations_are_reported_in_one_aggregate_profile() -> None:
    request = ProfileExtractionRequest(
        samples=[
            ProfileSampleInput(
                sample_ref="short-context",
                text="Short sentence. Another short one.",
                context="casual",
            ),
            ProfileSampleInput(
                sample_ref="long-context",
                text=(
                    "This professional sentence contains considerably more words "
                    "than the casual examples."
                ),
                context="professional_email",
            ),
        ]
    )

    profile = extract_writing_profile(request)

    assert profile.variation_warnings == []
    assert {comparison.status for comparison in profile.context_comparisons} == {
        "insufficient_coverage"
    }
    assert {comparison.metric for comparison in profile.context_comparisons} == {
        "mean_sentence_words",
        "mean_paragraph_words",
    }


def test_language_metrics_group_regional_variants_and_exclude_unlabelled() -> None:
    request = ProfileExtractionRequest(
        samples=[
            ProfileSampleInput(sample_ref="en", text="apple apple pear.", language="EN"),
            ProfileSampleInput(sample_ref="en-us", text="apple berry.", language="en_US"),
            ProfileSampleInput(sample_ref="hi", text="किताब घर।", language="hi-IN"),
            ProfileSampleInput(sample_ref="none", text="mystery words."),
        ]
    )
    profile = extract_writing_profile(request)
    vocabulary = profile.quantitative.vocabulary
    by_language = {item.language: item for item in vocabulary.by_language}
    assert set(by_language) == {"en", "hi"}
    assert by_language["en"].sample_refs == ["en", "en-us"]
    assert by_language["en"].token_count == 5
    assert by_language["en"].unique_token_count == 3
    assert by_language["en"].type_token_ratio == 0.6
    assert by_language["hi"].token_count == 2
    assert profile.coverage.unlabelled_language_sample_count == 1
    assert profile.coverage.unlabelled_language_sample_refs == ["none"]
    assert vocabulary.readiness == "insufficient"
    assert profile.quantitative.sentence_length.contributing_sample_count == 4


def test_readiness_uses_distinct_contributing_samples_and_duplicate_measurements() -> None:
    profiles = [
        extract_writing_profile(
            ProfileExtractionRequest(
                samples=[
                    ProfileSampleInput(text=f"Sample number {index}.")
                    for index in range(count)
                ]
            )
        )
        for count in (1, 2, 3)
    ]
    assert [profile.readiness for profile in profiles] == [
        "provisional",
        "provisional",
        "supported",
    ]
    duplicate = extract_writing_profile(
        ProfileExtractionRequest(samples=[
            ProfileSampleInput(text="A retained sentence."),
            ProfileSampleInput(text="A   retained sentence."),
        ])
    )
    assert duplicate.readiness == "insufficient"
    assert duplicate.quantitative.sentence_length.readiness == "provisional"
    assert duplicate.quantitative.sentence_length.mean_words == 3


def test_context_comparison_threshold_statuses() -> None:
    def batch(formal_words: int) -> ProfileExtractionRequest:
        def context_sample(label: str, words: int, index: int) -> ProfileSampleInput:
            sentence = " ".join([f"word{index}"] + ["word"] * (words - 1)) + "."
            text = "\n\n".join(" ".join([sentence] * 3) for _ in range(4))
            return ProfileSampleInput(text=text, context=label)

        return ProfileExtractionRequest(samples=[
            *(context_sample("casual", 4, index) for index in range(3)),
            *(context_sample("formal", formal_words, index + 3) for index in range(3)),
        ])

    same = extract_writing_profile(batch(4))
    different = extract_writing_profile(batch(10))
    same_statuses = {item.metric: item.status for item in same.context_comparisons}
    different_statuses = {item.metric: item.status for item in different.context_comparisons}
    assert same_statuses == {
        "mean_sentence_words": "no_meaningful_variation",
        "mean_paragraph_words": "no_meaningful_variation",
    }
    assert different_statuses == {
        "mean_sentence_words": "meaningful_variation",
        "mean_paragraph_words": "meaningful_variation",
    }
    assert len(different.variation_warnings) == 2


def test_profile_extraction_is_repeatable() -> None:
    request = ProfileExtractionRequest(
        samples=[
            ProfileSampleInput(sample_ref="one", text="I write clearly, for example."),
            ProfileSampleInput(sample_ref="two", text="We write clearly and explain ideas."),
        ]
    )

    first = extract_writing_profile(request).model_dump()
    second = extract_writing_profile(request).model_dump()

    assert first == second


def test_qualitative_input_excludes_original_text() -> None:
    assert set(QualitativeSampleInput.model_fields) == {
        "sample_ref",
        "normalized_text",
        "context",
        "language",
    }
