"""Deterministic, explainable measurements over M1-processed samples."""

import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import ceil

from app.schemas.profiles import (
    ContextComparison,
    ContextMeasurement,
    DistributionBand,
    ExpressionFrequency,
    FrequencyMetric,
    LanguageVocabularyMetrics,
    LanguageWordLengthMetrics,
    ParagraphLengthMetrics,
    ProfileSampleRecord,
    PronounMetrics,
    PunctuationMeasurement,
    PunctuationMetrics,
    QuantitativeProfile,
    QuestionExclamationMetrics,
    RepeatedExpression,
    RepeatedExpressionMetrics,
    SentenceLengthMetrics,
    TransitionMetrics,
    VocabularyMetrics,
    WordLengthMetrics,
)
from app.services.profile_extraction.readiness import decide_readiness
from app.services.sample_processing.tokenization import iter_words

CONTEXT_MIN_SAMPLES_PER_LABEL = 3
CONTEXT_MIN_SENTENCES_PER_LABEL = 30
CONTEXT_MIN_PARAGRAPHS_PER_LABEL = 10
CONTEXT_SENTENCE_ABSOLUTE_DIFFERENCE = 2.0
CONTEXT_SENTENCE_RELATIVE_DIFFERENCE = 0.20
CONTEXT_PARAGRAPH_ABSOLUTE_DIFFERENCE = 5.0
CONTEXT_PARAGRAPH_RELATIVE_DIFFERENCE = 0.25

_FIRST_PERSON = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"
}
_SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}
ENGLISH_CONTRACTIONS = frozenset(
    """
    ain't aren't can't could've couldn't couldn't've daren't didn't doesn't don't
    hadn't hasn't haven't
    he'd he'd've he'll he's how'd how'll how's i'd i'd've i'll i'm i've isn't
    it'll it'll've it's let's mightn't might've mustn't needn't she'd she'd've
    she'll she's shouldn't should've that'd that'll that's there'd there'll
    there's they'd they'd've they'll they're they've this'll wasn't we'd
    we'd've we'll we're we've weren't what'd what'll what's when'd when's where'd
    where'll where's who'd who'll who's why'd why'll why's won't wouldn't wouldn't've
    would've
    you'd you'd've you'll you're you've
    """.split()
)
_ENGLISH_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "hers", "him", "his", "i", "if", "in", "into",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours", "she", "that",
    "the", "their", "theirs", "them", "they", "this", "to", "was", "we", "were", "with",
    "you", "your", "yours",
}
TRANSITION_EXPRESSIONS = (
    "as a result", "for example", "for instance", "in addition", "in conclusion",
    "on the other hand", "that said", "therefore", "however", "meanwhile", "finally", "first",
)
_SENTENCE_TERMINATORS = set(".?!।॥")
_CLOSING_MARKS = set('"\'”’»)]}')


def _english_sample(record: ProfileSampleRecord) -> bool:
    return _primary_language(record.language) == "en"


def _primary_language(language: str | None) -> str | None:
    """Normalize a language label and group regional variants by primary code."""
    if language is None or not language.strip():
        return None
    normalized = language.strip().replace("_", "-").casefold()
    if normalized == "english":
        return "en"
    return normalized.split("-", maxsplit=1)[0] or None


def _language_groups(
    samples: Sequence[ProfileSampleRecord],
) -> dict[str, list[ProfileSampleRecord]]:
    groups: dict[str, list[ProfileSampleRecord]] = defaultdict(list)
    for sample in samples:
        language = _primary_language(sample.language)
        if language is not None:
            groups[language].append(sample)
    return dict(sorted(groups.items()))


def _metadata(
    samples: Sequence[ProfileSampleRecord],
    denominator: int,
    *,
    token_count: int | None = None,
    sentence_count: int | None = None,
    paragraph_count: int | None = None,
) -> dict[str, object]:
    contributing_count = len(samples) if denominator > 0 else 0
    decision = decide_readiness(contributing_count, denominator)
    return {
        "readiness": decision.readiness,
        "reason": decision.reason,
        "contributing_sample_count": contributing_count,
        "token_count": token_count,
        "sentence_count": sentence_count,
        "paragraph_count": paragraph_count,
    }


def _percentile(values: list[int], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[max(0, ceil(percentile * len(ordered)) - 1)])


def _english_metadata(
    samples: Sequence[ProfileSampleRecord], denominator: int
) -> dict[str, object]:
    metadata = _metadata(samples, denominator, token_count=denominator)
    if not samples:
        metadata["reason"] = (
            "No samples were explicitly labeled English; English lexical metrics were not inferred."
        )
    return metadata


def _rounded(value: float) -> float:
    return round(value, 4)


def _distribution(
    values: list[int], bands: list[tuple[str, int, int | None]]
) -> list[DistributionBand]:
    result: list[DistributionBand] = []
    for label, lower, upper in bands:
        count = sum(1 for value in values if value >= lower and (upper is None or value <= upper))
        result.append(
            DistributionBand(
                range=label,
                count=count,
                proportion=_rounded(count / len(values)) if values else 0.0,
            )
        )
    return result


def _is_contraction(token: str) -> bool:
    """Match a documented English allowlist, never a generic possessive suffix.

    ``it's`` is counted because the spelling is explicitly listed; distinguishing
    it semantically from ``its`` is impossible without context or the author's intent.
    Name forms such as ``John's`` are not counted unless explicitly allowlisted.
    """
    folded = token.casefold().replace("’", "'")
    return folded in ENGLISH_CONTRACTIONS


def _ending_marks(sentence: str) -> str:
    end = len(sentence.rstrip())
    while end > 0 and sentence[end - 1] in _CLOSING_MARKS:
        end -= 1
    start = end
    while start > 0 and sentence[start - 1] in _SENTENCE_TERMINATORS:
        start -= 1
    return sentence[start:end]


def _phrase_counts(
    samples: Sequence[ProfileSampleRecord],
    sentences_by_ref: dict[str, list[str]],
    min_size: int,
    max_size: int,
) -> dict[tuple[str | None, str], tuple[int, set[str]]]:
    counts: dict[tuple[str | None, str], tuple[int, set[str]]] = {}
    for record in samples:
        language = _primary_language(record.language)
        if language is None:
            continue
        for sentence in sentences_by_ref[record.sample_ref]:
            tokens = [token.casefold() for token in iter_words(sentence)]
            for size in range(min_size, max_size + 1):
                for start in range(max(0, len(tokens) - size + 1)):
                    phrase = " ".join(tokens[start : start + size])
                    key = (language, phrase)
                    previous_count, refs = counts.get(key, (0, set()))
                    refs.add(record.sample_ref)
                    counts[key] = (previous_count + 1, refs)
    return counts


def _repeated_items(
    counts: dict[tuple[str | None, str], tuple[int, set[str]]]
) -> list[RepeatedExpression]:
    repeated = [(key, count, refs) for key, (count, refs) in counts.items() if count >= 2]
    repeated.sort(key=lambda item: (-item[1], item[0][1], item[0][0] or ""))
    return [
        RepeatedExpression(
            expression=phrase,
            language=language,
            occurrence_count=count,
            document_coverage=len(refs),
            sample_refs=sorted(refs),
        )
        for (language, phrase), count, refs in repeated[:20]
    ]


def _language_specific_metrics(
    samples: Sequence[ProfileSampleRecord],
    tokens_by_ref: dict[str, list[str]],
) -> tuple[VocabularyMetrics, WordLengthMetrics]:
    """Calculate lexical metrics only within explicitly labelled primary languages."""
    vocabulary_by_language: list[LanguageVocabularyMetrics] = []
    word_length_by_language: list[LanguageWordLengthMetrics] = []
    for language, language_samples in _language_groups(samples).items():
        tokens = [
            token for sample in language_samples for token in tokens_by_ref[sample.sample_ref]
        ]
        token_count = len(tokens)
        contributing = [sample for sample in language_samples if tokens_by_ref[sample.sample_ref]]
        normalized = [token.casefold() for token in tokens]
        unique_count = len(set(normalized))
        metadata = _metadata(contributing, token_count, token_count=token_count)
        vocabulary_by_language.append(
            LanguageVocabularyMetrics(
                language=language,
                sample_refs=[sample.sample_ref for sample in contributing],
                **metadata,
                unique_token_count=unique_count,
                type_token_ratio=_rounded(unique_count / token_count) if token_count else 0.0,
            )
        )
        word_length_by_language.append(
            LanguageWordLengthMetrics(
                language=language,
                sample_refs=[sample.sample_ref for sample in contributing],
                **metadata,
                distribution=_distribution(
                    [len(token) for token in tokens],
                    [
                        ("1", 1, 1),
                        ("2-3", 2, 3),
                        ("4-6", 4, 6),
                        ("7-10", 7, 10),
                        ("11+", 11, None),
                    ],
                ),
            )
        )

    if len(vocabulary_by_language) == 1:
        language_metric = vocabulary_by_language[0]
        vocabulary = VocabularyMetrics(
            readiness=language_metric.readiness,
            reason=language_metric.reason,
            contributing_sample_count=language_metric.contributing_sample_count,
            token_count=language_metric.token_count,
            sentence_count=None,
            paragraph_count=None,
            unique_token_count=language_metric.unique_token_count,
            type_token_ratio=language_metric.type_token_ratio,
            by_language=vocabulary_by_language,
        )
        length_metric = word_length_by_language[0]
        word_length = WordLengthMetrics(
            readiness=length_metric.readiness,
            reason=length_metric.reason,
            contributing_sample_count=length_metric.contributing_sample_count,
            token_count=length_metric.token_count,
            sentence_count=None,
            paragraph_count=None,
            unit="unicode_code_points",
            distribution=length_metric.distribution,
            by_language=word_length_by_language,
        )
        return vocabulary, word_length

    all_language_samples = [
        sample
        for language_samples in _language_groups(samples).values()
        for sample in language_samples
        if tokens_by_ref[sample.sample_ref]
    ]
    labelled_token_count = sum(
        len(tokens_by_ref[sample.sample_ref]) for sample in all_language_samples
    )
    if vocabulary_by_language:
        reason = "Multiple languages are reported separately; pooled lexical metrics are withheld."
    else:
        reason = "Explicit language labels are required for vocabulary and word-length metrics."
    unavailable = {
        "readiness": "insufficient",
        "reason": reason,
        "contributing_sample_count": len(all_language_samples),
        "token_count": labelled_token_count,
        "sentence_count": None,
        "paragraph_count": None,
    }
    return (
        VocabularyMetrics(
            **unavailable,
            unique_token_count=0,
            type_token_ratio=0.0,
            by_language=vocabulary_by_language,
        ),
        WordLengthMetrics(
            **unavailable,
            unit="unicode_code_points",
            distribution=[],
            by_language=word_length_by_language,
        ),
    )


def extract_quantitative_profile(
    samples: Sequence[ProfileSampleRecord],
) -> tuple[QuantitativeProfile, list[ContextComparison]]:
    """Calculate features from M1's normalized text and existing paragraph splits."""
    tokens_by_ref = {
        record.sample_ref: list(iter_words(record.sample.normalized_text)) for record in samples
    }
    sentences_by_ref = {
        record.sample_ref: record.sample.sentence_segments
        for record in samples
    }
    paragraph_words_by_ref = {
        record.sample_ref: [
            len(list(iter_words(paragraph))) for paragraph in record.sample.paragraphs
        ]
        for record in samples
    }

    all_tokens = [token for tokens in tokens_by_ref.values() for token in tokens]
    token_samples = [record for record in samples if tokens_by_ref[record.sample_ref]]
    all_sentences = [sentence for values in sentences_by_ref.values() for sentence in values]
    sentence_lengths = [len(list(iter_words(sentence))) for sentence in all_sentences]
    paragraph_lengths = [length for values in paragraph_words_by_ref.values() for length in values]
    token_count = len(all_tokens)
    sentence_samples = [record for record in samples if sentences_by_ref[record.sample_ref]]
    paragraph_samples = [
        record for record in samples if paragraph_words_by_ref[record.sample_ref]
    ]

    sentence_length = SentenceLengthMetrics(
        **_metadata(
            sentence_samples,
            len(sentence_lengths),
            token_count=token_count,
            sentence_count=len(sentence_lengths),
        ),
        mean_words=_rounded(statistics.mean(sentence_lengths)) if sentence_lengths else 0.0,
        median_words=float(statistics.median(sentence_lengths)) if sentence_lengths else 0.0,
        p10_words=_percentile(sentence_lengths, 0.1),
        p90_words=_percentile(sentence_lengths, 0.9),
        distribution=_distribution(
            sentence_lengths,
            [("0", 0, 0), ("1-5", 1, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21+", 21, None)],
        ),
    )
    paragraph_length = ParagraphLengthMetrics(
        **_metadata(
            paragraph_samples,
            len(paragraph_lengths),
            token_count=token_count,
            paragraph_count=len(paragraph_lengths),
        ),
        mean_words=_rounded(statistics.mean(paragraph_lengths)) if paragraph_lengths else 0.0,
        median_words=float(statistics.median(paragraph_lengths)) if paragraph_lengths else 0.0,
        p90_words=_percentile(paragraph_lengths, 0.9),
        distribution=_distribution(
            paragraph_lengths,
            [
                ("0", 0, 0),
                ("1-25", 1, 25),
                ("26-50", 26, 50),
                ("51-100", 51, 100),
                ("101+", 101, None),
            ],
        ),
    )

    vocabulary, word_length = _language_specific_metrics(samples, tokens_by_ref)

    english_samples = [
        record
        for record in samples
        if _english_sample(record) and tokens_by_ref[record.sample_ref]
    ]
    english_tokens = [
        token for record in english_samples for token in tokens_by_ref[record.sample_ref]
    ]
    english_token_count = len(english_tokens)
    contractions_count = sum(1 for token in english_tokens if _is_contraction(token))
    contractions = FrequencyMetric(
        **_english_metadata(english_samples, english_token_count),
        count=contractions_count,
        per_100_words=_rounded(contractions_count * 100 / english_token_count)
        if english_token_count
        else 0.0,
    )
    first_count = sum(1 for token in english_tokens if token.casefold() in _FIRST_PERSON)
    second_count = sum(1 for token in english_tokens if token.casefold() in _SECOND_PERSON)
    pronouns = PronounMetrics(
        **_english_metadata(english_samples, english_token_count),
        first_person=FrequencyMetric(
            **_english_metadata(english_samples, english_token_count),
            count=first_count,
            per_100_words=_rounded(first_count * 100 / english_token_count)
            if english_token_count
            else 0.0,
        ),
        second_person=FrequencyMetric(
            **_english_metadata(english_samples, english_token_count),
            count=second_count,
            per_100_words=_rounded(second_count * 100 / english_token_count)
            if english_token_count
            else 0.0,
        ),
    )

    question_count = sum(1 for sentence in all_sentences if "?" in _ending_marks(sentence))
    exclamation_count = sum(1 for sentence in all_sentences if "!" in _ending_marks(sentence))
    questions = QuestionExclamationMetrics(
        **_metadata(
            sentence_samples,
            len(all_sentences),
            token_count=token_count,
            sentence_count=len(all_sentences),
        ),
        question_sentence_count=question_count,
        question_sentences_per_100=_rounded(question_count * 100 / len(all_sentences))
        if all_sentences
        else 0.0,
        exclamation_sentence_count=exclamation_count,
        exclamation_sentences_per_100=_rounded(exclamation_count * 100 / len(all_sentences))
        if all_sentences
        else 0.0,
    )

    punctuation_counts: Counter[str] = Counter(
        character
        for record in samples
        for character in record.sample.normalized_text
        if unicodedata.category(character).startswith("P")
    )
    ending_counts: Counter[str] = Counter(
        mark for sentence in all_sentences for mark in _ending_marks(sentence)
    )
    ending_count = sum(ending_counts.values())
    punctuation = PunctuationMetrics(
        **_metadata(
            token_samples,
            token_count,
            token_count=token_count,
            sentence_count=len(all_sentences),
        ),
        sentence_ending_mark_count=ending_count,
        marks=[
            PunctuationMeasurement(
                mark=mark,
                count=count,
                per_1000_words=_rounded(count * 1000 / token_count) if token_count else 0.0,
                sentence_ending_count=ending_counts[mark],
                sentence_ending_share=_rounded(ending_counts[mark] / ending_count)
                if ending_count
                else 0.0,
            )
            for mark, count in sorted(punctuation_counts.items())
        ],
    )

    transition_counts: Counter[str] = Counter()
    for record in english_samples:
        for sentence in sentences_by_ref[record.sample_ref]:
            tokens = [token.casefold() for token in iter_words(sentence)]
            for expression in TRANSITION_EXPRESSIONS:
                phrase = expression.split()
                for start in range(max(0, len(tokens) - len(phrase) + 1)):
                    if tokens[start : start + len(phrase)] == phrase:
                        transition_counts[expression] += 1
    transitions = TransitionMetrics(
        **_english_metadata(english_samples, english_token_count),
        expressions=[
            ExpressionFrequency(
                expression=expression,
                count=transition_counts[expression],
                per_1000_words=_rounded(transition_counts[expression] * 1000 / english_token_count)
                if english_token_count
                else 0.0,
            )
            for expression in TRANSITION_EXPRESSIONS
            if transition_counts[expression]
        ],
    )

    repeated_words: dict[tuple[str | None, str], tuple[int, set[str]]] = {}
    for record in english_samples:
        words = [token.casefold() for token in tokens_by_ref[record.sample_ref]]
        word_counts = Counter(word for word in words if word not in _ENGLISH_STOP_WORDS)
        for word, count in word_counts.items():
            key = (_primary_language(record.language), word)
            previous_count, refs = repeated_words.get(key, (0, set()))
            refs.add(record.sample_ref)
            repeated_words[key] = (previous_count + count, refs)
    labelled_samples = [
        sample for sample in samples if _primary_language(sample.language) is not None
    ]
    labelled_tokens = sum(
        len(tokens_by_ref[sample.sample_ref]) for sample in labelled_samples
    )
    repeated = RepeatedExpressionMetrics(
        **_metadata(
            [sample for sample in labelled_samples if tokens_by_ref[sample.sample_ref]],
            labelled_tokens,
            token_count=labelled_tokens,
        ),
        repeated_content_words=_repeated_items(repeated_words),
        repeated_phrases=_repeated_items(
            _phrase_counts(labelled_samples, sentences_by_ref, 2, 5)
        ),
    )

    profile = QuantitativeProfile(
        sentence_length=sentence_length,
        paragraph_length=paragraph_length,
        vocabulary=vocabulary,
        word_length=word_length,
        contractions=contractions,
        pronouns=pronouns,
        questions_and_exclamations=questions,
        punctuation=punctuation,
        transitions=transitions,
        repeated_expressions=repeated,
    )
    return profile, _context_comparisons(samples, sentences_by_ref, paragraph_words_by_ref)


def _context_comparison(
    metric: str,
    samples: Sequence[ProfileSampleRecord],
    values_by_ref: dict[str, list[int]],
    *,
    minimum_observations: int,
    absolute_difference: float,
    relative_difference: float,
) -> ContextComparison:
    grouped: dict[str, list[ProfileSampleRecord]] = defaultdict(list)
    for record in samples:
        if record.context:
            grouped[record.context].append(record)
    measurements: list[ContextMeasurement] = []
    per_context_values: dict[str, list[int]] = {}
    for context, records in sorted(grouped.items()):
        values = [value for record in records for value in values_by_ref[record.sample_ref]]
        per_context_values[context] = values
        if values:
            measurements.append(
                ContextMeasurement(
                    context=context,
                    value=_rounded(statistics.mean(values)),
                    sample_refs=[
                        record.sample_ref
                        for record in records
                        if values_by_ref[record.sample_ref]
                    ],
                )
            )

    if len(grouped) < 2:
        status = "insufficient_coverage"
        reason = "At least two labelled contexts are required for comparison."
        difference = None
        overall_mean = None
    elif any(
        len(records) < CONTEXT_MIN_SAMPLES_PER_LABEL
        or len(per_context_values[context]) < minimum_observations
        for context, records in grouped.items()
    ):
        status = "insufficient_coverage"
        reason = (
            f"Each context needs at least {CONTEXT_MIN_SAMPLES_PER_LABEL} distinct samples "
            f"and {minimum_observations} observations; these thresholds are heuristic, "
            "not statistically validated."
        )
        difference = None
        all_values = [value for values in per_context_values.values() for value in values]
        overall_mean = _rounded(statistics.mean(all_values)) if all_values else None
    else:
        context_means = [item.value for item in measurements]
        difference = _rounded(max(context_means) - min(context_means))
        all_values = [value for values in per_context_values.values() for value in values]
        overall_mean = _rounded(statistics.mean(all_values)) if all_values else 0.0
        threshold = max(absolute_difference, relative_difference * overall_mean)
        if difference >= threshold:
            status = "meaningful_variation"
            reason = (
                f"Context means differ by {difference} words, meeting the heuristic absolute "
                f"and relative threshold of {round(threshold, 4)} words. Thresholds are not "
                "statistically validated."
            )
        else:
            status = "no_meaningful_variation"
            reason = (
                f"Context means differ by {difference} words, below the heuristic threshold "
                f"of {round(threshold, 4)} words. Thresholds are not statistically validated."
            )

    return ContextComparison(
        metric=metric,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        reason=reason,
        measurements=measurements,
        difference=difference,
        overall_mean=overall_mean,
        minimum_samples_per_context=CONTEXT_MIN_SAMPLES_PER_LABEL,
        minimum_observations_per_context=minimum_observations,
        absolute_difference_threshold=absolute_difference,
        relative_difference_threshold=relative_difference,
    )


def _context_comparisons(
    samples: Sequence[ProfileSampleRecord],
    sentences_by_ref: dict[str, list[str]],
    paragraph_words_by_ref: dict[str, list[int]],
) -> list[ContextComparison]:
    sentence_words_by_ref = {
        ref: [len(list(iter_words(sentence))) for sentence in sentences]
        for ref, sentences in sentences_by_ref.items()
    }
    return [
        _context_comparison(
            "mean_sentence_words",
            samples,
            sentence_words_by_ref,
            minimum_observations=CONTEXT_MIN_SENTENCES_PER_LABEL,
            absolute_difference=CONTEXT_SENTENCE_ABSOLUTE_DIFFERENCE,
            relative_difference=CONTEXT_SENTENCE_RELATIVE_DIFFERENCE,
        ),
        _context_comparison(
            "mean_paragraph_words",
            samples,
            paragraph_words_by_ref,
            minimum_observations=CONTEXT_MIN_PARAGRAPHS_PER_LABEL,
            absolute_difference=CONTEXT_PARAGRAPH_ABSOLUTE_DIFFERENCE,
            relative_difference=CONTEXT_PARAGRAPH_RELATIVE_DIFFERENCE,
        ),
    ]
