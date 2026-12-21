"""Typed schemas for transient writing-profile extraction."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.samples import MAX_SAMPLES_PER_BATCH, ProcessedSample, SampleInput

Readiness = Literal["insufficient", "provisional", "supported"]
Confidence = Literal["low", "moderate", "high"]
QualitativeFacet = Literal[
    "formality",
    "tone",
    "directness",
    "sentence_construction",
    "personal_examples",
    "humour",
    "expressive_language",
    "explanation_style",
]


class ProfileSampleInput(SampleInput):
    """A sample with optional caller-provided stable reference and context labels."""

    sample_ref: str | None = Field(default=None, min_length=1, max_length=100)
    context: str | None = Field(default=None, max_length=100)
    language: str | None = Field(
        default=None,
        max_length=50,
        description=(
            "Optional BCP 47-style language label (for example en, hi, or en-IN). "
            "Language-sensitive metrics require an explicit label; text is not auto-detected."
        ),
    )


class ProfileExtractionRequest(BaseModel):
    """A transient batch from which one aggregate profile is calculated."""

    samples: list[ProfileSampleInput] = Field(min_length=1, max_length=MAX_SAMPLES_PER_BATCH)

    @model_validator(mode="after")
    def validate_resolved_sample_refs(self) -> "ProfileExtractionRequest":
        refs = [
            sample.sample_ref or f"sample-{index}"
            for index, sample in enumerate(self.samples, 1)
        ]
        if len(set(refs)) != len(refs):
            raise ValueError("Resolved sample_ref values must be unique within a request.")
        return self


class ProfileSampleRecord(BaseModel):
    """Processed sample plus stable request metadata used by M2 services."""

    sample_ref: str
    context: str | None = None
    language: str | None = None
    sample: ProcessedSample


class QualitativeSampleInput(BaseModel):
    """Minimal normalized input available to a future qualitative provider."""

    sample_ref: str
    normalized_text: str
    context: str | None = None
    language: str | None = None


class CoverageWarning(BaseModel):
    code: str
    message: str
    sample_refs: list[str] = Field(default_factory=list)


class SampleCoverage(BaseModel):
    sample_ref: str
    source_name: str | None = None
    context: str | None = None
    language: str | None = None
    included_in_aggregation: bool
    exclusion_reason: Literal["empty", "duplicate"] | None = None
    word_count: int
    is_very_short: bool


class ProfileCoverage(BaseModel):
    samples_received: int
    samples_analyzed: int
    samples_excluded: int
    total_word_count: int
    contexts: list[str]
    languages: list[str]
    unlabelled_language_sample_count: int
    unlabelled_language_sample_refs: list[str]
    samples: list[SampleCoverage]
    warnings: list[CoverageWarning]


class MetricReadiness(BaseModel):
    """Availability and denominators for one metric group.

    ``supported`` means three or more distinct samples contribute. It is a
    coverage label, not a statistical confidence guarantee.
    """

    readiness: Readiness
    reason: str | None = None
    contributing_sample_count: int = Field(ge=0)
    token_count: int | None = Field(default=None, ge=0)
    sentence_count: int | None = Field(default=None, ge=0)
    paragraph_count: int | None = Field(default=None, ge=0)


class DistributionBand(BaseModel):
    range: str
    count: int = Field(ge=0)
    proportion: float = Field(ge=0, le=1)


class SentenceLengthMetrics(MetricReadiness):
    mean_words: float = Field(ge=0)
    median_words: float = Field(ge=0)
    p10_words: float = Field(ge=0, description="Nearest-rank 10th percentile.")
    p90_words: float = Field(ge=0, description="Nearest-rank 90th percentile.")
    distribution: list[DistributionBand]


class ParagraphLengthMetrics(MetricReadiness):
    mean_words: float = Field(ge=0)
    median_words: float = Field(ge=0)
    p90_words: float = Field(ge=0, description="Nearest-rank 90th percentile.")
    distribution: list[DistributionBand]


class VocabularyMetrics(MetricReadiness):
    unique_token_count: int = Field(ge=0, description="Case-folded unique tokens in one language.")
    type_token_ratio: float = Field(
        ge=0,
        le=1,
        description=(
            "Unique tokens divided by total tokens. This ratio generally falls as sample length "
            "increases and should not be compared across substantially different sample sizes."
        ),
    )
    by_language: list["LanguageVocabularyMetrics"] = Field(default_factory=list)


class LanguageVocabularyMetrics(MetricReadiness):
    language: str = Field(description="Primary language code; regional variants are grouped.")
    sample_refs: list[str]
    unique_token_count: int = Field(ge=0)
    type_token_ratio: float = Field(ge=0, le=1)


class WordLengthMetrics(MetricReadiness):
    unit: Literal["unicode_code_points"] = Field(
        default="unicode_code_points",
        description="Length counts Unicode code points, not grapheme clusters or visual glyphs.",
    )
    distribution: list[DistributionBand]
    by_language: list["LanguageWordLengthMetrics"] = Field(default_factory=list)


class LanguageWordLengthMetrics(MetricReadiness):
    language: str = Field(description="Primary language code; regional variants are grouped.")
    sample_refs: list[str]
    unit: Literal["unicode_code_points"] = "unicode_code_points"
    distribution: list[DistributionBand]


VocabularyMetrics.model_rebuild()
WordLengthMetrics.model_rebuild()


class FrequencyMetric(MetricReadiness):
    language_scope: Literal["English"] = Field(
        default="English",
        description=(
            "English-only lexicon. Samples must be explicitly labelled en, en-*, or English; "
            "unlabelled text is excluded and not auto-detected."
        ),
    )
    count: int = Field(ge=0)
    per_100_words: float = Field(ge=0)


class PronounMetrics(MetricReadiness):
    first_person: FrequencyMetric
    second_person: FrequencyMetric


class QuestionExclamationMetrics(MetricReadiness):
    question_sentence_count: int = Field(ge=0)
    question_sentences_per_100: float = Field(ge=0)
    exclamation_sentence_count: int = Field(ge=0)
    exclamation_sentences_per_100: float = Field(ge=0)


class PunctuationMeasurement(BaseModel):
    mark: str
    count: int = Field(ge=0)
    per_1000_words: float = Field(ge=0)
    sentence_ending_count: int = Field(ge=0)
    sentence_ending_share: float = Field(ge=0, le=1)


class PunctuationMetrics(MetricReadiness):
    sentence_ending_mark_count: int = Field(ge=0)
    marks: list[PunctuationMeasurement]


class ExpressionFrequency(BaseModel):
    expression: str
    count: int = Field(ge=0)
    per_1000_words: float = Field(ge=0)


class TransitionMetrics(MetricReadiness):
    language_scope: Literal["English"] = Field(
        default="English",
        description=(
            "Counts use a fixed English transition phrase list and explicitly English-labelled "
            "samples only."
        ),
    )
    expressions: list[ExpressionFrequency]


class RepeatedExpression(BaseModel):
    expression: str
    language: str | None = None
    occurrence_count: int = Field(ge=2)
    document_coverage: int = Field(ge=1)
    sample_refs: list[str]


class RepeatedExpressionMetrics(MetricReadiness):
    repeated_content_words: list[RepeatedExpression]
    repeated_phrases: list[RepeatedExpression]


class QuantitativeProfile(BaseModel):
    sentence_length: SentenceLengthMetrics
    paragraph_length: ParagraphLengthMetrics
    vocabulary: VocabularyMetrics
    word_length: WordLengthMetrics
    contractions: FrequencyMetric
    pronouns: PronounMetrics
    questions_and_exclamations: QuestionExclamationMetrics
    punctuation: PunctuationMetrics
    transitions: TransitionMetrics
    repeated_expressions: RepeatedExpressionMetrics


class EvidenceReference(BaseModel):
    sample_ref: str = Field(min_length=1)
    quote: str


class EvidenceValidation(BaseModel):
    valid: bool
    reason: Literal["unknown_sample_ref", "missing_quote", "quote_not_found"] | None = None


class QualitativeObservation(BaseModel):
    facet: QualitativeFacet
    observation: str
    confidence: Confidence
    uncertainty: str
    evidence: list[EvidenceReference] = Field(min_length=1)
    source: Literal["llm", "user"]


class ContextMeasurement(BaseModel):
    context: str
    value: float
    sample_refs: list[str]


class ContextVariationWarning(BaseModel):
    metric: Literal["mean_sentence_words", "mean_paragraph_words"]
    message: str
    measurements: list[ContextMeasurement]


class ContextComparison(BaseModel):
    metric: Literal["mean_sentence_words", "mean_paragraph_words"]
    status: Literal[
        "insufficient_coverage", "no_meaningful_variation", "meaningful_variation"
    ]
    reason: str
    measurements: list[ContextMeasurement]
    difference: float | None = None
    overall_mean: float | None = None
    minimum_samples_per_context: int
    minimum_observations_per_context: int
    absolute_difference_threshold: float
    relative_difference_threshold: float


class WritingProfile(BaseModel):
    schema_version: Literal["1"] = "1"
    readiness: Readiness
    readiness_reason: str | None = None
    coverage: ProfileCoverage
    quantitative: QuantitativeProfile
    qualitative_observations: list[QualitativeObservation]
    context_comparisons: list[ContextComparison]
    variation_warnings: list[ContextVariationWarning]
