"""M2 orchestration over M1 sample processing and deterministic measurements."""

from app.schemas.profiles import (
    ContextVariationWarning,
    CoverageWarning,
    ProfileCoverage,
    ProfileExtractionRequest,
    ProfileSampleRecord,
    QualitativeSampleInput,
    SampleCoverage,
    WritingProfile,
)
from app.schemas.samples import SampleInput
from app.services.profile_extraction.deterministic import extract_quantitative_profile
from app.services.profile_extraction.qualitative import DisabledQualitativeExtractor
from app.services.profile_extraction.readiness import decide_readiness
from app.services.sample_processing.processor import process_samples


def extract_writing_profile(request: ProfileExtractionRequest) -> WritingProfile:
    """Process a request with M1, then aggregate non-empty unique samples."""
    profile, _records = extract_writing_profile_with_samples(request)
    return profile


def extract_writing_profile_with_samples(
    request: ProfileExtractionRequest,
) -> tuple[WritingProfile, list[ProfileSampleRecord]]:
    """Return the M2 profile and its already processed included samples for M3."""
    sample_refs = [
        sample.sample_ref or f"sample-{index}"
        for index, sample in enumerate(request.samples, start=1)
    ]
    processed_samples = process_samples(
        [
            SampleInput(text=sample.text, source_name=sample.source_name)
            for sample in request.samples
        ]
    )

    records: list[ProfileSampleRecord] = []
    coverage_samples: list[SampleCoverage] = []
    coverage_warnings: list[CoverageWarning] = []
    for profile_input, processed, sample_ref in zip(
        request.samples, processed_samples, sample_refs, strict=True
    ):
        exclusion_reason = None
        if processed.quality.is_empty:
            exclusion_reason = "empty"
        elif processed.quality.is_duplicate:
            exclusion_reason = "duplicate"
        included = exclusion_reason is None
        record = ProfileSampleRecord(
            sample_ref=sample_ref,
            context=profile_input.context,
            language=profile_input.language,
            sample=processed,
        )
        if included:
            records.append(record)

        coverage_samples.append(
            SampleCoverage(
                sample_ref=sample_ref,
                source_name=processed.source_name,
                context=profile_input.context,
                language=profile_input.language,
                included_in_aggregation=included,
                exclusion_reason=exclusion_reason,
                word_count=processed.statistics.word_count,
                is_very_short=processed.quality.is_very_short,
            )
        )
        for warning in processed.warnings:
            coverage_warnings.append(
                CoverageWarning(
                    code=warning.code,
                    message=warning.message,
                    sample_refs=[sample_ref],
                )
            )

    quantitative, comparisons = extract_quantitative_profile(records)
    unlabelled_refs = [
        sample.sample_ref
        for sample in coverage_samples
        if not sample.language or not sample.language.strip()
    ]
    coverage = ProfileCoverage(
        samples_received=len(request.samples),
        samples_analyzed=len(records),
        samples_excluded=len(request.samples) - len(records),
        total_word_count=sum(record.sample.statistics.word_count for record in records),
        contexts=list(
            dict.fromkeys(sample.context for sample in request.samples if sample.context)
        ),
        languages=list(
            dict.fromkeys(sample.language for sample in request.samples if sample.language)
        ),
        unlabelled_language_sample_count=len(unlabelled_refs),
        unlabelled_language_sample_refs=unlabelled_refs,
        samples=coverage_samples,
        warnings=coverage_warnings,
    )
    qualitative_inputs = [
        QualitativeSampleInput(
            sample_ref=record.sample_ref,
            normalized_text=record.sample.normalized_text,
            context=record.context,
            language=record.language,
        )
        for record in records
    ]
    qualitative = DisabledQualitativeExtractor().extract(qualitative_inputs)
    duplicate_refs = [
        item.sample_ref for item in coverage_samples if item.exclusion_reason == "duplicate"
    ]
    readiness_decision = decide_readiness(len(records), len(records))
    readiness = readiness_decision.readiness
    readiness_reason = readiness_decision.reason
    if len(records) == 1 and duplicate_refs:
        readiness = "insufficient"
        readiness_reason = (
            "Duplicate inputs leave one distinct sample; copies add no independent support. "
            "Measurements from the retained sample remain provisional."
        )
    variations = [
        # Keep the legacy warning projection, only for comparisons meeting heuristics.
        ContextVariationWarning(
            metric=comparison.metric,
            message=comparison.reason,
            measurements=comparison.measurements,
        )
        for comparison in comparisons
        if comparison.status == "meaningful_variation"
    ]

    profile = WritingProfile(
        readiness=readiness,
        readiness_reason=readiness_reason,
        coverage=coverage,
        quantitative=quantitative,
        qualitative_observations=qualitative,
        context_comparisons=comparisons,
        variation_warnings=variations,
    )
    return profile, records
