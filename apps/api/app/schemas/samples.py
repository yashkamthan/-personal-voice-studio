"""Input and output schemas for writing-sample processing."""

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

MAX_SAMPLES_PER_BATCH = 10
MAX_PASTED_CHARACTERS = 100_000


class SampleInput(BaseModel):
    """A pasted or decoded text sample."""

    model_config = ConfigDict(str_strip_whitespace=False)

    text: str = Field(max_length=MAX_PASTED_CHARACTERS)
    source_name: str | None = None


class ProcessBatchRequest(BaseModel):
    """A batch of pasted writing samples."""

    samples: list[SampleInput] = Field(min_length=1, max_length=MAX_SAMPLES_PER_BATCH)


class ProcessingWarning(BaseModel):
    """A non-fatal processing or quality warning."""

    code: str
    message: str


class SampleStatistics(BaseModel):
    """Basic counts derived from processed text."""

    character_count: int = Field(
        description="Unicode code points in processed text, including whitespace."
    )
    word_count: int = Field(
        description="Unicode letter, mark, and number tokens; contractions stay together."
    )
    sentence_count: int = Field(
        description="Estimated sentence count from terminal punctuation heuristics."
    )
    paragraph_count: int = Field(description="Non-empty blocks separated by blank lines.")
    average_words_per_sentence: float = Field(
        description="Word count divided by sentence count, or zero."
    )
    average_characters_per_sentence: float = Field(
        description=(
            "Mean sentence length in code points, excluding surrounding whitespace, or zero."
        )
    )


class SampleQuality(BaseModel):
    """Simple sample quality flags; none of these flags reject a sample."""

    is_empty: bool
    is_very_short: bool
    is_duplicate: bool


class ProcessedSample(BaseModel):
    """One processed sample and its derived information."""

    _sentence_segments: list[str] = PrivateAttr(default_factory=list)

    source_name: str | None = None
    original_text: str
    processed_text: str
    paragraphs: list[str]
    statistics: SampleStatistics
    quality: SampleQuality
    warnings: list[ProcessingWarning]

    @property
    def normalized_text(self) -> str:
        """Canonical processed text, exposed internally without changing API output."""
        return self.processed_text

    @property
    def sentence_segments(self) -> list[str]:
        """M1's sentence segmentation, retained internally and omitted from API JSON."""
        return list(self._sentence_segments)


class ProcessBatchResponse(BaseModel):
    """Consistent response for pasted-text and file-upload routes."""

    samples: list[ProcessedSample]
