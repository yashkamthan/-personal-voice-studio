"""Unicode-aware sample statistics."""

from app.schemas.samples import SampleStatistics
from app.services.sample_processing.segmenter import split_paragraph_sentences
from app.services.sample_processing.tokenization import iter_words


def count_words(text: str) -> int:
    """Count Unicode letter, mark, and number runs, keeping contractions together."""
    return sum(1 for _ in iter_words(text))


def calculate_statistics(
    text: str,
    paragraphs: list[str],
    sentences: list[str] | None = None,
) -> SampleStatistics:
    """Calculate counts and averages using the documented project definitions."""
    if sentences is None:
        sentences = split_paragraph_sentences(paragraphs)
    sentence_count = len(sentences)
    word_count = count_words(text)
    average_words = word_count / sentence_count if sentence_count else 0.0
    average_characters = (
        sum(len(sentence.strip()) for sentence in sentences) / sentence_count
        if sentence_count
        else 0.0
    )

    return SampleStatistics(
        character_count=len(text),
        word_count=word_count,
        sentence_count=sentence_count,
        paragraph_count=len(paragraphs),
        average_words_per_sentence=average_words,
        average_characters_per_sentence=average_characters,
    )
