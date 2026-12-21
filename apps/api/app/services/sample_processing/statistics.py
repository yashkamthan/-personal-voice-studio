"""Unicode-aware sample statistics."""

import unicodedata

from app.schemas.samples import SampleStatistics
from app.services.sample_processing.segmenter import split_sentences


def count_words(text: str) -> int:
    """Count Unicode letter, mark, and number runs, keeping contractions together."""
    count = 0
    in_word = False
    previous_was_word = False
    characters = list(text)

    for index, character in enumerate(characters):
        category = unicodedata.category(character)
        is_letter_mark_or_number = category[0] in {"L", "M", "N"}
        is_internal_apostrophe = (
            character in {"'", "’"}
            and previous_was_word
            and index + 1 < len(characters)
            and unicodedata.category(characters[index + 1])[0] in {"L", "N"}
        )
        if is_letter_mark_or_number:
            if not in_word and category[0] != "M":
                count += 1
            in_word = True
            previous_was_word = True
        elif is_internal_apostrophe:
            previous_was_word = False
        else:
            in_word = False
            previous_was_word = False
    return count


def calculate_statistics(text: str, paragraphs: list[str]) -> SampleStatistics:
    """Calculate counts and averages using the documented project definitions."""
    sentences = [sentence for paragraph in paragraphs for sentence in split_sentences(paragraph)]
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
