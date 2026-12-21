"""Shared Unicode-aware word tokenization for sample processing."""

import unicodedata
from collections.abc import Iterator


def iter_words(text: str) -> Iterator[str]:
    """Yield letter/mark/number runs, keeping internal apostrophes in a token.

    Unicode combining marks remain attached to the surrounding token. A leading
    combining mark does not start a word, matching M1's existing count behavior.
    """
    token_start: int | None = None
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
                token_start = index
            in_word = True
            previous_was_word = True
        elif is_internal_apostrophe:
            previous_was_word = False
        else:
            if token_start is not None:
                yield text[token_start:index]
            token_start = None
            in_word = False
            previous_was_word = False

    if token_start is not None:
        yield text[token_start:]
