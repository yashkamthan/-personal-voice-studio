"""Paragraph and heuristic sentence segmentation."""

import re
from collections.abc import Sequence

_PARAGRAPH_SEPARATOR = re.compile(r"\n(?:[ \t]*\n)+")
_ABBREVIATION_SUFFIX = re.compile(r"(?<![a-z])([a-z]+(?:\.[a-z]+)*)\.$")
_ABBREVIATIONS = {
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "jr.",
    "etc.",
    "vs.",
    "e.g.",
    "i.e.",
    "u.s.",
}
_ABBREVIATION_PREFIXES = {
    abbreviation[:index]
    for abbreviation in _ABBREVIATIONS
    for index, character in enumerate(abbreviation, start=1)
    if character == "."
}
_CLOSING_PUNCTUATION = set('"\'”’»)]}')


def split_paragraphs(text: str) -> list[str]:
    """Split non-empty paragraphs while retaining single line breaks inside them."""
    return [part.strip() for part in _PARAGRAPH_SEPARATOR.split(text) if part.strip()]


def split_paragraph_sentences(paragraphs: Sequence[str]) -> list[str]:
    """Segment already-extracted paragraphs into M1 sentence units once."""
    return [sentence for paragraph in paragraphs for sentence in split_sentences(paragraph)]


def _is_decimal_point(text: str, index: int) -> bool:
    return (
        index > 0
        and index + 1 < len(text)
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _is_abbreviation_period(text: str, index: int) -> bool:
    prefix = text[: index + 1].lower()
    match = _ABBREVIATION_SUFFIX.search(prefix)
    if match is None:
        return False
    token = f"{match.group(1)}."
    return token in _ABBREVIATIONS or token in _ABBREVIATION_PREFIXES


def split_sentences(text: str) -> list[str]:
    """Split at common terminal punctuation; sentence boundaries are estimates.

    The heuristic handles common abbreviations, decimal points, punctuation runs,
    and Hindi danda. It cannot resolve every abbreviation or language convention.
    """
    sentences: list[str] = []
    start = 0
    index = 0
    terminal_marks = ".?!।॥"

    while index < len(text):
        mark = text[index]
        if mark not in terminal_marks:
            index += 1
            continue
        if mark == "." and (_is_decimal_point(text, index) or _is_abbreviation_period(text, index)):
            index += 1
            continue

        end = index + 1
        while end < len(text) and text[end] in terminal_marks:
            end += 1
        while end < len(text) and text[end] in _CLOSING_PUNCTUATION:
            end += 1
        sentence = text[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = end
        index = end

    trailing = text[start:].strip()
    if trailing:
        sentences.append(trailing)
    return sentences
