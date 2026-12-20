"""Conservative Unicode and whitespace normalization."""

import re
import unicodedata

_HORIZONTAL_WHITESPACE = re.compile(r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")


def normalize_text(text: str) -> tuple[str, bool]:
    """Return NFC text with normalized line endings and horizontal whitespace."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [
        _HORIZONTAL_WHITESPACE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    processed = "\n".join(lines)
    return processed, processed != text
