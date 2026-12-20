"""Text extraction and decoding for supported sample inputs."""

MAX_FILE_BYTES = 1024 * 1024


def decode_text_file(content: bytes) -> str:
    """Decode UTF-8 text, consuming an optional UTF-8 byte-order mark."""
    return content.decode("utf-8-sig", errors="strict")
