"""The frames the engine and the speech program exchange over stdin and stdout.

A frame is a 12-byte head (magic, header length, body length, big-endian), a JSON header and a binary body (audio).
Both sides refuse anything else at once: a stray line printed by a library must not be read as an answer.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

HEAD = struct.Struct(">4sII")
MAGIC = b"SPK1"
MAX_HEADER = 1 << 20
MAX_BODY = 64 << 20  # an audio file may be 50 MB (sentient.voice.audio.MAX_AUDIO_BYTES)


class ProtocolError(RuntimeError):
    """The other side sent something that is not a frame."""


def encode(header: dict[str, Any], body: bytes = b"") -> bytes:
    raw = json.dumps(header, ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_HEADER or len(body) > MAX_BODY:
        raise ProtocolError("the message is too large")
    return HEAD.pack(MAGIC, len(raw), len(body)) + raw + body


def write_frame(stream: BinaryIO, header: dict[str, Any], body: bytes = b"") -> None:
    stream.write(encode(header, body))
    stream.flush()


def _read_exactly(stream: BinaryIO, size: int) -> bytes:
    parts: list[bytes] = []
    left = size
    while left:
        part = stream.read(left)
        if not part:
            raise ProtocolError("the stream ended in the middle of a message")
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def read_frame(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """The next frame, or None when the other side closed the stream between two frames."""
    first = stream.read(1)
    if not first:
        return None
    magic, header_size, body_size = HEAD.unpack(first + _read_exactly(stream, HEAD.size - 1))
    if magic != MAGIC or header_size > MAX_HEADER or body_size > MAX_BODY:
        raise ProtocolError("not a speech message")
    try:
        header = json.loads(_read_exactly(stream, header_size))
    except ValueError as exc:
        raise ProtocolError("the message header is not JSON") from exc
    if not isinstance(header, dict):
        raise ProtocolError("the message header is not an object")
    return header, _read_exactly(stream, body_size)
