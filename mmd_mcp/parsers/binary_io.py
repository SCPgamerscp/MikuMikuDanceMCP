"""Little-endian binary cursor helpers shared by the VMD/PMX/PMM parsers."""

from __future__ import annotations

import struct
from typing import Sequence


class BinaryReader:
    """Sequential little-endian reader over an in-memory buffer."""

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    # ------------------------------------------------------------------ core
    def remaining(self) -> int:
        return len(self.data) - self.pos

    def eof(self) -> bool:
        return self.pos >= len(self.data)

    def seek(self, pos: int) -> None:
        self.pos = pos

    def skip(self, count: int) -> None:
        self._require(count)
        self.pos += count

    def _require(self, count: int) -> None:
        if self.pos + count > len(self.data):
            raise EOFError(
                f"Unexpected end of data: need {count} bytes at offset {self.pos}, "
                f"only {self.remaining()} available."
            )

    def read_bytes(self, count: int) -> bytes:
        self._require(count)
        chunk = self.data[self.pos : self.pos + count]
        self.pos += count
        return chunk

    def unpack(self, fmt: str):
        fmt = "<" + fmt.lstrip("<")
        size = struct.calcsize(fmt)
        self._require(size)
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    # --------------------------------------------------------------- scalars
    def read_u8(self) -> int:
        return self.unpack("B")[0]

    def read_i8(self) -> int:
        return self.unpack("b")[0]

    def read_u16(self) -> int:
        return self.unpack("H")[0]

    def read_i16(self) -> int:
        return self.unpack("h")[0]

    def read_u32(self) -> int:
        return self.unpack("I")[0]

    def read_i32(self) -> int:
        return self.unpack("i")[0]

    def read_f32(self) -> float:
        return self.unpack("f")[0]

    def read_vec(self, n: int) -> tuple[float, ...]:
        return self.unpack(f"{n}f")

    # ---------------------------------------------------------------- string
    def read_fixed_str(self, length: int, encoding: str = "shift_jis") -> str:
        raw = self.read_bytes(length)
        return decode_fixed(raw, encoding)

    def read_text(self, encoding: str) -> str:
        """PMX-style length-prefixed text."""
        length = self.read_i32()
        if length <= 0:
            return ""
        return self.read_bytes(length).decode(encoding, errors="replace")

    def read_index(self, size: int, signed: bool = True) -> int:
        """PMX variable-width index (1/2/4 bytes)."""
        if size == 1:
            return self.read_i8() if signed else self.read_u8()
        if size == 2:
            return self.read_i16() if signed else self.read_u16()
        if size == 4:
            return self.read_i32()
        raise ValueError(f"Invalid PMX index size: {size}")


class BinaryWriter:
    """Accumulating little-endian writer."""

    __slots__ = ("_chunks",)

    def __init__(self) -> None:
        self._chunks: list[bytes] = []

    def raw(self, data: bytes) -> "BinaryWriter":
        self._chunks.append(data)
        return self

    def pack(self, fmt: str, *values) -> "BinaryWriter":
        return self.raw(struct.pack("<" + fmt.lstrip("<"), *values))

    def u8(self, v: int) -> "BinaryWriter":
        return self.pack("B", int(v) & 0xFF)

    def u32(self, v: int) -> "BinaryWriter":
        return self.pack("I", int(v) & 0xFFFFFFFF)

    def i32(self, v: int) -> "BinaryWriter":
        return self.pack("i", int(v))

    def f32(self, v: float) -> "BinaryWriter":
        return self.pack("f", float(v))

    def vec(self, values: Sequence[float]) -> "BinaryWriter":
        return self.pack(f"{len(values)}f", *[float(v) for v in values])

    def fixed_str(self, text: str, length: int, encoding: str = "shift_jis") -> "BinaryWriter":
        return self.raw(encode_fixed(text, length, encoding))

    def getvalue(self) -> bytes:
        return b"".join(self._chunks)

    def __len__(self) -> int:  # pragma: no cover - convenience
        return sum(len(c) for c in self._chunks)


# ---------------------------------------------------------------------------
# Shift-JIS fixed-width helpers (MMD pads with 0x00, sometimes 0xFD garbage)
# ---------------------------------------------------------------------------

def decode_fixed(raw: bytes, encoding: str = "shift_jis") -> str:
    """Decode a NUL-padded fixed-length MMD string."""
    end = raw.find(b"\x00")
    if end >= 0:
        raw = raw[:end]
    try:
        return raw.decode(encoding, errors="replace").rstrip("\x00").strip()
    except LookupError:  # pragma: no cover - exotic environments
        return raw.decode("latin-1", errors="replace").strip()


def encode_fixed(text: str, length: int, encoding: str = "shift_jis") -> bytes:
    """Encode *text* into exactly *length* bytes, NUL padded and NUL terminated.

    Multi-byte safety: we never split a Shift-JIS character across the
    truncation boundary.
    """
    raw = (text or "").encode(encoding, errors="replace")
    if len(raw) >= length:
        raw = raw[: length - 1]
        # Trim back to a decodable boundary so we never emit half a mojibake char.
        while raw:
            try:
                raw.decode(encoding)
                break
            except UnicodeDecodeError:
                raw = raw[:-1]
    return raw + b"\x00" * (length - len(raw))
