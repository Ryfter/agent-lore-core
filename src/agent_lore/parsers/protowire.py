"""Just enough protobuf wire-format reading to pull fields out of messages we have no schema for."""
from __future__ import annotations


def varint(buf: bytes, index: int) -> tuple[int, int]:
    shift = result = 0
    while index < len(buf):
        byte = buf[index]
        index += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, index
        shift += 7
        if shift > 63:
            break
    raise ValueError("bad varint")


def fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    """(field, wire type, value) for each top-level field. Raises ValueError when `buf` isn't a message."""
    out: list[tuple[int, int, int | bytes]] = []
    index = 0
    while index < len(buf):
        key, index = varint(buf, index)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("field 0")
        if wire == 0:
            value, index = varint(buf, index)
        elif wire == 1:
            value, index = buf[index:index + 8], index + 8
        elif wire == 5:
            value, index = buf[index:index + 4], index + 4
        elif wire == 2:
            length, index = varint(buf, index)
            value = buf[index:index + length]
            if len(value) != length:
                raise ValueError("short field")
            index += length
        else:
            raise ValueError("bad wire type")
        if index > len(buf):
            raise ValueError("short field")
        out.append((number, wire, value))
    return out


def message(buf: object) -> list[tuple[int, int, int | bytes]]:
    """Like `fields`, but [] for anything that doesn't parse."""
    if not isinstance(buf, (bytes, bytearray)):
        return []
    try:
        return fields(bytes(buf))
    except ValueError:
        return []


def every(buf: object, *path: int) -> list[int | bytes]:
    """Every value at a field path, e.g. every(step, 20, 7) is each tool call of a planner step."""
    values: list[int | bytes] = [bytes(buf)] if isinstance(buf, (bytes, bytearray)) else []
    for depth, number in enumerate(path):
        found: list[int | bytes] = []
        for value in values:
            if not isinstance(value, bytes):
                continue
            found.extend(v for n, _, v in message(value) if n == number)
        values = found
    return values


def first(buf: object, *path: int) -> int | bytes | None:
    found = every(buf, *path)
    return found[0] if found else None


def text(buf: object, *path: int) -> str | None:
    value = first(buf, *path)
    if not isinstance(value, bytes):
        return None
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return None


def plain(value: bytes) -> str | None:
    """The text in a length-delimited field, or None when it is a nested message.

    Some messages decode as text (field 1's key is a newline, and a length of 10 is another), so anything that
    parses as a message counts as one. Real text almost never does: most letters are keys with invalid wire types.
    """
    try:
        decoded = value.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not all(c.isprintable() or c in "\n\r\t" for c in decoded):
        return None
    return None if message(value) else decoded


def strings(buf: object, depth: int = 0) -> list[str]:
    """Every text leaf in a message, depth first; a field that isn't text is opened as a message."""
    out: list[str] = []
    for _, wire, value in message(buf):
        if wire != 2 or not isinstance(value, bytes) or not value:
            continue
        decoded = plain(value)
        if decoded is not None:
            out.append(decoded)
        elif depth < 16:
            out.extend(strings(value, depth + 1))
    return out
