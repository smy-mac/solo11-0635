"""Multi-window sparse export for TXS1 v1.

Given a stable, seekable ordinary TXS1 file and 1..4096 half-open integer
windows ``[low, high)`` in the archive's own timestamp units, export the raw
16-byte records whose timestamps fall in any window.

The read pattern is deliberately sparse:

* the magic, fixed tail and the whole directory are always read and checked;
* every declared block header (7 bytes) is checked against the directory;
* a block is read in full (header, payload and CRC) only when its directory
  declared inclusive ``[first, last]`` time span intersects a non-empty
  window, and the recovered first/last timestamps must match the directory;
* payloads and CRCs of all other blocks are never read.

Records are emitted in source order and each record is emitted at most once,
even when windows overlap, repeat or touch.
"""
import os

from . import (
    BLOCK,
    ENTRY,
    HEADER,
    MAGIC,
    MAX_BITS,
    MAX_BLOCKS,
    MAX_FILE,
    MAX_RAW,
    MAX_RECORDS,
    MAX_TIME,
    RECORD,
    TAIL,
    U32,
    FormatError,
    check_crc,
    check_tail,
    decode_block,
    difference,
    read_at,
    require,
    block_header,
)

WINDOW_LIMIT = 4096
#: Alternative subcommand names accepted by the CLI (same production entry).
WINDOW_ALIASES = ('window', 'ranges', 'extract')
#: Lower endpoints must stay inside signed 64-bit range.
LOW_MIN = -(1 << 63)
LOW_MAX = (1 << 63) - 1
#: Upper endpoints may additionally be 2**63 so the largest i64 timestamp
#: (2**63 - 1) is selectable through a half-open window.
HIGH_LIMIT = 1 << 63


def parse_endpoint(text):
    """Parse a strict decimal endpoint: optional ``+``/``-`` and ASCII digits."""
    if not isinstance(text, str):
        raise FormatError('window_endpoint', 0)
    digits = text
    negative = False
    if digits[:1] in ('-', '+'):
        negative = digits[0] == '-'
        digits = digits[1:]
    if not digits or any(ch < '0' or ch > '9' for ch in digits):
        raise FormatError('window_endpoint', 0)
    value = int(digits)
    return -value if negative else value


def validate_windows(windows):
    """Validate and normalize an iterable of ``(low, high)`` integer pairs."""
    try:
        windows = list(windows)
    except TypeError as error:
        raise FormatError('window_count', 0) from error
    require(1 <= len(windows) <= WINDOW_LIMIT, 'window_count', 0)
    normalized = []
    for pair in windows:
        require(isinstance(pair, (list, tuple)) and len(pair) == 2,
                'window_endpoint', 0)
        low, high = pair
        require(isinstance(low, int) and not isinstance(low, bool)
                and isinstance(high, int) and not isinstance(high, bool),
                'window_endpoint', 0)
        require(LOW_MIN <= low <= LOW_MAX, 'window_endpoint', 0)
        require(LOW_MIN <= high <= HIGH_LIMIT, 'window_endpoint', 0)
        # Equal endpoints are legal and denote an empty window.
        require(low <= high, 'window_reversed', 0)
        normalized.append((low, high))
    return tuple(normalized)


def windows_from_options(window_options):
    """Build validated windows from argparse ``--window LOW HIGH`` groups."""
    pairs = []
    for option in window_options or ():
        require(isinstance(option, (list, tuple)) and len(option) == 2,
                'window_endpoint', 0)
        pairs.append((parse_endpoint(option[0]), parse_endpoint(option[1])))
    return validate_windows(pairs)


def window_intersects_span(first, last, windows):
    """Whether the inclusive declared block span ``[first, last]`` meets any
    non-empty half-open window ``[low, high)`` (integer timestamps)."""
    for low, high in windows:
        if low >= high:
            # Equal endpoints are empty windows and never intersect.
            continue
        if last >= low and first < high:
            return True
    return False


def _emit(receiver, data, offset):
    try:
        receiver(data)
    except FormatError:
        raise
    except Exception as error:
        raise FormatError('receiver', offset) from error


def export_windows(source, windows, receiver):
    """Validate the container structure and export matching raw records.

    ``source`` is a seekable binary file object (the CLI opens the TXS1 file
    unbuffered through the production entry).  ``windows`` is an iterable of
    integer ``(low, high)`` pairs; they are validated here as well.
    ``receiver`` receives each non-empty batch of contiguous 16-byte records.

    Returns the number of published records.  Structural problems raise
    :class:`FormatError` with a category and a zero-based source offset.
    """
    windows = validate_windows(windows)
    require(callable(receiver), 'receiver', 0)

    size = source.seek(0, os.SEEK_END)
    require(isinstance(size, int) and size <= MAX_FILE, 'input_limit', MAX_FILE)
    require(size >= 4 + 9 + TAIL.size + 4, 'truncated', size)

    magic = read_at(source, 0, 4)
    for index, (actual, expected) in enumerate(zip(magic, MAGIC)):
        require(actual == expected, 'magic', index)

    tail_offset = size - TAIL.size - 4
    trailer = read_at(source, tail_offset, TAIL.size + 4)
    check_tail(trailer, tail_offset)
    _tag, directory_offset, directory_length, total_records = TAIL.unpack_from(trailer)
    require(4 <= directory_offset <= tail_offset - 9,
            'tail_directory', tail_offset + 1)
    require(9 <= directory_length <= 9 + MAX_BLOCKS * ENTRY.size
            and directory_offset + directory_length == tail_offset,
            'tail_directory', tail_offset + 9)
    require(total_records <= MAX_RECORDS
            and total_records * RECORD.size <= MAX_RAW,
            'output_limit', tail_offset + 13)

    directory = read_at(source, directory_offset, directory_length)
    require(directory[0:1] == b'D', 'directory_tag', directory_offset)
    block_count = U32.unpack_from(directory, 1)[0]
    require(block_count <= MAX_BLOCKS, 'directory_limit', directory_offset + 1)
    require(directory_length == 9 + block_count * ENTRY.size,
            'directory_count', directory_offset + 1)
    check_crc(directory, directory_offset)

    # Parse the directory chain and validate every entry together with the
    # corresponding actual block header.  Involved blocks are fully validated
    # and filtered in the same ordered pass; non-involved blocks contribute
    # only their 7-byte header.  Entries are bounded by MAX_BLOCKS.
    published = 0
    expected_offset = 4
    previous_last = None
    declared_records = 0
    for index in range(block_count):
        pos = 5 + index * ENTRY.size
        offset, length, samples, first, last = ENTRY.unpack_from(directory, pos)
        require(offset == expected_offset,
                'directory_entry', directory_offset + pos)
        require(HEADER.size + 20 <= length
                <= HEADER.size + (MAX_BITS + 7) // 8 + 4
                and offset + length <= directory_offset,
                'directory_entry', directory_offset + pos + 8)
        require(1 <= samples <= BLOCK
                and (index == block_count - 1 or samples == BLOCK),
                'directory_entry', directory_offset + pos + 12)
        require(samples - 1 <= last - first <= (samples - 1) * MAX_TIME,
                'directory_entry', directory_offset + pos + 22)
        if previous_last is not None:
            difference(first, previous_last, directory_offset + pos + 14)
        declared_records += samples
        previous_last = last
        expected_offset = offset + length

        if not window_intersects_span(first, last, windows):
            # Local header convention check only; payload and CRC stay unread.
            header = read_at(source, offset, HEADER.size)
            actual_count, _bits, segment_length = block_header(header, offset)
            require(segment_length == length,
                    'directory_entry', directory_offset + pos + 8)
            require(actual_count == samples,
                    'directory_entry', directory_offset + pos + 12)
            continue

        # The block is involved: full local validation (header, CRC, bit
        # stream, exact depletion) plus directory first/last agreement.
        block = read_at(source, offset, length)
        actual_count, _bits, segment_length = block_header(block, offset)
        require(segment_length == length,
                'directory_entry', directory_offset + pos + 8)
        require(actual_count == samples,
                'directory_entry', directory_offset + pos + 12)
        raw, recovered_first, recovered_last = decode_block(block, offset)
        require(first == recovered_first,
                'directory_entry', directory_offset + pos + 14)
        require(last == recovered_last,
                'directory_entry', directory_offset + pos + 22)

        hits = bytearray()
        for record_pos in range(0, len(raw), RECORD.size):
            timestamp = RECORD.unpack_from(raw, record_pos)[0]
            if any(low <= timestamp < high for low, high in windows):
                hits.extend(raw[record_pos:record_pos + RECORD.size])
        if hits:
            _emit(receiver, bytes(hits), offset)
            published += len(hits) // RECORD.size

    require(expected_offset == directory_offset,
            'directory_coverage', directory_offset)
    require(declared_records == total_records,
            'tail_count', tail_offset + 13)
    return published


# Descriptive alias for programmatic callers.
read_windows = export_windows
extract_windows = export_windows
