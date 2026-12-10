"""Explicit TXS1 recovery.

The recovery operation first establishes a trustworthy v1 container basis
(magic, tail and directory with continuous, non-overlapping block ranges that
exactly cover the data area and consistent counts/time ranges/budgets).  Only
then does it salvage blocks: a directory range yields a recoverable block only
when its header, payload CRC, complete v1 bitstream, decoded record count and
first/last times all check out.  Every maximal run of good blocks is republished
as an independent standard TXS1 fragment (the verified block segments are copied
verbatim and given a fresh directory and tail), and a machine-readable manifest
records fragment source record ranges and one gap per failed block.

The implementation is streaming and bounded: only the directory entries, the
directory segment itself (at most 122889 bytes), one block segment (at most a few
KiB) and one block's raw records (at most 4096 bytes) are resident.  The whole
source and the whole decoded record stream are never held.
"""
import hashlib
import json
import os
import stat
import zlib
from collections import namedtuple

from . import (BLOCK, CHUNK, ENTRY, HEADER, MAGIC, MAX_BLOCKS, MAX_FILE,
               MAX_RAW, MAX_RECORDS, MAX_TIME, RECORD, TAIL, U32, FormatError,
               Decoder, block_header, check_crc, check_tail, decode_block,
               read_at, require, seal, stream)

PACKAGE_FORMAT = 'txs1-recovery-package'
MANIFEST_NAME = 'manifest.json'
FRAGMENTS_DIR = 'fragments'
MANIFEST_VERSION = 1

# Directory entry fields: <QIHqq> -> offsets inside the 30-byte entry.
F_OFFSET, F_LENGTH, F_SAMPLES, F_FIRST, F_LAST = 0, 8, 12, 14, 22

DirEntry = namedtuple('DirEntry',
                      'offset length samples first last pos record_start record_end index')


class Basis:
    """Validated container basis and the parsed directory entries."""

    __slots__ = ('size', 'tail_offset', 'tail_start', 'directory_offset',
                 'directory_length', 'total', 'entries')

    def __init__(self, size, tail_offset, tail_start, directory_offset,
                 directory_length, total, entries):
        self.size = size
        self.tail_offset = tail_offset
        self.tail_start = tail_start
        self.directory_offset = directory_offset
        self.directory_length = directory_length
        self.total = total
        self.entries = entries


def write_all(file, data):
    remaining = memoryview(data)
    while remaining:
        count = file.write(remaining)
        if not count or count < 0 or count > len(remaining):
            raise OSError('invalid write count')
        remaining = remaining[count:]


def block_length_bounds(samples):
    """Return (minimum sealed segment bytes, maximum sealed segment bytes)."""
    require(1 <= samples <= BLOCK, 'block_count', 0)
    if samples == 1:
        bits = 128
        length = HEADER.size + (bits + 7) // 8 + 4
        return length, length
    minimum_bits = 192 + 2 * (samples - 2)
    maximum_bits = 128 + (samples - 1) * 145
    minimum = HEADER.size + (minimum_bits + 7) // 8 + 4
    maximum = HEADER.size + (maximum_bits + 7) // 8 + 4
    return minimum, maximum


def _read_tail_at(source, tail_offset, size):
    """Read and fully check the fixed tail at an absolute offset.

    Returns ``(directory_start, directory_length, total)`` or raises the
    diagnostic FormatError for a malformed tail.
    """
    trailer = bytes(read_at(source, tail_offset, TAIL.size + 4))
    check_tail(trailer, tail_offset)
    _, directory_start, directory_length, total = TAIL.unpack_from(trailer)
    require(4 <= directory_start <= tail_offset - 9,
            'tail_directory', tail_offset + 1)
    require(9 <= directory_length <= 9 + MAX_BLOCKS * ENTRY.size
            and directory_start + directory_length == tail_offset,
            'tail_directory', tail_offset + 9)
    require(total <= MAX_RECORDS and total * RECORD.size <= MAX_RAW,
            'output_limit', tail_offset + 13)
    return directory_start, directory_length, total


def _tail_candidate_valid(trailer, tail_offset):
    """Cheap shape + CRC + cross-field check used while scanning for a tail."""
    if trailer[0:1] != b'E':
        return None
    try:
        require(zlib.crc32(trailer[:-4]) == U32.unpack(trailer[-4:])[0],
                'crc', tail_offset + TAIL.size - 4)
        _, directory_start, directory_length, total = TAIL.unpack_from(trailer)
        require(4 <= directory_start <= tail_offset - 9, 'tail_directory',
                tail_offset + 1)
        require(9 <= directory_length <= 9 + MAX_BLOCKS * ENTRY.size
                and directory_start + directory_length == tail_offset,
                'tail_directory', tail_offset + 9)
        require(total <= MAX_RECORDS and total * RECORD.size <= MAX_RAW,
                'output_limit', tail_offset + 13)
    except FormatError:
        return None
    return directory_start, directory_length, total


def _scan_tail_candidates(source, size):
    """Yield structurally valid tail candidates in ascending offset order.

    Reads sequentially in <=64 KiB requests with a 24-byte carry so every
    25-byte tail window is considered; only shape-plausible windows pay for a
    CRC.  The source is never held whole.
    """
    window = TAIL.size + 4
    carry = b''
    absolute = 0
    source.seek(0)
    while absolute < size:
        chunk = source.read(CHUNK)
        if not chunk:
            break
        data = carry + bytes(chunk)
        base = absolute - len(carry)
        last_start = len(data) - window
        for index in range(max(0, last_start + 1)):
            if data[index:index + 1] != b'E':
                continue
            tail_offset = base + index
            candidate = _tail_candidate_valid(data[index:index + window], tail_offset)
            if candidate is not None:
                yield tail_offset, candidate
        carry = data[-(window - 1):] if len(data) >= window - 1 else data
        absolute += len(chunk)


def _locate_tail(source, size):
    """Find the v1 tail and detect bytes appended after it.

    The canonical tail sits at EOF for a conforming file.  If that window is
    not a valid tail, scan for the real tail (this is the path that distinguishes
    ``trailing_bytes`` from a corrupted tail); the original EOF diagnostic is
    re-raised when no alternative tail provides a basis.

    Returns ``(tail_offset, directory_start, directory_length, total,
    trailing_offset)`` where ``trailing_offset`` is the first byte after the
    tail or ``None``.
    """
    canonical_offset = size - TAIL.size - 4
    try:
        fields = _read_tail_at(source, canonical_offset, size)
    except FormatError as canonical_error:
        candidates = list(_scan_tail_candidates(source, size))
        for tail_offset, fields in reversed(candidates):
            trailing_offset = tail_offset + TAIL.size + 4
            if trailing_offset > size:
                continue
            # Defer the trailing-bytes decision until the directory basis has
            # been validated by the caller; report the located tail.
            return tail_offset, *fields, (trailing_offset if trailing_offset < size else None)
        raise canonical_error
    return canonical_offset, *fields, None


def read_basis(source):
    """Validate magic/tail/directory and the global coverage contract.

    Every failure here means the directory/tail cannot provide a recovery
    basis: the whole recovery must abort with a category and a source-relative
    byte offset.  Per-block damage is intentionally NOT judged here.
    """
    size = source.seek(0, os.SEEK_END)
    require(isinstance(size, int) and size >= 0, 'read', 0)
    require(size <= MAX_FILE, 'input_limit', MAX_FILE)
    # Smallest legal container is an empty stream: magic(4) + directory(9)
    # + sealed tail (TAIL.size + 4 == 25) = 38 bytes.
    minimum_size = len(MAGIC) + 9 + TAIL.size + 4
    require(size >= minimum_size, 'truncated', size)

    # Magic first, matching the read-order diagnostics of the streaming decoder.
    magic = bytes(read_at(source, 0, len(MAGIC)))
    for index, (actual, expected) in enumerate(zip(magic, MAGIC)):
        require(actual == expected, 'magic', index)

    (tail_offset, tail_start, directory_length, total,
     trailing_offset) = _locate_tail(source, size)

    directory_offset = tail_start
    directory = bytes(read_at(source, directory_offset, directory_length))
    require(directory[0:1] == b'D', 'directory_tag', directory_offset)
    count = U32.unpack_from(directory, 1)[0]
    require(count <= MAX_BLOCKS, 'directory_limit', directory_offset + 1)
    require(directory_length == 9 + count * ENTRY.size,
            'directory_count', directory_offset + 1)
    check_crc(directory, directory_offset)

    entries = []
    expected_offset = len(MAGIC)
    record_cursor = 0
    previous_last = None
    for index in range(count):
        pos = 5 + index * ENTRY.size
        offset, length, samples, first, last = ENTRY.unpack_from(directory, pos)
        absolute = directory_offset + pos
        require(offset == expected_offset, 'directory_entry', absolute + F_OFFSET)
        minimum_length, maximum_length = block_length_bounds(samples)
        require(minimum_length <= length <= maximum_length,
                'directory_entry', absolute + F_LENGTH)
        require(1 <= samples <= BLOCK
                and (index == count - 1 or samples == BLOCK),
                'directory_entry', absolute + F_SAMPLES)
        require(samples - 1 <= last - first <= (samples - 1) * MAX_TIME,
                'directory_entry', absolute + F_LAST)
        if previous_last is not None:
            delta = first - previous_last
            require(1 <= delta <= MAX_TIME,
                    'time_difference', absolute + F_FIRST)
        record_start = record_cursor
        record_end = record_cursor + samples
        entries.append(DirEntry(offset, length, samples, first, last,
                                pos, record_start, record_end, index))
        record_cursor = record_end
        previous_last = last
        expected_offset = offset + length

    require(expected_offset == directory_offset, 'directory_coverage', directory_offset)
    require(record_cursor == total, 'tail_count', tail_offset + 13)
    if trailing_offset is not None:
        # A complete, internally consistent v1 basis exists, but bytes follow
        # the tail CRC: the container no longer conforms to v1.
        raise FormatError('trailing_bytes', trailing_offset)
    return Basis(size, tail_offset, tail_start, directory_offset,
                 directory_length, total, entries)


def _hash_source(source):
    digest = hashlib.sha256()
    source.seek(0)
    while True:
        chunk = source.read(CHUNK)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


class _FragmentRun:
    """A maximal consecutive run of verified blocks being written as one TXS1."""

    def __init__(self, staging_dir, sequence, first_entry):
        self.sequence = sequence
        self.path = os.path.join(staging_dir, FRAGMENTS_DIR,
                                 f'fragment-{sequence:03d}.txs1')
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600)
        self.file = os.fdopen(fd, 'wb', buffering=0)
        write_all(self.file, MAGIC)
        self.written = len(MAGIC)
        self.entries = []
        self.record_digest = hashlib.sha256()
        self.records = 0
        self.block_count = 0
        self.first_block = first_entry.index
        self.last_block = first_entry.index + 1
        self.record_start = first_entry.record_start
        self.record_end = first_entry.record_end
        self.first_time = first_entry.first
        self.last_time = first_entry.last

    def add(self, entry, segment, raw):
        new_offset = self.written
        write_all(self.file, segment)
        self.written += len(segment)
        self.entries.append((new_offset, entry.length, entry.samples,
                            entry.first, entry.last))
        self.record_digest.update(raw)
        self.records += entry.samples
        self.block_count += 1
        self.last_block = entry.index + 1
        self.record_end = entry.record_end
        self.last_time = entry.last

    def finalize(self):
        directory_body = b'D' + U32.pack(len(self.entries)) + b''.join(
            ENTRY.pack(*entry) for entry in self.entries)
        directory = seal(directory_body)
        directory_start = self.written
        write_all(self.file, directory)
        tail = seal(TAIL.pack(b'E', directory_start, len(directory), self.records))
        write_all(self.file, tail)
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()

        # Read the published fragment back through the formal strict decoder
        # and prove its decoded bytes are exactly the verified block records.
        actual = hashlib.sha256()
        actual_size = 0

        def receive(data):
            nonlocal actual_size
            actual.update(data)
            actual_size += len(data)

        with open(self.path, 'rb', buffering=0) as fragment:
            decoded = stream(fragment, Decoder(receive))
        require(decoded == self.records, 'readback', 0)
        require(actual_size == self.records * RECORD.size, 'readback', 0)
        require(actual.digest() == self.record_digest.digest(), 'readback', 0)

        stat = os.stat(self.path)
        return {
            'index': self.sequence,
            'path': f'{FRAGMENTS_DIR}/{os.path.basename(self.path)}',
            'source_block_range': [self.first_block, self.last_block],
            'source_record_range': [self.record_start, self.record_end],
            'block_count': self.block_count,
            'record_count': self.records,
            'first_time': self.first_time,
            'last_time': self.last_time,
            'bytes': stat.st_size,
            'sha256': _sha256_file(self.path),
        }


def _sha256_file(path):
    """Chunked SHA-256 of a file (bounded buffer)."""
    digest = hashlib.sha256()
    with open(path, 'rb', buffering=0) as file:
        while True:
            chunk = file.read(CHUNK)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _gap_for(entry, error):
    return {
        'block': entry.index,
        'source_block_range': [entry.index, entry.index + 1],
        'source_record_range': [entry.record_start, entry.record_end],
        'record_count': entry.samples,
        'category': error.category,
        'offset': error.offset,
    }


def build_recovery_package(source, staging_dir, source_label=''):
    """Run the recovery over an open stable source and populate staging_dir.

    The staging directory must already exist; ``fragments/`` and
    ``manifest.json`` are created inside it.  Returns the manifest dict.
    On any unexpected failure the caller owns staging cleanup; a per-block
    FormatError never aborts the run and becomes a gap.
    """
    basis = read_basis(source)
    fragments_dir = os.path.join(staging_dir, FRAGMENTS_DIR)
    os.makedirs(fragments_dir, exist_ok=True)

    fragments = []
    gaps = []
    run = None
    sequence = 0
    recovered_records = 0
    recovered_blocks = 0

    for entry in basis.entries:
        try:
            segment = bytes(read_at(source, entry.offset, entry.length))
            header_count, header_bits, header_length = block_header(segment, entry.offset)
            require(header_length == entry.length, 'directory_entry',
                    basis.directory_offset + entry.pos + F_LENGTH)
            require(header_count == entry.samples, 'directory_entry',
                    basis.directory_offset + entry.pos + F_SAMPLES)
            raw, actual_first, actual_last = decode_block(segment, entry.offset)
            require(len(raw) // RECORD.size == entry.samples, 'directory_entry',
                    basis.directory_offset + entry.pos + F_SAMPLES)
            require(actual_first == entry.first, 'directory_entry',
                    basis.directory_offset + entry.pos + F_FIRST)
            require(actual_last == entry.last, 'directory_entry',
                    basis.directory_offset + entry.pos + F_LAST)
        except FormatError as error:
            gaps.append(_gap_for(entry, error))
            if run is not None:
                fragments.append(run.finalize())
                run = None
            continue

        if run is None:
            run = _FragmentRun(staging_dir, sequence, entry)
            sequence += 1
        run.add(entry, segment, raw)
        recovered_records += entry.samples
        recovered_blocks += 1

    if run is not None:
        fragments.append(run.finalize())

    manifest = {
        'format': PACKAGE_FORMAT,
        'manifest_version': MANIFEST_VERSION,
        'source': {
            'path': source_label,
            'size': basis.size,
            'sha256': _hash_source(source),
        },
        'record_bytes': RECORD.size,
        'blocks_per_full_block': BLOCK,
        'limits': {
            'max_blocks': MAX_BLOCKS,
            'max_records': MAX_RECORDS,
            'max_raw_bytes': MAX_RAW,
            'max_container_bytes': MAX_FILE,
            'read_request_bytes': CHUNK,
        },
        'summary': {
            'block_count': len(basis.entries),
            'record_count': basis.total,
            'fragment_count': len(fragments),
            'recovered_block_count': recovered_blocks,
            'recovered_record_count': recovered_records,
            'gap_block_count': len(gaps),
            'gap_record_count': sum(gap['record_count'] for gap in gaps),
        },
        'fragments': fragments,
        'gaps': gaps,
    }

    manifest_path = os.path.join(staging_dir, MANIFEST_NAME)
    payload = (json.dumps(manifest, separators=(',', ':'), ensure_ascii=False)
                + '\n').encode('utf-8')
    fd = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600)
    try:
        with os.fdopen(fd, 'wb', buffering=0) as file:
            write_all(file, payload)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        try:
            os.unlink(manifest_path)
        except FileNotFoundError:
            pass
        raise
    return manifest


def recover(input_path, output_path):
    """One-call recovery entry point used by the CLI and in-process callers.

    Opens the stable plain source, builds the package through the same
    publication pipeline as the ``recover`` subcommand (locking, staging,
    atomic swap and durability handling) and returns the manifest dict.
    Failures raise ``FormatError`` (with ``category``/``offset``) or
    ``OSError``; an existing output target is preserved on failure.
    """
    # Lazy import: __main__ imports this module, so a module-level import here
    # would form a cycle.
    from timestamp_xor_series.__main__ import publish_recovery

    source = open(input_path, 'rb', buffering=0,
                  opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK))
    try:
        identity = os.fstat(source.fileno())
        require(stat.S_ISREG(identity.st_mode), 'input_type', 0)

        def build(staging_path):
            return build_recovery_package(source, staging_path, os.fsdecode(input_path))

        return publish_recovery(output_path, identity, build)
    finally:
        source.close()
