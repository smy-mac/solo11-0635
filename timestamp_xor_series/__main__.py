"""Command-line streaming and durable publication."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import os
import select
import stat
import sys
import time

from . import (CHUNK, HEADER, MAX_TIME, RECORD, Decoder, Encoder, FormatError,
               read_block, require, stream)


class Digest:
    def __init__(self):
        self.sha = hashlib.sha256()
        self.size = 0

    def add(self, data):
        self.sha.update(data)
        self.size += len(data)

    def value(self):
        return self.size, self.sha.digest()


def write_all(file, data):
    remaining = memoryview(data)
    while remaining:
        count = file.write(remaining)
        if not count or count < 0 or count > len(remaining):
            raise OSError('invalid write count')
        remaining = remaining[count:]


def inspect(directory, name):
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None


def private(info):
    return (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
            and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) == 0o600)


@contextmanager
def output_lock(directory, key):
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(key + '.lock', flags, 0o600, dir_fd=directory)
    try:
        require(private(os.fstat(fd)), 'lock_identity', 0)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FormatError('output_locked', 0) from error
        yield
    finally:
        os.close(fd)


def check_target(directory, name, sources):
    target = inspect(directory, name)
    if target is not None:
        require(stat.S_ISREG(target.st_mode), 'output_type', 0)
        if hasattr(sources, 'st_dev'):
            sources = [sources]
        for source in sources:
            require((target.st_dev, target.st_ino) != (source.st_dev, source.st_ino),
                    'same_file', 0)


def test_barrier():
    # Private inherited pipe descriptors used only by the crash tests.
    config = os.environ.get('TXS_TEST_BARRIER_FDS')
    if config is not None:
        ready, proceed = map(int, config.split(','))
        os.write(ready, b'!')
        require(select.select([proceed], [], [], 30)[0] and os.read(proceed, 1) == b'+',
                'test_barrier', 0)


def publish(path, source, produce, validate):
    parent, name = os.path.split(path)
    require(bool(name) and not name.startswith('.txs1-'), 'output_name', 0)
    key = '.txs1-' + hashlib.sha256(os.fsencode(name)).hexdigest()
    directory = os.open(parent or '.', os.O_RDONLY | os.O_DIRECTORY)
    staging = key + '.stage'
    try:
        with output_lock(directory, key):
            check_target(directory, name, source)
            stale = inspect(directory, staging)
            if stale is not None:
                require(private(stale), 'stage_identity', 0)
                os.unlink(staging, dir_fd=directory)
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW
            fd = os.open(staging, flags, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, 'w+b', buffering=0) as file:
                    result = produce(file)
                    file.seek(0)
                    validate(file)
                    os.fsync(file.fileno())
                    test_barrier()
                check_target(directory, name, source)
                os.replace(staging, name, src_dir_fd=directory, dst_dir_fd=directory)
                try:
                    os.fsync(directory)
                except OSError as error:
                    raise FormatError('publication_uncertain', 0) from error
                return result
            finally:
                try:
                    os.unlink(staging, dir_fd=directory)
                except FileNotFoundError:
                    pass
    finally:
        os.close(directory)



class StdinReader:
    def __init__(self, file):
        self.file = file
        self.offset = 0
        self.deadline = time.monotonic() + 90

    def fileno(self):
        return self.file.fileno()

    def read(self, length):
        remaining = self.deadline - time.monotonic()
        require(remaining > 0 and select.select([self.file], [], [], remaining)[0],
                'stdin_timeout', self.offset)
        data = self.file.read(length)
        if data is not None:
            self.offset += len(data)
        return data


def run(args):
    source_context = (nullcontext(StdinReader(sys.stdin.buffer.raw)) if args.input == '-'
                      else open(args.input, 'rb', buffering=0,
                                opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)))
    with source_context as source:
        identity = os.fstat(source.fileno())
        require(args.input != '-' or args.action != 'block', 'input_type', 0)
        require(args.input == '-' or stat.S_ISREG(identity.st_mode), 'input_type', 0)
        if args.action == 'verify':
            return stream(source, Decoder(lambda _: None))
        expected = Digest()

        def produce(file):
            if args.action == 'encode':
                return stream(source, Encoder(lambda data: write_all(file, data)),
                              observe=expected.add)

            def receive(data):
                write_all(file, data)
                expected.add(data)

            if args.action == 'decode':
                return stream(source, Decoder(receive))
            data = read_block(source, args.index)
            receive(data)
            return len(data) // RECORD.size

        def validate(file):
            actual = Digest()
            if args.action == 'encode':
                total = stream(file, Decoder(actual.add))
                require(total * RECORD.size == expected.size, 'readback', 0)
            else:
                for chunk in iter(lambda: file.read(CHUNK), b''):
                    actual.add(chunk)
            require(actual.value() == expected.value(), 'readback', 0)

        return publish(args.output, identity, produce, validate)


class MergeInputError(FormatError):
    """A format/integrity failure localized to one ordered merge input."""

    def __init__(self, index, count, category, offset, extra=''):
        self.input_index = index
        self.input_count = count
        super().__init__(category, offset)
        ordinal = index + 1
        self.args = (f'merge input={ordinal}/{count} segment={ordinal} '
                     f'category={category} offset={offset}{extra}',)


def merge_segments(paths, file, expected=None):
    """Stream ordered TXS1 segment files into one Encoder bound to ``file``.

    Each segment is fully decoded (block CRCs, directory cross-checks, tail and
    exact EOF) and its canonical records are fed to a single shared Encoder, so
    the published bytes equal one encode of the concatenated records.  Only
    bounded block-sized buffers are retained; every source read is at most
    CHUNK bytes.  Returns the total record count.
    """
    count = len(paths)
    require(count >= 1, 'input_count', 0)
    encoder = Encoder(lambda data: write_all(file, data))
    if expected is None:
        expected = Digest()
    total = 0
    previous_end = None  # last timestamp of the most recent non-empty segment
    for index, path in enumerate(paths):
        try:
            source = open(path, 'rb', buffering=0,
                          opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK))
        except OSError as error:
            raise MergeInputError(index, count, 'input_open', 0,
                                   f' errno={error.errno}') from error
        queue = []
        segment_records = 0
        first_time = None
        seam_offset = None
        last_time = None

        def receive(raw):
            expected.add(raw)
            queue.append((raw, decoder.offset))

        decoder = Decoder(receive)

        def drain():
            nonlocal segment_records, first_time, seam_offset, last_time
            while queue:
                raw, block_offset = queue.pop(0)
                records = len(raw) // RECORD.size
                if first_time is None:
                    first_time = RECORD.unpack_from(raw, 0)[0]
                    seam_offset = block_offset + HEADER.size
                    if previous_end is not None:
                        delta = first_time - previous_end
                        require(1 <= delta <= MAX_TIME, 'time_difference', seam_offset)
                last_time = RECORD.unpack_from(raw, len(raw) - RECORD.size)[0]
                try:
                    encoder.feed(raw)
                except FormatError as error:
                    # Encoder diagnostics carry a merge-global raw offset; the
                    # failing block belongs to the segment currently processed.
                    raise MergeInputError(index, count, error.category,
                                          block_offset + HEADER.size) from error
                segment_records += records

        try:
            with source:
                identity = os.fstat(source.fileno())
                require(stat.S_ISREG(identity.st_mode), 'input_type', 0)
                while True:
                    try:
                        chunk = source.read(CHUNK)
                    except OSError as error:
                        raise FormatError('read', decoder.received) from error
                    if not chunk:
                        require(chunk == b'', 'read', decoder.received)
                        decoder.finish()
                        break
                    require(len(chunk) <= CHUNK, 'read', decoder.received)
                    decoder.feed(chunk)
                    drain()
                drain()
        except MergeInputError:
            raise
        except FormatError as error:
            # Decoder offsets are already zero-based within this segment file.
            raise MergeInputError(index, count, error.category, error.offset) from error
        except OSError as error:
            raise MergeInputError(index, count, 'read', decoder.received,
                                   f' errno={error.errno}') from error
        total += segment_records
        decoder_total = decoder.total
        require(decoder_total == segment_records, 'session_state', 0)
        if first_time is not None:
            previous_end = last_time
    encoder.finish()
    require(encoder.total == total, 'session_state', 0)
    return total


def run_merge(args):
    paths = list(args.inputs)
    identities = []
    count = len(paths)
    for index, path in enumerate(paths):
        try:
            stat_result = os.stat(path)
        except OSError as error:
            raise MergeInputError(index, count, 'input_open', 0,
                                   f' errno={error.errno}') from error
        if not stat.S_ISREG(stat_result.st_mode):
            raise MergeInputError(index, count, 'input_type', 0)
        identities.append(stat_result)
    expected = Digest()

    def produce(file):
        return merge_segments(paths, file, expected)

    def validate(file):
        actual = Digest()
        total = stream(file, Decoder(actual.add))
        require(total * RECORD.size == expected.size, 'readback', 0)
        require(actual.value() == expected.value(), 'readback', 0)

    return publish(args.output, identities, produce, validate)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='timestamp_xor_series')
    modes = parser.add_subparsers(dest='action', required=True)
    for action in ('encode', 'decode', 'verify', 'block'):
        mode = modes.add_parser(action)
        mode.add_argument('input')
        if action == 'block':
            mode.add_argument('index', type=int)
        if action != 'verify':
            mode.add_argument('-o', '--output', required=True)
    merge_mode = modes.add_parser(
        'merge', aliases=('concat', 'concatenate', 'join', 'combine', 'cat'),
        help='merge one or more ordered TXS1 segments into one archive')
    merge_mode.add_argument('inputs', nargs='+', metavar='input')
    merge_mode.add_argument('-o', '--output', required=True)
    args = parser.parse_args(argv)
    if args.action in ('concat', 'concatenate', 'join', 'combine', 'cat'):
        args.action = 'merge'
    try:
        if args.action == 'merge':
            count = run_merge(args)
        else:
            count = run(args)
    except FormatError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError as error:
        print(f'io offset=0 errno={error.errno}', file=sys.stderr)
        return 1
    print(f'{args.action} records={count}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
