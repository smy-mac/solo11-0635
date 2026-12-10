"""Command-line streaming and durable publication."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
import select
import stat
import sys
import time

from . import (CHUNK, MAX_FILE, RECORD, U32, Decoder, Encoder, FormatError, read_block,
               require, stream)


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


def check_target(directory, name, source):
    target = inspect(directory, name)
    if target is not None:
        require(stat.S_ISREG(target.st_mode), 'output_type', 0)
        require(source is None or (target.st_dev, target.st_ino) !=
                (source.st_dev, source.st_ino), 'same_file', 0)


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
    uncertain = False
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
                    uncertain = True
                    raise FormatError('publication_uncertain', 0) from error
                return result
            finally:
                if not uncertain:
                    try:
                        os.unlink(staging, dir_fd=directory)
                    except FileNotFoundError:
                        pass
    finally:
        os.close(directory)



class StdinReader:
    def __init__(self, file, idle=False):
        self.file = file
        self.offset = 0
        self.idle = idle
        self.deadline = time.monotonic() + 90

    def fileno(self):
        return self.file.fileno()

    def read(self, length):
        if self.idle:
            self.deadline = time.monotonic() + 90
        remaining = self.deadline - time.monotonic()
        require(remaining > 0 and select.select([self.file], [], [], remaining)[0],
                'stdin_timeout', self.offset)
        data = self.file.read(length)
        if data is not None:
            self.offset += len(data)
        return data


PREFIX = 4
FRAME_CHUNK = 16384


def frame_name(frame):
    return f'{frame}.raw'


class Rejection(FormatError):
    """A complete frame failed TXS1 validation; its bytes were all consumed."""


class Frames:
    """Split a byte stream into length-prefixed TXS1 frames delivered one at a time."""

    def __init__(self, source):
        self.source = source
        self.offset = 0
        self.remaining = 0

    def read(self, length):
        require(1 <= length <= FRAME_CHUNK, 'read', self.offset)
        data = self.source.read(length)
        if not data:
            return b''
        require(len(data) <= length <= CHUNK, 'read', self.offset)
        self.offset += len(data)
        return data

    def exact(self, length):
        chunks, have = [], 0
        while have < length:
            chunk = self.read(length - have)
            if not chunk:
                break
            chunks.append(chunk)
            have += len(chunk)
        return b''.join(chunks)

    def begin(self):
        """Read one frame prefix; return its declared size, or None at clean EOF."""
        start = self.offset
        header = self.exact(PREFIX)
        if not header:
            return None
        require(len(header) == PREFIX, 'truncated_length', self.offset)
        size = U32.unpack(header)[0]
        require(1 <= size <= MAX_FILE, 'invalid_length', start)
        self.remaining = size
        return size

    def payload(self, length):
        """Return up to length frame bytes, b'' exactly when the frame is exhausted."""
        if not self.remaining:
            return b''
        chunk = self.read(min(length, self.remaining, FRAME_CHUNK))
        if not chunk:
            raise FormatError('truncated_frame', self.offset)
        self.remaining -= len(chunk)
        return chunk


class Payload:
    def __init__(self, frames):
        self.frames = frames

    def read(self, length):
        return self.frames.payload(length)


def accept_frame(directory, number, frames):
    expected = Digest()
    failed = []

    def produce(file):
        def sink(data):
            try:
                write_all(file, data)
            except BaseException as error:
                failed.append(error)
                raise
            expected.add(data)
        try:
            return stream(Payload(frames), Decoder(sink), FRAME_CHUNK)
        except FormatError as error:
            if failed or error.category in ('read', 'stdin_timeout', 'truncated_frame',
                                            'truncated_length', 'invalid_length'):
                raise
            raise Rejection(error.category, error.offset) from error

    def validate(file):
        actual = Digest()
        total = 0
        for chunk in iter(lambda: file.read(CHUNK), b''):
            actual.add(chunk)
            total += len(chunk) // RECORD.size
        require(total * RECORD.size == actual.size == expected.size and
                actual.value() == expected.value(), 'readback', 0)

    return publish(os.path.join(directory, frame_name(number)), None, produce, validate)


def receipt(**fields):
    """Emit one machine-readable line; offsets are relative to the frame they name."""
    print(json.dumps(fields), flush=True)


def receive(source, output):
    """Accept length-prefixed TXS1 frames until EOF between frames, publishing each.

    Prefix failures name the pipeline offset of the prefix start. A frame that ends
    early names the pipeline offset where input was missing. Rejections and output
    failures are relative to the frame (zero for publication errors).
    """
    os.makedirs(output, exist_ok=True)
    frames = Frames(source)
    number = rejected = 0
    while True:
        try:
            size = frames.begin()
        except FormatError as error:
            receipt(frame=number, ok=False, category=error.category, offset=error.offset)
            raise
        if size is None:
            break
        try:
            count = accept_frame(output, number, frames)
        except Rejection as error:
            receipt(frame=number, ok=False, category=error.category, offset=error.offset)
            number += 1
            rejected += 1
            continue
        except FormatError as error:
            position = frames.offset if error.category in ('truncated_frame',
                                                           'truncated_length') else 0
            receipt(frame=number, ok=False, category=error.category, offset=position)
            raise
        except OSError:
            receipt(frame=number, ok=False, category='io', offset=0)
            raise
        receipt(frame=number, ok=True, records=count)
        number += 1
    if rejected:
        raise FormatError('rejected_frames', frames.offset)
    return number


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

            def sink(data):
                write_all(file, data)
                expected.add(data)

            if args.action == 'decode':
                return stream(source, Decoder(sink))
            data = read_block(source, args.index)
            sink(data)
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


RECEIVE_ALIASES = ('receive', 'ingest', 'frames')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='timestamp_xor_series')
    modes = parser.add_subparsers(dest='action', required=True)
    modes.add_parser('receive', aliases=RECEIVE_ALIASES[1:],
                     help='accept length-prefixed TXS1 frames from stdin, one file per frame'
                     ).add_argument('output', help='directory receiving N.raw files')
    for action in ('encode', 'decode', 'verify', 'block'):
        mode = modes.add_parser(action)
        mode.add_argument('input')
        if action == 'block':
            mode.add_argument('index', type=int)
        if action != 'verify':
            mode.add_argument('-o', '--output', required=True)
    args = parser.parse_args(argv)
    receive_mode = args.action in RECEIVE_ALIASES
    try:
        count = (receive(StdinReader(sys.stdin.buffer.raw, idle=True), args.output)
                 if receive_mode else run(args))
    except FormatError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError as error:
        print(f'io offset=0 errno={error.errno}', file=sys.stderr)
        return 1
    if not receive_mode:
        print(f'{args.action} records={count}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
