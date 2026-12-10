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

from . import CHUNK, RECORD, Decoder, Encoder, FormatError, read_block, require, stream
from .windows import WINDOW_ALIASES, export_windows, windows_from_options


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
    is_windows = args.action == 'windows'
    windows = windows_from_options(args.window_options) if is_windows else None
    source_context = (nullcontext(StdinReader(sys.stdin.buffer.raw)) if args.input == '-'
                      else open(args.input, 'rb', buffering=0,
                                opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)))
    with source_context as source:
        identity = os.fstat(source.fileno())
        require(args.input != '-' or args.action not in ('block', 'windows'),
                'input_type', 0)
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
            if is_windows:
                return export_windows(source, windows, receive)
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
    windows_mode = modes.add_parser(
        'windows', aliases=WINDOW_ALIASES,
        help='export raw records hitting one or more half-open time windows')
    windows_mode.add_argument('input', help='stable, seekable ordinary TXS1 file')
    windows_mode.add_argument('-o', '--output', required=True,
                              help='destination for the concatenated raw 16-byte records')
    windows_mode.add_argument(
        '--window', '--range', dest='window_options', action='append', nargs=2,
        metavar=('LOW', 'HIGH'),
        help='half-open interval [LOW, HIGH) in archive timestamp units; '
             'repeat 1 to 4096 times. LOW is within signed i64; HIGH may be 2^63. '
             'Equal endpoints denote an empty window.')
    args = parser.parse_args(argv)
    if args.action in WINDOW_ALIASES:
        args.action = 'windows'
    try:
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
