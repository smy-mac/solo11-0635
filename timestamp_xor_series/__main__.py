"""Command-line streaming and durable publication."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import os
import select
import shutil
import stat
import sys
import time

from . import CHUNK, RECORD, Decoder, Encoder, FormatError, read_block, require, stream
from .recovery import FRAGMENTS_DIR, build_recovery_package

RECOVER_ACTIONS = ('recover', 'recovery', 'restore')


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



def remove_tree(path):
    """Remove a private staging/backup directory tree without following links."""
    def on_error(func, target, error):
        raise OSError(f'cannot remove {target}: {error[1]}')

    shutil.rmtree(path, onerror=on_error)


def publish_recovery(path, source_identity, build):
    """Publish a recovery package directory with the same durability contract as
    the single-file publisher: persistent per-target nonblocking lock, reserved
    private staging, barrier before the swap, atomic directory replacement and
    parent fsync.  The previous package is moved aside and removed only after the
    new package is committed; any failure before the swap leaves the old target
    byte-for-byte intact."""
    parent, name = os.path.split(path)
    require(bool(name) and not name.startswith('.txs1-'), 'output_name', 0)
    key = '.txs1-' + hashlib.sha256(os.fsencode(name)).hexdigest()
    directory = os.open(parent or '.', os.O_RDONLY | os.O_DIRECTORY)
    staging_name = key + '.recovery-stage'
    backup_name = key + '.recovery-old'
    staging_path = os.path.join(parent or '.', staging_name)
    backup_path = os.path.join(parent or '.', backup_name)
    try:
        with output_lock(directory, key):
            target = inspect(directory, name)
            if target is not None:
                require((target.st_dev, target.st_ino)
                        != (source_identity.st_dev, source_identity.st_ino),
                        'same_file', 0)
                require(stat.S_ISDIR(target.st_mode), 'output_type', 0)
            for reserved, reserved_path in ((staging_name, staging_path),
                                             (backup_name, backup_path)):
                stale = inspect(directory, reserved)
                if stale is not None:
                    require(stat.S_ISDIR(stale.st_mode)
                            and stale.st_uid == os.geteuid()
                            and stat.S_IMODE(stale.st_mode) == 0o700,
                            'stage_identity', 0)
                    remove_tree(reserved_path)
            os.mkdir(staging_name, 0o700, dir_fd=directory)
            swapped_old = False
            try:
                manifest = build(staging_path)
                # Test barrier / pre-publication measurement point: every
                # package data file is written and fsynced, nothing is renamed.
                test_barrier()
                target = inspect(directory, name)
                if target is not None:
                    require(stat.S_ISDIR(target.st_mode), 'output_type', 0)
                    os.replace(name, backup_name, src_dir_fd=directory,
                               dst_dir_fd=directory)
                    swapped_old = True
                os.replace(staging_name, name, src_dir_fd=directory,
                           dst_dir_fd=directory)
                try:
                    os.fsync(directory)
                except OSError as error:
                    raise FormatError('publication_uncertain', 0) from error
            except BaseException:
                # Roll the previous package back if the swap itself failed after
                # moving it aside; always drop the incomplete staging tree.
                if swapped_old and inspect(directory, name) is None \
                        and inspect(directory, backup_name) is not None:
                    try:
                        os.replace(backup_name, name, src_dir_fd=directory,
                                   dst_dir_fd=directory)
                    except OSError:
                        pass
                if inspect(directory, staging_name) is not None:
                    remove_tree(staging_path)
                raise
            if inspect(directory, backup_name) is not None:
                try:
                    remove_tree(backup_path)
                    os.fsync(directory)
                except OSError:
                    # The new package is already committed; a reserved backup
                    # left behind is reclaimed by the next run.
                    pass
            # Best-effort durability of the package's own directory entries;
            # the parent fsync above is the publication commit point.
            for sub_name in (name, os.path.join(name, FRAGMENTS_DIR)):
                try:
                    sub_fd = os.open(sub_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                     dir_fd=directory)
                    try:
                        os.fsync(sub_fd)
                    finally:
                        os.close(sub_fd)
                except OSError:
                    pass
            return manifest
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


def run_recover(args):
    source = open(args.input, 'rb', buffering=0,
                  opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK))
    try:
        identity = os.fstat(source.fileno())
        require(stat.S_ISREG(identity.st_mode), 'input_type', 0)

        def build(staging_path):
            return build_recovery_package(source, staging_path, args.input)

        return publish_recovery(args.output, identity, build)
    finally:
        source.close()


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
    recover_mode = modes.add_parser(
        'recover', aliases=('recovery', 'restore'),
        help='salvage verified blocks from a damaged TXS1 into a package directory')
    recover_mode.add_argument('input')
    recover_mode.add_argument('-o', '--output', required=True,
                              help='recovery package directory to publish')
    args = parser.parse_args(argv)
    try:
        if args.action in RECOVER_ACTIONS:
            manifest = run_recover(args)
            summary = manifest['summary']
            print(f"recover fragments={summary['fragment_count']} "
                  f"gaps={summary['gap_block_count']} "
                  f"records={summary['recovered_record_count']} "
                  f"output={args.output}")
            return 0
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
