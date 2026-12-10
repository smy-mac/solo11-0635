#!/usr/bin/env python3
"""Offline regression tests for the TXS1 multi-window export operation.

The new ``windows`` subcommand exports the raw 16-byte records hit by one to
4096 half-open ``[low, high)`` timestamp windows from a stable, seekable
TXS1 file, following the existing atomic publication semantics.

This module verifies, through the production entry
(``timestamp_xor_series.__main__.main`` and the ``python -m`` CLI):

* the exact worker-0 benchmark contract: seed 704921, smooth/bursts/special
  inputs of 4099 records each and the prescribed four windows -> 19 records
  and byte-identical output for every profile;
* the sparse read budget in a separate export process per run, with one
  warm-up and three measured repeats in fresh work directories: the maximum
  source-read byte totals must stay at or below 1203 / 9270 / 5437 and every
  single read request must be at most 64 KiB;
* window validation, ordering, deduplication, overlap/touch semantics and
  preservation of -0.0 / NaN payload bits;
* whole-archive directory/tail/header checks even on zero hits, and the
  guarantee that non-involved block payloads and CRCs are never read;
* failure categories and zero-based offsets for corrupted hit payloads,
  directory/header contradictions with a valid directory CRC, truncation
  and trailing garbage;
* same-file/hardlink rejection, non-blocking lock contention, SIGKILL
  preservation and restart, and publication-uncertain reporting.
"""
import builtins
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parents[0]
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from oracle import reference  # noqa: E402
from timestamp_xor_series import ENTRY, HEADER, RECORD, TAIL, U32  # noqa: E402
from timestamp_xor_series.__main__ import main  # noqa: E402

CLI = [sys.executable or 'python3', '-B', '-m', 'timestamp_xor_series']
PYTHON = sys.executable or os.readlink('/proc/self/exe')

SEED = 704921
COUNT = 4099
PROFILES = ('smooth', 'bursts', 'special')
# Acceptance read-byte caps for worker 0's three independent inputs.
BUDGET_CAPS = {'smooth': 1203, 'bursts': 9270, 'special': 5437}
U64_MAX = (1 << 64) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
UPPER_LIMIT = 1 << 63


def load_baseline_module():
    spec = importlib.util.spec_from_file_location(
        'txs_verify_baseline', ROOT / 'tools' / 'verify_baseline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = load_baseline_module()


def worker0_rows(profile):
    """Exact generator used by tools/verify_baseline.py worker 0."""
    return list(BASELINE.samples(0, profile))


def benchmark_windows(rows):
    """The four prescribed windows, in the spec's order."""
    times = [time for time, _value in rows]
    return [(times[2064], times[2072]),
            (times[20], times[24]),
            (times[4096], UPPER_LIMIT),
            (times[16], times[21])]


def window_argv(windows):
    argv = []
    for low, high in windows:
        argv.extend(('--window', str(low), str(high)))
    return argv


def matched_indices(rows, windows):
    return [index for index, (time, _value) in enumerate(rows)
            if any(low <= time < high for low, high in windows)]


def records_bytes(rows, indices):
    return b''.join(RECORD.pack(*rows[index]) for index in indices)


def encode_rows(folder, name, rows):
    folder = Path(folder)
    raw_path = folder / f'{name}.raw'
    txs_path = folder / f'{name}.txs'
    raw_path.write_bytes(b''.join(RECORD.pack(*row) for row in rows))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = main(['encode', str(raw_path), '-o', str(txs_path)])
    assert rc == 0
    return txs_path


def parse_directory(txs_path):
    data = Path(txs_path).read_bytes()
    size = len(data)
    _tag, directory_start, directory_length, total = TAIL.unpack_from(data, size - TAIL.size - 4)
    directory = data[directory_start:directory_start + directory_length]
    count = U32.unpack_from(directory, 1)[0]
    entries = [ENTRY.unpack_from(directory, 5 + index * ENTRY.size)
               for index in range(count)]
    return dict(data=data, size=size, start=directory_start,
                length=directory_length, count=count, total=total, entries=entries)


def run_cli(argv, cwd=None, env=None, timeout=30):
    return subprocess.run(CLI + argv, cwd=str(cwd) if cwd else str(ROOT),
                         env=env, capture_output=True, stdin=subprocess.DEVNULL,
                         timeout=timeout)


def cli_env(extra=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    if extra:
        env.update(extra)
    return env


class BenchmarkAcceptanceTests(unittest.TestCase):
    """The exact worker-0 acceptance contract and read budget."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='txs-windows-accept-')
        cls.folder = Path(cls.temp.name)
        cls.inputs = {}
        for profile_index, name in enumerate(PROFILES):
            rows = worker0_rows(profile_index)
            txs = encode_rows(cls.folder, name, rows)
            windows = benchmark_windows(rows)
            indices = matched_indices(rows, windows)
            expected = records_bytes(rows, indices)
            cls.inputs[name] = dict(rows=rows, txs=txs, windows=windows,
                                   indices=indices, expected=expected,
                                   sha256=hashlib.sha256(expected).hexdigest())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_prescribed_index_union_is_19_records(self):
        expected_indices = list(range(16, 24)) + list(range(2064, 2072)) + list(range(4096, 4099))
        for name in PROFILES:
            self.assertEqual(self.inputs[name]['indices'], expected_indices, name)
            self.assertEqual(len(self.inputs[name]['indices']), 19, name)
            self.assertEqual(len(self.inputs[name]['expected']), 19 * RECORD.size, name)

    def test_in_process_production_entry_exact_output(self):
        for name in PROFILES:
            spec = self.inputs[name]
            output = self.folder / f'inproc-{name}.raw'
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = main(['windows', str(spec['txs']), '-o', str(output),
                           *window_argv(spec['windows'])])
            self.assertEqual(rc, 0, stderr.getvalue())
            self.assertEqual(output.read_bytes(), spec['expected'], name)
            self.assertEqual(stdout.getvalue().strip(), 'windows records=19', name)

    def test_process_protocol_read_budget_and_reruns(self):
        measurements = {}
        for name in PROFILES:
            spec = self.inputs[name]
            windows_args = window_argv(spec['windows'])

            # One warm-up export per input in its own work directory.
            warm_dir = self.folder / f'warm-{name}'
            warm_dir.mkdir()
            warm_out = warm_dir / 'hits.raw'
            warm = run_cli(['windows', str(spec['txs']), '-o', str(warm_out),
                            *windows_args], cwd=warm_dir, env=cli_env())
            self.assertEqual(warm.returncode, 0, warm.stderr.decode(errors='replace'))
            self.assertEqual(warm_out.read_bytes(), spec['expected'], name)
            self.assertIn(b'windows records=19', warm.stdout)

            counts = []
            for repeat in range(3):
                work_dir = self.folder / f'rep-{name}-{repeat}'
                work_dir.mkdir()
                count_json = work_dir / 'reads.json'
                output = work_dir / 'hits.raw'
                helper = [PYTHON, '-B', str(TESTS_DIR / 'count_reads.py'),
                          str(spec['txs']), str(count_json),
                          'windows', str(spec['txs']), '-o', str(output),
                          *windows_args]
                env = cli_env({'TXS_REPO_ROOT': str(ROOT)})
                result = subprocess.run(helper, cwd=str(work_dir), env=env,
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0,
                                 result.stderr.decode(errors='replace'))
                report = json.loads(count_json.read_text(encoding='utf-8'))
                self.assertEqual(report['rc'], 0)
                self.assertLessEqual(report['max_read_request'], 65536, name)
                self.assertEqual(output.read_bytes(), spec['expected'],
                                 f'{name} repeat {repeat} output mismatch')
                self.assertIn('windows records=19', result.stdout.decode())
                counts.append(report['read_bytes'])

            self.assertEqual(len(set(counts)), 1, f'{name} reads not deterministic: {counts}')
            maximum = max(counts)
            measurements[name] = maximum
            print(f'\n[window-budget] {name}: reads per repeat={counts} '
                  f'max={maximum} cap={BUDGET_CAPS[name]} '
                  f'headroom={BUDGET_CAPS[name] - maximum}')
            self.assertLessEqual(maximum, BUDGET_CAPS[name],
                                  f'{name} read budget exceeded: {maximum} > {BUDGET_CAPS[name]}')
        # The three profile caps are the acceptance constants from the task.
        self.assertEqual(set(measurements), set(BUDGET_CAPS))


class WindowSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='txs-windows-sem-')
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_main(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_empty_archive_publishes_zero_bytes(self):
        txs = self.folder / 'empty.txs'
        txs.write_bytes(reference([]))
        output = self.folder / 'empty.out'
        rc, out, err = self.run_main(['windows', str(txs), '-o', str(output),
                                      '--window', str(I64_MIN), str(UPPER_LIMIT)])
        self.assertEqual(rc, 0, err)
        self.assertTrue(output.exists())
        self.assertEqual(output.read_bytes(), b'')
        self.assertEqual(out.strip(), 'windows records=0')

    def test_no_hit_still_reports_zero_and_publishes_empty(self):
        rows = [(1000 + index, U64_MAX - index) for index in range(5)]
        txs = encode_rows(self.folder, 'far', rows)
        output = self.folder / 'nohit.out'
        rc, out, err = self.run_main(['windows', str(txs), '-o', str(output),
                                      '--window', '0', '10'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(output.read_bytes(), b'')
        self.assertEqual(out.strip(), 'windows records=0')

    def test_window_validation(self):
        rows = [(0, 0), (1, 1), (2, 0)]
        txs = self.folder / 'three.txs'
        txs.write_bytes(reference(rows))
        output = self.folder / 'val.out'

        cases = [
            ([], 'window_count offset=0'),
            (['--window', str(I64_MAX + 1), str(UPPER_LIMIT)], 'window_endpoint offset=0'),
            (['--window', str(I64_MIN - 1), '0'], 'window_endpoint offset=0'),
            (['--window', '-1', str(UPPER_LIMIT + 1)], 'window_endpoint offset=0'),
            (['--window', '10', '5'], 'window_reversed offset=0'),
            (['--window', '1x', '2'], 'window_endpoint offset=0'),
            (['--window', '1.5', '2'], 'window_endpoint offset=0'),
            (['--window', ' 1', '2'], 'window_endpoint offset=0'),
        ]
        for extra, expected_error in cases:
            with self.subTest(extra=extra):
                rc, _out, err = self.run_main(
                    ['windows', str(txs), '-o', str(output), *extra])
                self.assertEqual(rc, 1)
                self.assertIn(expected_error, err)
                # Failed validation must not create/replace the target.
                self.assertFalse(output.exists())

        # Exactly the 4096-window limit, exercised through the 'ranges' alias.
        many = ['--window', '0', '3'] * 4096
        rc, out, err = self.run_main(
            ['ranges', str(txs), '-o', str(output), *many])
        self.assertEqual(rc, 0, err)
        self.assertEqual(output.read_bytes(),
                         b''.join(RECORD.pack(*row) for row in rows))
        self.assertEqual(out.strip(), 'windows records=3')

        # Equal endpoints denote an empty window and publish zero bytes.
        empty_output = self.folder / 'equal.out'
        rc, out, err = self.run_main(['extract', str(txs), '-o', str(empty_output),
                                      '--window', '1', '1'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(empty_output.read_bytes(), b'')
        self.assertEqual(out.strip(), 'windows records=0')

    def test_ordering_dedup_overlap_touch_and_special_bits(self):
        rows = [
            (-10, 0x0000000000000000),        # positive zero
            (0, 0x8000000000000000),         # negative zero
            (1, 0x7ff0000000000000),         # +infinity
            (2, 0xfff0000000000000),         # -infinity
            (3, 0x7ff8000000000001),         # quiet NaN with payload
            (100, 0xfff0000000000001),       # negative NaN with payload
            (I64_MAX, 0x123456789abcdef0),   # largest i64 timestamp
        ]
        txs = encode_rows(self.folder, 'bits', rows)
        windows = [
            (1, 3),          # indices 2,3
            (2, 4),          # indices 3,4 (overlap at timestamp 2)
            (3, 3),          # empty equal window
            (-10, 0),        # index 0
            (0, 1),          # index 1
            (3, 100),        # index 4
            (100, UPPER_LIMIT),  # indices 5,6; high is 2**63
            (1, 3),          # exact duplicate of the first window
        ]
        output = self.folder / 'bits.out'
        rc, out, err = self.run_main(['windows', str(txs), '-o', str(output),
                                      *window_argv(windows)])
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.strip(), 'windows records=7')
        # Shuffled/overlapping/duplicate windows still yield every record once,
        # in source order, with all 16 bytes untouched.
        self.assertEqual(output.read_bytes(),
                         b''.join(RECORD.pack(*row) for row in rows))

        touch_output = self.folder / 'touch.out'
        rc, _out, err = self.run_main(['windows', str(txs), '-o', str(touch_output),
                                       '--window', '0', '2',
                                       '--window', '2', '4'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(touch_output.read_bytes(), records_bytes(rows, [1, 2, 3, 4]))

    def test_stdin_is_rejected_because_windows_needs_addressable_file(self):
        output = self.folder / 'stdin.out'
        result = run_cli(['windows', '-', '-o', str(output),
                          '--window', '0', '3'], env=cli_env())
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(b'input_type offset=0', result.stderr)
        self.assertFalse(output.exists())

    def test_same_file_hardlink_and_symlink_rejected(self):
        txs = self.folder / 'same.txs'
        txs.write_bytes(reference([(0, 0), (1, 1)]))
        rc, _out, err = self.run_main(['windows', str(txs), '-o', str(txs),
                                       '--window', '0', '2'])
        self.assertEqual(rc, 1)
        self.assertIn('same_file offset=0', err)

        link = self.folder / 'hardlink.txs'
        os.link(txs, link)
        rc, _out, err = self.run_main(['windows', str(txs), '-o', str(link),
                                       '--window', '0', '2'])
        self.assertEqual(rc, 1)
        self.assertIn('same_file offset=0', err)

        target = self.folder / 'regular-target'
        target.write_bytes(b'x')
        symlink = self.folder / 'link-target'
        symlink.symlink_to(target)
        rc, _out, err = self.run_main(['windows', str(txs), '-o', str(symlink),
                                       '--window', '0', '2'])
        self.assertEqual(rc, 1)
        self.assertIn('output_type offset=0', err)

    def test_lock_conflict_is_nonblocking(self):
        txs = self.folder / 'lock.txs'
        txs.write_bytes(reference([(0, 0)]))
        output = self.folder / 'locked.raw'
        key = '.txs1-' + hashlib.sha256(os.fsencode(output.name)).hexdigest()
        lock_path = self.folder / (key + '.lock')
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rc, _out, err = self.run_main(['windows', str(txs), '-o', str(output),
                                           '--window', '0', '1'])
            self.assertEqual(rc, 1)
            self.assertIn('output_locked offset=0', err)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        self.assertFalse(output.exists())


class StructureAndRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='txs-windows-fault-')
        self.folder = Path(self.temp.name)
        # 300 records -> two blocks (256 + 44), times are index * 7.
        self.rows = [(index * 7, (index * 2654435761) & U64_MAX)
                     for index in range(300)]
        self.txs = encode_rows(self.folder, 'multi', self.rows)
        self.info = parse_directory(self.txs)
        self.assertEqual(self.info['count'], 2)

    def tearDown(self):
        self.temp.cleanup()

    def run_main(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_corrupt_hit_payload_reports_crc_offset_and_reruns(self):
        e0 = self.info['entries'][0]
        off0, len0 = e0[0], e0[1]
        crc_offset = off0 + len0 - 4
        bad = self.folder / 'corrupt-hit.txs'
        data = bytearray(self.txs.read_bytes())
        data[off0 + HEADER.size + 3] ^= 0xFF  # inside block 0 payload
        bad.write_bytes(bytes(data))

        target = self.folder / 'result.raw'
        old = b'existing target bytes must survive'
        target.write_bytes(old)

        rc, _out, err = self.run_main(['windows', str(bad), '-o', str(target),
                                       '--window', '0', '100'])
        self.assertEqual(rc, 1)
        self.assertIn(f'crc offset={crc_offset}', err)
        self.assertEqual(target.read_bytes(), old)

        # Stable correct input rerun publishes the complete new result.
        rc, out, err = self.run_main(['windows', str(self.txs), '-o', str(target),
                                       '--window', '0', '100'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.strip(), 'windows records=15')
        self.assertEqual(target.read_bytes(), records_bytes(self.rows, range(15)))

    def test_corrupt_non_involved_payload_is_not_read(self):
        e1 = self.info['entries'][1]
        off1, len1 = e1[0], e1[1]
        bad = self.folder / 'corrupt-other.txs'
        data = bytearray(self.txs.read_bytes())
        data[off1 + HEADER.size + 3] ^= 0xFF  # block 1 payload, CRC now bad
        bad.write_bytes(bytes(data))

        output = self.folder / 'other-ok.raw'
        # Window [0,100) only intersects block 0 (block 1 starts at t=1792).
        rc, _out, err = self.run_main(['windows', str(bad), '-o', str(output),
                                       '--window', '0', '100'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(output.read_bytes(), records_bytes(self.rows, range(15)))

    def test_valid_directory_crc_contradicting_block_header(self):
        info = self.info
        e1_pos = 5 + 1 * ENTRY.size
        patched = bytearray(info['data'])
        # Directory entry 1 declares 43 samples while the real block has 44;
        # recompute the directory CRC so the directory checksum itself is valid.
        patched[info['start'] + e1_pos + 12] = 43
        body = bytes(patched[info['start']:info['start'] + info['length'] - 4])
        new_crc = __import__('zlib').crc32(body) & 0xFFFFFFFF
        patched[info['start'] + info['length'] - 4:info['start'] + info['length']] = \
            new_crc.to_bytes(4, 'little')
        bad = self.folder / 'dir-contradiction.txs'
        bad.write_bytes(bytes(patched))

        # Sanity: the rebuilt directory CRC verifies.
        import zlib
        directory = bytes(patched[info['start']:info['start'] + info['length']])
        self.assertEqual(zlib.crc32(directory[:-4]) & 0xFFFFFFFF,
                         U32.unpack_from(directory, len(directory) - 4)[0])

        target = self.folder / 'contradiction-out.raw'
        target.write_bytes(b'keep me')
        rc, _out, err = self.run_main(['windows', str(bad), '-o', str(target),
                                       '--window', '1792', '2100'])
        self.assertEqual(rc, 1)
        expected_offset = info['start'] + e1_pos + 12
        self.assertIn(f'directory_entry offset={expected_offset}', err)
        self.assertEqual(target.read_bytes(), b'keep me')

    def test_truncated_tail_and_trailing_garbage(self):
        original = self.txs.read_bytes()
        truncated = self.folder / 'truncated.txs'
        truncated.write_bytes(original[:-10])
        target = self.folder / 'trunc-out.raw'
        target.write_bytes(b'old')
        rc, _out, err = self.run_main(['windows', str(truncated), '-o', str(target),
                                       '--window', '0', '100'])
        self.assertEqual(rc, 1)
        self.assertTrue(re.search(r'^[a-z_]+ offset=\d+$', err.strip()), err)
        self.assertEqual(target.read_bytes(), b'old')

        garbage = self.folder / 'garbage.txs'
        garbage.write_bytes(original + b'JUNK')
        rc, _out, err = self.run_main(['windows', str(garbage), '-o',
                                       str(self.folder / 'garb-out.raw'),
                                       '--window', '0', '100'])
        self.assertEqual(rc, 1)
        bad_size = len(original) + 4
        self.assertIn(f'tail_tag offset={bad_size - TAIL.size - 4}', err)

    def test_intersecting_block_with_zero_hits_is_fully_validated(self):
        # Records sit at t=0,100,101; window [10,20) intersects the block's
        # declared [0,101] span but contains no record.
        rows = [(0, 0), (100, 1), (101, 2)]
        txs = encode_rows(self.folder, 'gap', rows)
        output = self.folder / 'gap.out'
        rc, out, err = self.run_main(['windows', str(txs), '-o', str(output),
                                       '--window', '10', '20'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(output.read_bytes(), b'')
        self.assertEqual(out.strip(), 'windows records=0')

        # Corrupting that block's payload must still be detected: the block
        # was selected for full local validation despite having no hit.
        info = parse_directory(txs)
        off, length = info['entries'][0][0], info['entries'][0][1]
        bad = self.folder / 'gap-corrupt.txs'
        data = bytearray(txs.read_bytes())
        data[off + HEADER.size + 2] ^= 0x01
        bad.write_bytes(bytes(data))
        rc, _out, err = self.run_main(['windows', str(bad), '-o',
                                       str(self.folder / 'gap-corrupt.out'),
                                       '--window', '10', '20'])
        self.assertEqual(rc, 1)
        self.assertIn(f'crc offset={off + length - 4}', err)

    def test_read_ranges_skip_non_involved_payloads(self):
        intervals = []
        requests = []
        real_open = builtins.open

        class RecordingSource:
            def __init__(self, handle):
                self._handle = handle
                self.position = 0

            def read(self, size=-1):
                data = self._handle.read(size)
                if isinstance(data, (bytes, bytearray)):
                    intervals.append((self.position, self.position + len(data)))
                    self.position += len(data)
                if isinstance(size, int):
                    requests.append(size)
                return data

            def seek(self, offset, whence=os.SEEK_SET):
                self.position = self._handle.seek(offset, whence)
                return self.position

            def fileno(self):
                return self._handle.fileno()

            def __enter__(self):
                self._handle.__enter__()
                return self

            def __exit__(self, *exc):
                return self._handle.__exit__(*exc)

        source_path = str(self.txs)

        def patched_open(file, mode='r', *args, **kwargs):
            handle = real_open(file, mode, *args, **kwargs)
            if os.fspath(file) == source_path and 'b' in mode:
                return RecordingSource(handle)
            return handle

        import timestamp_xor_series.__main__ as cli_module
        original_open = getattr(cli_module, 'open', None)
        cli_module.open = patched_open
        try:
            output = self.folder / 'scoped.raw'
            rc, _out, err = self.run_main(['windows', source_path, '-o', str(output),
                                           '--window', '0', '100'])
        finally:
            if original_open is None:
                del cli_module.open
            else:
                cli_module.open = original_open
        self.assertEqual(rc, 0, err)
        self.assertLessEqual(max(requests), 65536)

        e1 = self.info['entries'][1]
        off1, len1 = e1[0], e1[1]
        payload_region = (off1 + HEADER.size, off1 + len1)
        for start, end in intervals:
            # No read may overlap block 1's payload or CRC region.
            self.assertFalse(start < payload_region[1] and end > payload_region[0],
                             f'read {start}-{end} touched non-involved payload')
        # But block 1's 7-byte header must have been checked.
        self.assertTrue(any(start <= off1 and end >= off1 + HEADER.size
                            for start, end in intervals))

    def test_directory_sync_uncertainty_reports_and_reruns(self):
        source = self.folder / 'golden.txs'
        source.write_bytes(reference([(0, 0), (1, 1), (2, 0)]))
        target = self.folder / 'uncertain.raw'
        target.write_bytes(b'old target')
        expected = b''.join(RECORD.pack(*row) for row in [(0, 0), (1, 1), (2, 0)])

        original_fsync = os.fsync

        def failing_directory_fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(5, 'directory sync failure')
            original_fsync(fd)

        stderr = io.StringIO()
        with patch('os.fsync', side_effect=failing_directory_fsync), \
                contextlib.redirect_stderr(stderr):
            rc = main(['windows', str(source), '-o', str(target),
                       '--window', '0', '3'])
        self.assertEqual(rc, 1)
        self.assertIn('publication_uncertain', stderr.getvalue())
        # Replacement happened before the directory sync failure.
        self.assertEqual(target.read_bytes(), expected)

        rc, _out, err = self.run_main(['windows', str(source), '-o', str(target),
                                       '--window', '0', '3'])
        self.assertEqual(rc, 0, err)
        self.assertEqual(target.read_bytes(), expected)

    def test_sigkill_preserves_target_and_restart_succeeds(self):
        source = self.folder / 'crash.txs'
        rows3 = [(0, 0), (1, 1), (2, 0)]
        source.write_bytes(reference(rows3))
        target = self.folder / 'crash-target.raw'
        old = b'unchanged-bytes-after-kill'
        target.write_bytes(old)
        expected = b''.join(RECORD.pack(*row) for row in rows3)
        windows_args = ['--window', '0', '3']

        ready_r, ready_w = os.pipe()
        proceed_r, proceed_w = os.pipe()
        cmd = CLI + ['windows', str(source), '-o', str(target), *windows_args]
        env = cli_env({'TXS_TEST_BARRIER_FDS': f'{ready_w},{proceed_r}'})
        child = subprocess.Popen(cmd, env=env, cwd=str(ROOT),
                                 pass_fds=(ready_w, proceed_r),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            try:
                self.assertTrue(select_readable(ready_r, 10))
                self.assertEqual(os.read(ready_r, 1), b'!')
            except Exception:
                child.kill()
                child.communicate(timeout=10)
                raise

            # A cooperating contender is rejected non-blockingly.
            competitor = run_cli(['windows', str(source), '-o', str(target),
                                   *windows_args], env=cli_env())
            self.assertEqual(competitor.returncode, 1)
            self.assertIn(b'output_locked', competitor.stderr)
            self.assertEqual(target.read_bytes(), old)

            child.kill()
            out, err = child.communicate(timeout=10)
            self.assertEqual(child.returncode, -signal.SIGKILL, (out, err))
            print(f'[windows-crash] pid={child.pid} status={child.returncode} '
                  f'stderr={err.decode(errors="replace")!r}')
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=10)
            for fd in (ready_r, ready_w, proceed_r, proceed_w):
                try:
                    os.close(fd)
                except OSError:
                    pass

        self.assertEqual(target.read_bytes(), old)
        restarted = run_cli(['windows', str(source), '-o', str(target),
                             *windows_args])
        self.assertEqual(restarted.returncode, 0, restarted.stderr.decode(errors='replace'))
        self.assertEqual(target.read_bytes(), expected)
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(),
                         hashlib.sha256(expected).hexdigest())


def select_readable(fd, timeout):
    import select
    return bool(select.select([fd], [], [], timeout)[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
