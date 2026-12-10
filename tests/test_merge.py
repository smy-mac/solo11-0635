"""Offline regression tests for ordered TXS1 segment merging."""
import builtins
import fcntl
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import random
import select
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import interpret, reference  # noqa: E402
from timestamp_xor_series import (CHUNK, MAX_BLOCKS, MAX_FILE, MAX_RAW, MAX_RECORDS,
                                  MAX_TIME, RECORD, Encoder, read_block)  # noqa: E402
import timestamp_xor_series.__main__ as cli  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable or 'python3', '-B', '-m', 'timestamp_xor_series']
SEED = 704921
COUNT = 4099
SPACE_LIMIT = 111_704


def load_baseline():
    spec = importlib.util.spec_from_file_location('txs_verify_baseline',
                                                   ROOT / 'tools' / 'verify_baseline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = load_baseline()


def raw_bytes(rows):
    return b''.join(RECORD.pack(*row) for row in rows)


def drive_encode(rows, chunk=65536):
    output = []
    session = Encoder(output.append)
    data = raw_bytes(rows)
    for i in range(0, len(data), chunk):
        session.feed(data[i:i + chunk])
    self_count = session.finish()
    assert self_count == len(rows)
    return b''.join(output)


def make_rows(rng, n, start=0, gaps=(1, 2, 10, 100001)):
    t = start
    rows = []
    special = [0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000,
               0x7ff8000000000001, 0x8000000000000000, 0xffffffffffffffff]
    for _ in range(n):
        t += rng.choice(gaps)
        rows.append((t, rng.choice(special + [rng.getrandbits(64)])))
    return rows


def shift_to_seam(segments):
    """Shift every later non-empty segment so its first time is prev end + 1."""
    shifted = []
    previous_end = None
    for rows in segments:
        rows = list(rows)
        if rows:
            if previous_end is not None:
                delta = previous_end + 1 - rows[0][0]
                rows = [(t + delta, word) for t, word in rows]
            previous_end = rows[-1][0]
        shifted.append(rows)
    return shifted


def write_segment(folder, name, rows):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(reference(rows))
    return path


def run_cli(args, cwd=None, env=None):
    return subprocess.run(CLI + list(args), cwd=cwd or str(ROOT),
                          capture_output=True, env=env, timeout=180)


def baseline_workload():
    """Worker 0 samples, seed 704921, 4099 records per profile, seams at +1."""
    segs = [list(baseline.samples(0, profile)) for profile in range(3)]
    s1 = segs[0]
    d2 = s1[-1][0] + 1 - segs[1][0][0]
    s2 = [(t + d2, word) for t, word in segs[1]]
    d3 = s2[-1][0] + 1 - segs[2][0][0]
    s3 = [(t + d3, word) for t, word in segs[2]]
    return s1, s2, s3


class MergeByteIdentityTests(unittest.TestCase):
    def _check(self, folder, segments, alias='merge'):
        segments = shift_to_seam(segments)
        paths = [write_segment(folder, f'seg{i}.txs', rows)
                 for i, rows in enumerate(segments)]
        all_rows = [row for rows in segments for row in rows]
        target = Path(folder) / f'merged-{alias}.txs'
        result = run_cli([alias, *map(str, paths), '-o', str(target)])
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout.decode().strip(),
                         f'merge records={len(all_rows)}')
        merged = target.read_bytes()
        expected = reference(all_rows)
        self.assertEqual(merged, expected)
        self.assertEqual(merged, drive_encode(all_rows, 1))
        self.assertEqual(interpret(merged), all_rows)
        return target, all_rows

    def test_split_patterns_and_empty_segments(self):
        rng = random.Random(11)
        patterns = [
            [[]],
            [[], make_rows(rng, 1), []],
            [make_rows(rng, 1), make_rows(rng, 0), make_rows(rng, 1)],
            [make_rows(rng, 255), make_rows(rng, 1)],
            [make_rows(rng, 256), make_rows(rng, 256)],
            [make_rows(rng, 257), make_rows(rng, 1)],
            [make_rows(rng, 300), make_rows(rng, 257), [], make_rows(rng, 256),
             make_rows(rng, 5)],
            [make_rows(rng, 4099), make_rows(rng, 4099), make_rows(rng, 4099)],
            [make_rows(rng, 1), []],
            [[], make_rows(rng, 1)],
        ]
        with tempfile.TemporaryDirectory() as folder:
            for case, segments in enumerate(patterns):
                with self.subTest(case=case):
                    self._check(Path(folder) / f'c{case}', segments)

    def test_single_segment_is_reencoded_identically(self):
        rng = random.Random(13)
        rows = make_rows(rng, 500)
        with tempfile.TemporaryDirectory() as folder:
            seg = write_segment(folder, 'only.txs', rows)
            target = Path(folder) / 'out.txs'
            result = run_cli(['merge', str(seg), '-o', str(target)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(target.read_bytes(), reference(shift_to_seam([rows])[0]))

    def test_all_empty_segments_produce_empty_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [write_segment(folder, f'e{i}.txs', []) for i in range(3)]
            target = Path(folder) / 'empty.txs'
            result = run_cli(['merge', *map(str, paths), '-o', str(target)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout.decode().strip(), 'merge records=0')
            self.assertEqual(target.read_bytes(), reference([]))
            verified = run_cli(['verify', str(target)])
            self.assertEqual(verified.returncode, 0, verified.stderr.decode())
            decoded = Path(folder) / 'empty.raw'
            decoded_result = run_cli(['decode', str(target), '-o', str(decoded)])
            self.assertEqual(decoded_result.returncode, 0, decoded_result.stderr.decode())
            self.assertEqual(decoded.read_bytes(), b'')

    def test_special_bit_patterns_preserved(self):
        special_words = [0, 1 << 63, 0x8000000000000000, 0x7ff0000000000000,
                         0xfff0000000000000, 0x7ff8000000000000 | 0x123456789abc,
                         0xfff0000000000001 | 0x0fedcba987654,
                         0x7ff8000000000001, 0xffffffffffffffff]
        seg1 = [(i + 1, w) for i, w in enumerate(special_words)]
        seg2 = [(seg1[-1][0] + 1 + i, w) for i, w in
                enumerate([0x7ff8000000000000 | (i * 0x111111111111 & ((1 << 51) - 1))
                            for i in range(40)])]
        with tempfile.TemporaryDirectory() as folder:
            target, all_rows = self._check(Path(folder), [seg1, seg2])
            decoded = interpret(target.read_bytes())
            self.assertEqual([w for _, w in decoded], [w for _, w in all_rows])
            self.assertEqual(decoded[1][1], 1 << 63)       # +inf-ish exponent word
            self.assertEqual(decoded[2][1], 0x8000000000000000)  # negative zero
            self.assertEqual(decoded[5][1], seg1[5][1])    # quiet NaN payload

    def test_aliases_concat_and_join(self):
        rng = random.Random(5)
        segments = [make_rows(rng, 130), make_rows(rng, 300), []]
        with tempfile.TemporaryDirectory() as folder:
            for alias in ('concat', 'join'):
                self._check(Path(folder) / alias, segments, alias)

    def test_verify_decode_and_seam_blocks(self):
        rng = random.Random(23)
        segments = [make_rows(rng, 300), make_rows(rng, 257), make_rows(rng, 256),
                    make_rows(rng, 513), make_rows(rng, 9)]
        shifted = shift_to_seam(segments)
        all_rows = [r for s in shifted for r in s]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            target, _ = self._check(folder, segments)
            verified = run_cli(['verify', str(target)])
            self.assertEqual(verified.returncode, 0, verified.stderr.decode())
            self.assertIn(f'verify records={len(all_rows)}', verified.stdout.decode())
            restored = folder / 'restored.raw'
            decoded = run_cli(['decode', str(target), '-o', str(restored)])
            self.assertEqual(decoded.returncode, 0, decoded.stderr.decode())
            self.assertEqual(restored.read_bytes(), raw_bytes(all_rows))
            block_count = (len(all_rows) + 255) // 256
            seam_blocks = set()
            cumulative = 0
            for rows in shifted:
                if rows:
                    seam_blocks.update(range(cumulative // 256,
                                             (cumulative + len(rows) - 1) // 256 + 1))
                    cumulative += len(rows)
            with open(target, 'rb') as source:
                for index in range(block_count):
                    block_raw = read_block(source, index)
                    self.assertEqual(
                        block_raw, raw_bytes(all_rows[index * 256:(index + 1) * 256]),
                        f'block {index} mismatch')
            for index in sorted(seam_blocks):
                out = folder / f'seam-{index}.raw'
                result = run_cli(['block', str(target), str(index), '-o', str(out)])
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                self.assertEqual(out.read_bytes(),
                                 raw_bytes(all_rows[index * 256:(index + 1) * 256]))
            # Merged block 1 (records 256..511) cuts the 300/257 segment seam.
            out = folder / 'cross.raw'
            result = run_cli(['block', str(target), '1', '-o', str(out)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(out.read_bytes(), raw_bytes(all_rows[256:512]))


class MergeFailureTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        rng = random.Random(99)
        self.segments = [make_rows(rng, 300), make_rows(rng, 257), make_rows(rng, 100)]
        self.shifted = shift_to_seam([list(s) for s in self.segments])
        self.paths = [write_segment(self.folder, f'seg{i}.txs', s)
                      for i, s in enumerate(self.shifted)]
        self.segment_bytes = [p.read_bytes() for p in self.paths]
        self.target = self.folder / 'target.txs'
        self.old = b'old-target-contents' * 4
        self.target.write_bytes(self.old)

    def tearDown(self):
        self._tmp.cleanup()

    def assertMergeFails(self, args, expected_index, category, offset=None):
        result = run_cli(args)
        self.assertNotEqual(result.returncode, 0, result.stdout.decode())
        err = result.stderr.decode(errors='replace').strip()
        self.assertRegex(err, rf'input={expected_index}/3\b')
        self.assertRegex(err, rf'segment={expected_index}\b')
        self.assertIn(f'category={category}', err)
        if offset is not None:
            self.assertRegex(err, rf'offset={offset}\b')
        self.assertEqual(self.target.read_bytes(), self.old)
        leftovers = [p.name for p in self.folder.iterdir()
                     if p.name.startswith('.txs1-') and p.name.endswith('.stage')]
        self.assertEqual(leftovers, [], f'staging left behind: {leftovers}')
        return err

    def test_truncated_last_tail_byte(self):
        data = self.segment_bytes[2]
        bad = self.folder / 'seg2-trunc.txs'
        bad.write_bytes(data[:-1])
        self.assertMergeFails(
            ['merge', *map(str, self.paths[:2]), str(bad), '-o', str(self.target)],
            3, 'truncated', len(data) - 1)

    def test_truncated_mid_block(self):
        data = self.segment_bytes[1]
        cut = 1234
        bad = self.folder / 'seg1-cut.txs'
        bad.write_bytes(data[:cut])
        err = self.assertMergeFails(
            ['merge', str(self.paths[0]), str(bad), str(self.paths[2]),
             '-o', str(self.target)], 2, 'truncated', cut)
        self.assertTrue(err.endswith(f'offset={cut}'))

    def test_trailing_bytes_middle_segment(self):
        data = self.segment_bytes[1]
        bad = self.folder / 'seg1-trail.txs'
        bad.write_bytes(data + b'X')
        self.assertMergeFails(
            ['merge', str(self.paths[0]), str(bad), str(self.paths[2]),
             '-o', str(self.target)], 2, 'trailing_bytes', len(data))

    def test_bad_crc_second_segment(self):
        data = bytearray(self.segment_bytes[1])
        data[40] ^= 0x01
        bad = self.folder / 'seg1-crc.txs'
        bad.write_bytes(bytes(data))
        err = self.assertMergeFails(
            ['merge', str(self.paths[0]), str(bad), str(self.paths[2]),
             '-o', str(self.target)], 2, 'crc')
        self.assertRegex(err, r'offset=\d+')

    def test_crc_valid_but_lies_about_directory(self):
        data = bytearray(self.segment_bytes[1])
        tail_start = len(data) - 25
        dir_start = struct.unpack_from('<Q', data, tail_start + 1)[0]
        dir_len = struct.unpack_from('<I', data, tail_start + 9)[0]
        struct.pack_into('<Q', data, dir_start + 5,
                         struct.unpack_from('<Q', data, dir_start + 5)[0] + 1)
        import zlib
        crc = zlib.crc32(bytes(data[dir_start:dir_start + dir_len - 4]))
        struct.pack_into('<I', data, dir_start + dir_len - 4, crc)
        bad = self.folder / 'seg1-lie.txs'
        bad.write_bytes(bytes(data))
        self.assertMergeFails(
            ['merge', str(self.paths[0]), str(bad), str(self.paths[2]),
             '-o', str(self.target)], 2, 'directory_entry', dir_start + 5)

    def test_crc_valid_directory_count_lie(self):
        data = bytearray(self.segment_bytes[0])
        tail_start = len(data) - 25
        dir_start = struct.unpack_from('<Q', data, tail_start + 1)[0]
        dir_len = struct.unpack_from('<I', data, tail_start + 9)[0]
        struct.pack_into('<I', data, dir_start + 1, 4097)
        import zlib
        crc = zlib.crc32(bytes(data[dir_start:dir_start + dir_len - 4]))
        struct.pack_into('<I', data, dir_start + dir_len - 4, crc)
        bad = self.folder / 'seg0-count.txs'
        bad.write_bytes(bytes(data))
        self.assertMergeFails(['merge', str(bad), *map(str, self.paths[1:]),
                               '-o', str(self.target)], 1, 'directory_limit',
                              dir_start + 1)

    def test_last_segment_lying_directory_still_fails(self):
        # The final input may have delivered every record and have a valid CRC
        # on its directory, yet its directory entry contradicts the real block.
        data = bytearray(self.segment_bytes[2])  # 100 records -> one block entry
        tail_start = len(data) - 25
        dir_start = struct.unpack_from('<Q', data, tail_start + 1)[0]
        dir_len = struct.unpack_from('<I', data, tail_start + 9)[0]
        struct.pack_into('<Q', data, dir_start + 5,
                         struct.unpack_from('<Q', data, dir_start + 5)[0] + 1)
        import zlib
        crc = zlib.crc32(bytes(data[dir_start:dir_start + dir_len - 4]))
        struct.pack_into('<I', data, dir_start + dir_len - 4, crc)
        bad = self.folder / 'seg2-lie.txs'
        bad.write_bytes(bytes(data))
        self.assertMergeFails(
            ['merge', *map(str, self.paths[:2]), str(bad), '-o', str(self.target)],
            3, 'directory_entry', dir_start + 5)

    def test_bad_magic_first_segment(self):
        bad = self.folder / 'bad-magic.txs'
        bad.write_bytes(b'NOPE' + self.segment_bytes[0][4:])
        self.assertMergeFails(['merge', str(bad), *map(str, self.paths[1:]),
                               '-o', str(self.target)], 1, 'magic', 0)

    def test_seam_time_boundaries(self):
        a = self.folder / 'a.txs'
        a.write_bytes(reference([(-100, 1)]))
        bmax = self.folder / 'bmax.txs'
        bmax.write_bytes(reference([(MAX_TIME - 100, 2)]))
        bover = self.folder / 'bover.txs'
        bover.write_bytes(reference([(MAX_TIME, 3)]))
        bneg = self.folder / 'bneg.txs'
        bneg.write_bytes(reference([(-101, 4)]))
        ok = run_cli(['merge', str(a), str(bmax), '-o', str(self.folder / 'max.txs')])
        self.assertEqual(ok.returncode, 0, ok.stderr.decode())
        self.assertEqual((self.folder / 'max.txs').read_bytes(),
                         reference([(-100, 1), (MAX_TIME - 100, 2)]))
        for bad in (bover, bneg):
            result = run_cli(['merge', str(a), str(bad), '-o', str(self.target)])
            self.assertNotEqual(result.returncode, 0)
            self.assertRegex(result.stderr.decode(),
                             r'input=2/2 segment=2 category=time_difference offset=11')
            self.assertEqual(self.target.read_bytes(), self.old)

    def test_missing_and_directory_inputs(self):
        missing = self.folder / 'missing.txs'
        result = run_cli(['merge', str(missing), str(self.paths[1]),
                          '-o', str(self.target)])
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr.decode(),
                         r'input=1/2 segment=1 category=input_open offset=0')
        self.assertEqual(self.target.read_bytes(), self.old)
        adir = self.folder / 'input-dir'
        adir.mkdir()
        result = run_cli(['merge', str(adir), str(self.paths[1]),
                          '-o', str(self.target)])
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr.decode(),
                         r'input=1/2 segment=1 category=input_type offset=0')
        self.assertEqual(self.target.read_bytes(), self.old)

    def test_failure_without_existing_target_creates_none(self):
        fresh_target = self.folder / 'never-existed.txs'
        bad = self.folder / 'cut.txs'
        bad.write_bytes(self.segment_bytes[0][:-5])
        result = run_cli(['merge', str(bad), *map(str, self.paths[1:]),
                          '-o', str(fresh_target)])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(fresh_target.exists())


class MergePublicationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        rng = random.Random(31)
        self.segments = shift_to_seam([make_rows(rng, 260), make_rows(rng, 100)])
        self.paths = [write_segment(self.folder, f'seg{i}.txs', s)
                      for i, s in enumerate(self.segments)]
        self.expected = reference([r for s in self.segments for r in s])
        self.target = self.folder / 'target.txs'
        self.old = b'publish-old' * 10
        self.target.write_bytes(self.old)

    def tearDown(self):
        self._tmp.cleanup()

    def test_same_file_rejected_direct_and_hardlink(self):
        result = run_cli(['merge', *map(str, self.paths), '-o', str(self.paths[0])])
        self.assertEqual(result.returncode, 1)
        self.assertIn('same_file offset=0', result.stderr.decode())
        self.assertEqual(self.paths[0].read_bytes(),
                         reference(self.segments[0]))
        link = self.folder / 'hardlink.txs'
        os.link(self.paths[1], link)
        result = run_cli(['merge', str(self.paths[0]), str(link),
                          '-o', str(self.paths[1])])
        self.assertEqual(result.returncode, 1)
        self.assertIn('same_file offset=0', result.stderr.decode())
        self.assertEqual(self.paths[1].read_bytes(),
                         reference(self.segments[1]))
        self.assertEqual(self.target.read_bytes(), self.old)

    def test_symlink_target_rejected(self):
        link_target = self.folder / 'linked-target'
        link_target.write_bytes(b'x')
        sym = self.folder / 'target-link.txs'
        sym.symlink_to(link_target)
        result = run_cli(['merge', *map(str, self.paths), '-o', str(sym)])
        self.assertEqual(result.returncode, 1)
        self.assertIn('output_type offset=0', result.stderr.decode())
        self.assertEqual(link_target.read_bytes(), b'x')

    def test_exclusive_lock_contention(self):
        key = '.txs1-' + hashlib.sha256(os.fsencode(self.target.name)).hexdigest()
        lock_path = self.folder / (key + '.lock')
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
                     0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = run_cli(['merge', *map(str, self.paths), '-o', str(self.target)])
            self.assertEqual(result.returncode, 1)
            self.assertIn('output_locked offset=0', result.stderr.decode())
            self.assertEqual(self.target.read_bytes(), self.old)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_directory_sync_uncertainty_reported(self):
        original_fsync = os.fsync

        def sync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(5, 'directory sync failure')
            return original_fsync(fd)

        stderr = io.StringIO()
        with patch('os.fsync', side_effect=sync), patch('sys.stderr', stderr):
            code = cli.main(['merge', *map(str, self.paths), '-o', str(self.target)])
        self.assertEqual(code, 1)
        self.assertIn('publication_uncertain', stderr.getvalue())
        self.assertTrue(self.target.exists())
        checked = run_cli(['verify', str(self.target)])
        self.assertEqual(checked.returncode, 0, checked.stderr.decode())

    def test_sigkill_keeps_old_target_and_rerun_publishes(self):
        ready_r, ready_w = os.pipe()
        proceed_r, proceed_w = os.pipe()
        cmd = CLI + ['merge', *map(str, self.paths), '-o', str(self.target)]
        env = dict(os.environ, TXS_TEST_BARRIER_FDS=f'{ready_w},{proceed_r}')
        child = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                pass_fds=(ready_w, proceed_r),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertTrue(select.select([ready_r], [], [], 10)[0])
            self.assertEqual(os.read(ready_r, 1), b'!')
            competing = run_cli(['merge', *map(str, self.paths), '-o', str(self.target)])
            self.assertEqual(competing.returncode, 1)
            self.assertIn(b'output_locked', competing.stderr)
            self.assertEqual(self.target.read_bytes(), self.old)
            child.kill()
            out, err = child.communicate(timeout=10)
            self.assertEqual(child.returncode, -signal.SIGKILL, (out, err))
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=10)
            for fd in (ready_r, ready_w, proceed_r, proceed_w):
                os.close(fd)
        self.assertEqual(self.target.read_bytes(), self.old)
        rerun = run_cli(['merge', *map(str, self.paths), '-o', str(self.target)])
        self.assertEqual(rerun.returncode, 0, rerun.stderr.decode())
        self.assertEqual(self.target.read_bytes(), self.expected)
        verified = run_cli(['verify', str(self.target)])
        self.assertEqual(verified.returncode, 0, verified.stderr.decode())
        block = run_cli(['block', str(self.target), '1', '-o',
                         str(self.folder / 'b1.raw')])
        self.assertEqual(block.returncode, 0, block.stderr.decode())
        all_rows = [r for s in self.segments for r in s]
        self.assertEqual((self.folder / 'b1.raw').read_bytes(),
                         raw_bytes(all_rows[256:512]))

    def test_write_failure_preserves_old_target(self):
        old = self.target.read_bytes()

        def fail_write(file, data):
            raise OSError(28, 'No space left on device')

        stderr = io.StringIO()
        with patch.object(cli, 'write_all', side_effect=fail_write), \
                patch('sys.stderr', stderr):
            code = cli.main(['merge', *map(str, self.paths), '-o', str(self.target)])
        self.assertEqual(code, 1)
        self.assertTrue(stderr.getvalue())
        self.assertEqual(self.target.read_bytes(), old)
        self.assertEqual([p.name for p in self.folder.iterdir()
                         if p.name.endswith('.stage')], [])

    def test_corrected_input_rerun_after_clean_failure(self):
        bad = self.folder / 'seg0-bad.txs'
        good = self.paths[0]
        bad.write_bytes(good.read_bytes()[:-1])
        result = run_cli(['merge', str(bad), str(self.paths[1]), '-o', str(self.target)])
        self.assertEqual(result.returncode, 1)
        self.assertIn('truncated', result.stderr.decode())
        self.assertEqual(self.target.read_bytes(), self.old)
        corrected = self.folder / 'seg0-corrected.txs'
        corrected.write_bytes(good.read_bytes())
        rerun = run_cli(['merge', str(corrected), str(self.paths[1]),
                         '-o', str(self.target)])
        self.assertEqual(rerun.returncode, 0, rerun.stderr.decode())
        self.assertEqual(self.target.read_bytes(), self.expected)
        seam = run_cli(['block', str(self.target), '0', '-o',
                        str(self.folder / 'seam0.raw')])
        self.assertEqual(seam.returncode, 0, seam.stderr.decode())


class ReadBoundAndMemoryTests(unittest.TestCase):
    def test_every_source_read_is_at_most_64kib(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            rng = random.Random(77)
            segments = shift_to_seam([make_rows(rng, 3000), make_rows(rng, 1000)])
            paths = [write_segment(folder, f'seg{i}.txs', s)
                     for i, s in enumerate(segments)]
            sink = open(folder / 'out.txs', 'wb')
            max_read = 0
            real_open = builtins.open

            class SpyFile:
                def __init__(self, real):
                    self._real = real

                def read(self, size=-1):
                    nonlocal max_read
                    max_read = max(max_read, size)
                    return self._real.read(size)

                def fileno(self):
                    return self._real.fileno()

                def __enter__(self):
                    self._real.__enter__()
                    return self

                def __exit__(self, *exc):
                    return self._real.__exit__(*exc)

                def close(self):
                    return self._real.close()

            def spy_open(path, mode='r', *args, **kwargs):
                if 'b' in mode and 'r' in mode:
                    return SpyFile(real_open(path, mode, *args, **kwargs))
                return real_open(path, mode, *args, **kwargs)

            try:
                with patch.object(cli, 'open', side_effect=spy_open, create=True):
                    count = cli.merge_segments([str(p) for p in paths], sink)
                self.assertEqual(count, 4000)
            finally:
                sink.close()
            self.assertLessEqual(max_read, CHUNK)
            self.assertEqual(CHUNK, 65536)

    def test_no_full_record_stream_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            s1, s2, s3 = baseline_workload()
            paths = [write_segment(folder, f'w{i}.txs', rows)
                     for i, rows in enumerate((s1, s2, s3))]
            out = folder / 'mem.txs'
            tracemalloc.start()
            try:
                with open(out, 'wb') as sink:
                    count = cli.merge_segments([str(p) for p in paths], sink)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(count, COUNT * 3)
            # Bounded block/queue buffers only; retaining all 12,297 decoded
            # (time, word) tuples would show a much larger live footprint.
            self.assertLess(peak, 2_000_000, f'tracemalloc peak={peak}')


class MergeLimitTests(unittest.TestCase):
    """Cumulative v1 budgets apply to the merged stream, not per segment."""

    def test_raw_cap_is_cumulative_and_exact_cap_succeeds(self):
        rng = random.Random(41)
        segments = shift_to_seam([make_rows(rng, 2), make_rows(rng, 2)])  # 64 raw bytes
        with tempfile.TemporaryDirectory() as folder:
            paths = [write_segment(folder, f'l{i}.txs', rows)
                     for i, rows in enumerate(segments)]
            sink = io.BytesIO()
            with patch.object(Encoder, 'limit', 64):  # exactly four records
                count = cli.merge_segments([str(p) for p in paths], sink)
            self.assertEqual(count, 4)
            self.assertEqual(sink.getvalue(),
                             reference([r for s in segments for r in s]))

            five = shift_to_seam([make_rows(rng, 2), make_rows(rng, 3)])  # 80 bytes
            paths2 = [write_segment(folder, f'm{i}.txs', rows)
                      for i, rows in enumerate(five)]
            with patch.object(Encoder, 'limit', 64):
                with self.assertRaises(cli.MergeInputError) as caught:
                    cli.merge_segments([str(p) for p in paths2], io.BytesIO())
            error = caught.exception
            self.assertEqual(error.category, 'input_limit')
            self.assertEqual(error.input_index, 1)  # crosses while reading segment 2
            self.assertEqual(error.offset, 11)      # second segment first block payload

    def test_real_constants_match_v1_limits(self):
        self.assertEqual(MAX_BLOCKS, 4096)
        self.assertEqual(MAX_RECORDS, 1_048_576)
        self.assertEqual(MAX_RAW, 16 * 1024 ** 2)
        self.assertEqual(MAX_FILE, 20 * 1024 ** 2)
        self.assertEqual(MAX_RECORDS * RECORD.size, MAX_RAW)


class PeakMonitor(threading.Thread):
    """Sample the sum of logical sizes of new temp data files in a work dir."""

    def __init__(self, workdir, excluded):
        super().__init__(daemon=True)
        self.workdir = str(workdir)
        self.excluded = {Path(p).name for p in excluded}
        self.halt = False
        self.peak = 0

    def run(self):
        while not self.halt:
            total = 0
            try:
                with os.scandir(self.workdir) as entries:
                    for entry in entries:
                        try:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                        except OSError:
                            continue
                        if entry.name in self.excluded or entry.name.endswith('.lock'):
                            continue
                        try:
                            total += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            pass
                self.peak = max(self.peak, total)
            except FileNotFoundError:
                pass
            time.sleep(0.0005)


class MergeSpaceAcceptanceTests(unittest.TestCase):
    """Exact protocol: worker 0, seed 704921, 4099 x3, seams shifted to +1."""

    def build_normal_dir(self, root, tag):
        folder = Path(root) / tag
        folder.mkdir(parents=True, exist_ok=True)
        s1, s2, s3 = baseline_workload()
        paths = [write_segment(folder, f'seg{i}.txs', rows)
                 for i, rows in enumerate((s1, s2, s3))]
        return folder, paths, reference(s1 + s2 + s3)

    def build_bad_dir(self, root, tag):
        folder = Path(root) / tag
        folder.mkdir(parents=True, exist_ok=True)
        s1, s2, s3 = baseline_workload()
        p0 = write_segment(folder, 'seg0.txs', s1)
        p1 = write_segment(folder, 'seg1.txs', s2)
        p2 = folder / 'seg2.txs'
        p2.write_bytes(reference(s3)[:-1])  # last segment short one tail byte
        return folder, [p0, p1, p2]

    def run_monitored(self, folder, inputs, expect_rc):
        target = folder / 'target.txs'
        target.write_bytes(b'old-target' * 100)
        monitor = PeakMonitor(folder, list(inputs) + [target])
        monitor.start()
        try:
            result = run_cli(['merge', *map(str, inputs), '-o', str(target)])
        finally:
            monitor.halt = True
            monitor.join(timeout=2)
        self.assertEqual(result.returncode, expect_rc, result.stderr.decode())
        return result, monitor.peak, target

    def test_space_protocol_three_runs_each_variant(self):
        self.assertEqual(SEED, 704921)
        with tempfile.TemporaryDirectory(prefix='txs-merge-space-') as root:
            warm_dir, warm_paths, expected = self.build_normal_dir(root, 'warm')
            result, peak, target = self.run_monitored(warm_dir, warm_paths, 0)
            self.assertEqual(target.read_bytes(), expected)
            self.assertLessEqual(peak, SPACE_LIMIT)

            normal_peaks = []
            for i in range(3):
                folder, paths, expected = self.build_normal_dir(root, f'normal-{i}')
                result, peak, target = self.run_monitored(folder, paths, 0)
                normal_peaks.append(peak)
                self.assertEqual(target.stat().st_size, SPACE_LIMIT)
                self.assertEqual(target.read_bytes(), expected)
                self.assertEqual(result.stderr.decode(), '')
                verified = run_cli(['verify', str(target)])
                self.assertEqual(verified.returncode, 0, verified.stderr.decode())
                block = run_cli(['block', str(target), '48', '-o',
                                 str(folder / 'last-block.raw')])
                self.assertEqual(block.returncode, 0, block.stderr.decode())

            bad_peaks = []
            for i in range(3):
                folder, paths = self.build_bad_dir(root, f'bad-{i}')
                result, peak, target = self.run_monitored(folder, paths, 1)
                bad_peaks.append(peak)
                err = result.stderr.decode()
                self.assertRegex(err,
                                 r'input=3/3 segment=3 category=truncated offset=38306')
                self.assertEqual(target.read_bytes(), b'old-target' * 100)
                self.assertEqual([p for p in folder.iterdir() if p.name.endswith('.stage')],
                                 [])

            normal_max = max(normal_peaks)
            bad_max = max(bad_peaks)
            print(f'\nspace peaks normal={normal_peaks} max={normal_max}; '
                  f'bad={bad_peaks} max={bad_max}; limit={SPACE_LIMIT}')
            self.assertLessEqual(normal_max, SPACE_LIMIT)
            self.assertLessEqual(bad_max, SPACE_LIMIT)
            self.assertEqual(len(expected), SPACE_LIMIT)


if __name__ == '__main__':
    unittest.main(verbosity=2)
