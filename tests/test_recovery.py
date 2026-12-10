"""Offline regression for the explicit TXS1 ``recover`` operation.

Covers the seed-704921 worker-0 special acceptance fixture (exact intervals,
gaps, categories and byte-identical fragments), the hard container-basis gate
with source-relative offsets, per-block salvage semantics, package publication
durability/concurrency (same file incl. hard links, symlinks, lock contention,
SIGKILL preservation and restart, directory-sync uncertainty and rerun), the
64 KiB read-request bound, and the standalone space acceptance tool.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from oracle import reference, segment  # noqa: E402
from timestamp_xor_series import (  # noqa: E402
    BLOCK, ENTRY, HEADER, MAGIC, RECORD, TAIL, U32, FormatError)
from timestamp_xor_series.__main__ import main  # noqa: E402
from timestamp_xor_series.recovery import build_recovery_package, recover as recover_api  # noqa: E402
from verify_baseline import samples as baseline_samples  # noqa: E402

CLI = [sys.executable or 'python3', '-B', '-m', 'timestamp_xor_series']
CLI_ENV = dict(os.environ, PYTHONPATH=str(ROOT))
CAP_BYTES = 38307
SEED_FIXTURE_SIZE = 38307


def raw_rows(rows):
    return b''.join(RECORD.pack(*row) for row in rows)


def special_rows():
    rows = list(baseline_samples(0, 2))
    assert len(rows) == 4099
    return rows


def split_blocks(data):
    """Return parsed block segments of a reference/encoder TXS1 container."""
    tail_offset = len(data) - TAIL.size - 4
    _, directory_start, directory_length, total = TAIL.unpack_from(data, tail_offset)
    count = U32.unpack_from(data, directory_start + 1)[0]
    blocks = []
    for i in range(count):
        pos = 5 + i * ENTRY.size
        offset, length, samples, first, last = ENTRY.unpack_from(data, directory_start + pos)
        blocks.append({'index': i, 'offset': offset, 'length': length,
                       'samples': samples, 'first': first, 'last': last,
                       'segment': bytes(data[offset:offset + length])})
    return blocks, directory_start, tail_offset, total


def build_container(block_specs):
    """Assemble a TXS1 from (segment_bytes, samples, first, last) block specs."""
    out = bytearray(MAGIC)
    entries = []
    for block_segment, samples, first, last in block_specs:
        offset = len(out)
        entries.append(ENTRY.pack(offset, len(block_segment), samples, first, last))
        out += block_segment
    directory = segment(b'D' + U32.pack(len(block_specs)) + b''.join(entries))
    directory_start = len(out)
    out += directory
    total = sum(samples for _, samples, _, _ in block_specs)
    out += segment(TAIL.pack(b'E', directory_start, len(directory), total))
    return bytes(out)


def corrupt_payload_lsb(segment, payload_byte=0):
    mutated = bytearray(segment)
    mutated[HEADER.size + payload_byte] ^= 0x01
    return bytes(mutated)


def corrupt_tag(segment):
    mutated = bytearray(segment)
    mutated[0] = 0
    return bytes(mutated)


def malformed_sealed_block(bits, count=2, padding=0, first=0):
    """A sealed B segment whose bitstream is invalid but whose CRC is correct."""
    payload = first.to_bytes(8, 'big') + bytes(8)
    payload += (int(bits, 2) << (-len(bits) % 8) | padding).to_bytes(
        (len(bits) + 7) // 8, 'big')
    return segment(HEADER.pack(b'B', count, 128 + len(bits)) + payload)


def make_acceptance_file(folder):
    """Build the exact seed-704921 worker-0 damaged fixture in folder."""
    rows = special_rows()
    good = reference(rows)
    assert len(good) == SEED_FIXTURE_SIZE, len(good)
    blocks, _, _, total = split_blocks(good)
    assert total == 4099 and len(blocks) == 17
    specs = []
    for block in blocks:
        seg = block['segment']
        if block['index'] == 3:
            seg = corrupt_payload_lsb(seg)
        elif block['index'] == 9:
            seg = corrupt_tag(seg)
        specs.append((seg, block['samples'], block['first'], block['last']))
    damaged = build_container(specs)
    # The in-place mutation of the original container is byte-identical because
    # segment lengths and all directory/tail fields are unchanged.
    original = bytearray(good)
    original[blocks[3]['offset'] + HEADER.size] ^= 1
    original[blocks[9]['offset']] = 0
    assert damaged == bytes(original)
    path = Path(folder) / 'damaged.txs'
    path.write_bytes(damaged)
    return path, rows, blocks


def run_main(argv):
    stderr = io.StringIO()
    stdout = io.StringIO()
    with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
        code = main(argv)
    return code, stderr.getvalue(), stdout.getvalue()


def run_cli(args, cwd=ROOT, timeout=120):
    return subprocess.run(CLI + args, cwd=str(cwd), env=CLI_ENV,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def package_file_bytes(package):
    total = 0
    for path in Path(package).rglob('*'):
        if path.is_file():
            total += path.stat().st_size
    return total


class AcceptanceFixtureTests(unittest.TestCase):
    def test_seed_704921_exact_intervals_gaps_and_bytes(self):
        with tempfile.TemporaryDirectory(prefix='rx-accept-') as folder:
            folder = Path(folder)
            source, rows, blocks = make_acceptance_file(folder)
            package = folder / 'package'
            code, err, out = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 0, err)
            self.assertIn('recover fragments=3 gaps=2 records=3587', out)

            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(manifest['format'], 'txs1-recovery-package')
            self.assertEqual(manifest['manifest_version'], 1)
            self.assertEqual([f['source_record_range'] for f in manifest['fragments']],
                             [[0, 768], [1024, 2304], [2560, 4099]])
            self.assertEqual([f['source_block_range'] for f in manifest['fragments']],
                             [[0, 3], [4, 9], [10, 17]])
            self.assertEqual(
                [g['source_record_range'] for g in manifest['gaps']],
                [[768, 1024], [2304, 2560]])
            self.assertEqual([g['block'] for g in manifest['gaps']], [3, 9])
            self.assertEqual([g['category'] for g in manifest['gaps']],
                             ['crc', 'block_tag'])
            self.assertEqual(manifest['gaps'][0]['offset'],
                             blocks[3]['offset'] + blocks[3]['length'] - 4)
            self.assertEqual(manifest['gaps'][0]['offset'], 9399)
            self.assertEqual(manifest['gaps'][1]['offset'], blocks[9]['offset'])
            self.assertEqual(manifest['gaps'][1]['offset'], 21210)
            self.assertEqual(manifest['summary'], {
                'block_count': 17, 'record_count': 4099, 'fragment_count': 3,
                'recovered_block_count': 15, 'recovered_record_count': 3587,
                'gap_block_count': 2, 'gap_record_count': 512})

            # The published package's total logical file bytes stay under the
            # acceptance cap (the barrier staging tree has identical content).
            self.assertLessEqual(package_file_bytes(package), CAP_BYTES)

            expected_raw = raw_rows(rows)
            for fragment in manifest['fragments']:
                fragment_path = package / fragment['path']
                self.assertTrue(fragment_path.is_file())
                self.assertEqual(hashlib.sha256(fragment_path.read_bytes()).hexdigest(),
                                 fragment['sha256'])
                verified = run_cli(['verify', str(fragment_path)])
                self.assertEqual(verified.returncode, 0, verified.stderr.decode())
                decoded_path = folder / f"decoded-{fragment['index']}.raw"
                decoded = run_cli(['decode', str(fragment_path), '-o', str(decoded_path)])
                self.assertEqual(decoded.returncode, 0, decoded.stderr.decode())
                start, end = fragment['source_record_range']
                self.assertEqual(decoded_path.read_bytes(),
                                 expected_raw[start * 16:end * 16])
                block_a, block_b = fragment['source_block_range']
                for local_index, source_block in enumerate(range(block_a, block_b)):
                    block_out = folder / 'block.bin'
                    extracted = run_cli(
                        ['block', str(fragment_path), str(local_index), '-o', str(block_out)])
                    self.assertEqual(extracted.returncode, 0, extracted.stderr.decode())
                    record_start = source_block * BLOCK
                    record_end = min(record_start + BLOCK, 4099)
                    self.assertEqual(
                        block_out.read_bytes(),
                        expected_raw[record_start * 16:record_end * 16],
                        f'block {source_block} mismatch')

            # The short 3-record tail after the last gap, with +0/-0 and the
            # distinct NaN payloads from the special profile, is recoverable.
            tail_fragment = package / manifest['fragments'][-1]['path']
            tail_out = folder / 'tail.bin'
            tail = run_cli(['block', str(tail_fragment), '6', '-o', str(tail_out)])
            self.assertEqual(tail.returncode, 0, tail.stderr.decode())
            self.assertEqual(tail_out.read_bytes(), expected_raw[4096 * 16:])
            tail_rows = [RECORD.unpack(tail_out.read_bytes()[i:i + 16])
                         for i in range(0, 48, 16)]
            self.assertEqual([word for _, word in tail_rows],
                             [rows[4096][1], rows[4097][1], rows[4098][1]])

    def test_acceptance_space_tool(self):
        report_dir = Path(tempfile.mkdtemp(prefix='rx-tool-report-'))
        try:
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'tools' / 'verify_recovery.py'),
                 '--report-dir', str(report_dir)],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stderr[-4000:])
            report = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertTrue(report['passed'], report)
            self.assertEqual(report['rounds'].__len__(), 3)
            self.assertLessEqual(report['max_barrier_bytes'], CAP_BYTES)
            self.assertEqual(report['max_barrier_bytes'],
                             max(r['barrier_bytes'] for r in report['rounds']))
            for round_report in report['rounds']:
                self.assertLess(round_report['peak_rss_kib_at_barrier'], 2048 * 1024)
                self.assertEqual(round_report['fragments'],
                                 [[0, 768], [1024, 2304], [2560, 4099]])
            self.assertTrue((report_dir / 'recovery-report.json').is_file())
        finally:
            shutil.rmtree(report_dir, ignore_errors=True)


class RecoverySemanticsTests(unittest.TestCase):
    def test_empty_legal_file_produces_empty_manifest(self):
        with tempfile.TemporaryDirectory(prefix='rx-empty-') as folder:
            folder = Path(folder)
            source = folder / 'empty.txs'
            source.write_bytes(reference([]))
            package = folder / 'pkg'
            code, err, out = run_main(['recovery', str(source), '-o', str(package)])
            self.assertEqual(code, 0, err)
            self.assertIn('recover fragments=0 gaps=0 records=0', out)
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(manifest['fragments'], [])
            self.assertEqual(manifest['gaps'], [])
            self.assertEqual(manifest['summary']['record_count'], 0)
            self.assertEqual(list((package / 'fragments').glob('*.txs1')), [])
            # The package still opens as a directory with a valid manifest.
            self.assertTrue((package / 'manifest.json').is_file())

    def test_high_level_recover_api(self):
        with tempfile.TemporaryDirectory(prefix='rx-api-') as folder:
            folder = Path(folder)
            source = folder / 'empty.txs'
            source.write_bytes(reference([]))
            package = folder / 'pkg'
            manifest = recover_api(str(source), str(package))
            self.assertEqual(manifest['summary']['fragment_count'], 0)
            self.assertTrue((package / 'manifest.json').is_file())

    def test_all_blocks_corrupt_yields_gaps_only_package(self):
        with tempfile.TemporaryDirectory(prefix='rx-allbad-') as folder:
            folder = Path(folder)
            rows = [(i, (0x9e3779b97f4a7c15 ^ (i * 0x9e3779b9)) & 0xffffffffffffffff)
                    for i in range(300)]
            good = reference(rows)
            blocks, _, _, _ = split_blocks(good)
            specs = [(corrupt_payload_lsb(b['segment']), b['samples'],
                      b['first'], b['last']) for b in blocks]
            source = folder / 'allbad.txs'
            source.write_bytes(build_container(specs))
            package = folder / 'pkg'
            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 0, err)
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(manifest['fragments'], [])
            self.assertEqual([g['block'] for g in manifest['gaps']], [0, 1])
            self.assertEqual([g['source_record_range'] for g in manifest['gaps']],
                             [[0, 256], [256, 300]])
            self.assertTrue(all(g['category'] == 'crc' for g in manifest['gaps']))
            self.assertEqual(list((package / 'fragments').glob('*')), [])

    def test_adjacent_failed_blocks_split_runs(self):
        with tempfile.TemporaryDirectory(prefix='rx-adj-') as folder:
            folder = Path(folder)
            rows = [(i * 3, 0x123456789abcdef0 ^ i) for i in range(600)]
            good = reference(rows)
            blocks, _, _, _ = split_blocks(good)
            specs = []
            for block in blocks:
                seg = block['segment']
                if block['index'] in (1, 2):
                    seg = corrupt_payload_lsb(seg)
                specs.append((seg, block['samples'], block['first'], block['last']))
            source = folder / 'adj.txs'
            source.write_bytes(build_container(specs))
            package = folder / 'pkg'
            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 0, err)
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(len(manifest['fragments']), 1)
            self.assertEqual(manifest['fragments'][0]['source_record_range'], [0, 256])
            self.assertEqual([g['block'] for g in manifest['gaps']], [1, 2])
            self.assertEqual([g['source_record_range'] for g in manifest['gaps']],
                             [[256, 512], [512, 600]])
            fragment = package / manifest['fragments'][0]['path']
            decoded = folder / 'f0.raw'
            result = run_cli(['decode', str(fragment), '-o', str(decoded)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(decoded.read_bytes(), raw_rows(rows[:256]))

    def test_valid_crc_bitstream_failure_is_a_gap(self):
        with tempfile.TemporaryDirectory(prefix='rx-bits-') as folder:
            folder = Path(folder)
            good_rows = [(i, 0x0101010101010101 * (i + 1) & 0xffffffffffffffff)
                         for i in range(256)]
            good_segment = split_blocks(reference(good_rows))[0][0]['segment']
            # count=2 stream that reaches a value reuse with no installed window.
            bad_segment = malformed_sealed_block('0' * 62 + '1' + '10')
            specs = [(good_segment, 256, good_rows[0][0], good_rows[-1][0]),
                     (bad_segment, 2, 1000, 1001)]
            source = folder / 'bits.txs'
            source.write_bytes(build_container(specs))
            package = folder / 'pkg'
            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 0, err)
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(len(manifest['fragments']), 1)
            self.assertEqual(manifest['fragments'][0]['source_record_range'], [0, 256])
            self.assertEqual(len(manifest['gaps']), 1)
            gap = manifest['gaps'][0]
            self.assertEqual(gap['block'], 1)
            self.assertEqual(gap['source_record_range'], [256, 258])
            self.assertEqual(gap['category'], 'undefined_window')
            fragment = package / manifest['fragments'][0]['path']
            result = run_cli(['verify', str(fragment)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_read_requests_never_exceed_64kib_and_memory_is_streaming(self):
        with tempfile.TemporaryDirectory(prefix='rx-chunk-') as folder:
            folder = Path(folder)
            source_path, rows, _ = make_acceptance_file(folder)
            staging = folder / 'staging'
            staging.mkdir()

            class CheckedSource:
                def __init__(self):
                    self.file = open(source_path, 'rb', buffering=0)
                    self.max_read = 0

                def seek(self, offset, whence=0):
                    return self.file.seek(offset, whence)

                def read(self, size=-1):
                    if size is not None and size >= 0:
                        self.max_read = max(self.max_read, size)
                        if size > 65536:
                            raise AssertionError(f'read request too large: {size}')
                    return self.file.read(size)

                def close(self):
                    self.file.close()

            checked = CheckedSource()
            try:
                manifest = build_recovery_package(checked, str(staging), str(source_path))
            finally:
                checked.close()
            self.assertEqual(checked.max_read, 65536)
            self.assertEqual(len(manifest['fragments']), 3)
            # The package built directly into staging is complete and valid.
            self.assertTrue((staging / 'manifest.json').is_file())


class StructuralBasisTests(unittest.TestCase):
    def _expect_failure(self, folder, name, data, expected_category, expected_offset):
        source = folder / name
        source.write_bytes(data)
        package = folder / 'pkg'
        code, err, _ = run_main(['recover', str(source), '-o', str(package)])
        self.assertEqual(code, 1, f'expected failure for {name}, got success')
        self.assertIn(f'{expected_category} offset={expected_offset}', err,
                      f'{name}: {err}')
        self.assertFalse(package.exists(), f'{name} must not publish a package')
        return source

    def test_each_basis_violation_aborts_with_category_and_offset(self):
        with tempfile.TemporaryDirectory(prefix='rx-struct-') as tmp:
            folder = Path(tmp)
            rows = [(0, 0), (1, 1), (2, 0)]
            good = reference(rows)
            blocks, directory_start, tail_offset, total = split_blocks(good)
            tail_end = tail_offset + TAIL.size + 4

            # Bad magic -> first mismatching byte offset 0.
            bad_magic = b'XXXX' + good[4:]
            self._expect_failure(folder, 'magic.txs', bad_magic, 'magic', 0)

            # Extra bytes after the tail CRC.
            self._expect_failure(folder, 'trailing.txs', good + b'X',
                                 'trailing_bytes', len(good))

            # Truncated before the minimum legal container.
            self._expect_failure(folder, 'truncated.txs', good[:20], 'truncated', 20)

            # Corrupt tail CRC.
            bad_tail_crc = bytearray(good)
            bad_tail_crc[-1] ^= 0xff
            self._expect_failure(folder, 'tailcrc.txs', bytes(bad_tail_crc),
                                 'crc', len(good) - 4)

            # Tail total count contradicts the directory sum (tail re-sealed).
            _, dstart, dlen, _ = TAIL.unpack_from(good, tail_offset)
            new_tail = segment(TAIL.pack(b'E', dstart, dlen, total + 1))
            bad_count_tail = good[:tail_offset] + new_tail
            self._expect_failure(folder, 'tailcount.txs', bad_count_tail,
                                 'tail_count', tail_offset + 13)

            # Tail points the directory at the wrong start/length relationship.
            wrong_tail = segment(TAIL.pack(b'E', dstart + 1, dlen, total))
            self._expect_failure(folder, 'taildir.txs', good[:tail_offset] + wrong_tail,
                                 'tail_directory', tail_offset + 9)

            # Corrupt a directory body byte (CRC then fails).
            bad_dir_crc = bytearray(good)
            bad_dir_crc[directory_start + 6] ^= 0x01
            self._expect_failure(folder, 'dircrc.txs', bytes(bad_dir_crc),
                                 'crc', directory_start + dlen - 4)

            # Directory entry count field disagrees with the sealed length.
            bad_dir_count = bytearray(good)
            bad_dir_count[directory_start + 1:directory_start + 5] = U32.pack(4)
            self._expect_failure(folder, 'dircount.txs', bytes(bad_dir_count),
                                 'directory_count', directory_start + 1)

            # Directory claims > 4096 blocks with a consistent minimal segment.
            huge_directory = segment(b'D' + U32.pack(4097))
            huge_tail = segment(TAIL.pack(b'E', 4, len(huge_directory), 0))
            huge = MAGIC + huge_directory + huge_tail
            self.assertEqual(len(huge_directory), 9)
            self._expect_failure(folder, 'limit-blocks.txs', huge,
                                 'directory_limit', 5)

            # Tail total over the 1,048,576-record / 16 MiB budget.
            empty_directory = segment(b'D' + U32.pack(0))
            over_total = 1048577
            over_tail = segment(TAIL.pack(b'E', 4, len(empty_directory), over_total))
            over_budget = MAGIC + empty_directory + over_tail
            over_tail_offset = len(over_budget) - TAIL.size - 4
            self._expect_failure(folder, 'limit-records.txs', over_budget,
                                 'output_limit', over_tail_offset + 13)

            # Container over the 20 MiB cap (sparse file, no disk use).
            big = folder / 'limit-file.txs'
            with open(big, 'wb') as handle:
                handle.truncate(20 * 1024 ** 2 + 1)
            package = folder / 'pkg-big'
            code, err, _ = run_main(['recover', str(big), '-o', str(package)])
            self.assertEqual(code, 1)
            self.assertIn('input_limit offset=20971520', err)
            self.assertFalse(package.exists())

    def test_range_pointing_into_adjacent_block_is_hard_error(self):
        with tempfile.TemporaryDirectory(prefix='rx-coverage-') as tmp:
            folder = Path(tmp)
            rows = [(i, i & 0xffffffffffffffff) for i in range(300)]
            good = reference(rows)
            blocks, directory_start, tail_offset, _ = split_blocks(good)
            dlen = TAIL.unpack_from(good, tail_offset)[2]
            # Patch entry 1's offset one byte into its own declared range and
            # re-seal the directory (CRC is correct, coverage is broken).
            pos1 = 5 + 1 * ENTRY.size
            entry_blobs = []
            for i, block in enumerate(blocks):
                off, length, samples, first, last = ENTRY.unpack(
                    ENTRY.pack(block['offset'], block['length'], block['samples'],
                               block['first'], block['last']))
                if i == 1:
                    off += 1
                entry_blobs.append(ENTRY.pack(off, length, samples, first, last))
            new_directory = segment(b'D' + U32.pack(len(blocks)) + b''.join(entry_blobs))
            new_tail = segment(TAIL.pack(b'E', directory_start, len(new_directory),
                                         sum(b['samples'] for b in blocks)))
            mutated = good[:directory_start] + new_directory + new_tail
            source = folder / 'mispoint.txs'
            source.write_bytes(mutated)
            package = folder / 'pkg'
            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 1, err)
            self.assertIn(
                f'directory_entry offset={directory_start + pos1}', err)
            self.assertFalse(package.exists())

    def test_final_coverage_gap_is_directory_coverage_error(self):
        with tempfile.TemporaryDirectory(prefix='rx-cover2-') as tmp:
            folder = Path(tmp)
            rows = [(i, 0) for i in range(300)]
            good = reference(rows)
            blocks, directory_start, _, _ = split_blocks(good)
            entry_blobs = []
            for i, block in enumerate(blocks):
                length = block['length'] + (10 if i == len(blocks) - 1 else 0)
                entry_blobs.append(ENTRY.pack(block['offset'], length, block['samples'],
                                              block['first'], block['last']))
            new_directory = segment(b'D' + U32.pack(len(blocks)) + b''.join(entry_blobs))
            new_tail = segment(TAIL.pack(b'E', directory_start, len(new_directory),
                                         sum(b['samples'] for b in blocks)))
            mutated = good[:directory_start] + new_directory + new_tail
            source = folder / 'covergap.txs'
            source.write_bytes(mutated)
            package = folder / 'pkg'
            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 1, err)
            self.assertIn(f'directory_coverage offset={directory_start}', err)


class PublicationTests(unittest.TestCase):
    def _small_damaged(self, folder):
        rows = [(i, (i * 2654435761) & 0xffffffffffffffff) for i in range(300)]
        good = reference(rows)
        blocks, _, _, _ = split_blocks(good)
        specs = []
        for block in blocks:
            seg = corrupt_payload_lsb(block['segment']) if block['index'] == 1 \
                else block['segment']
            specs.append((seg, block['samples'], block['first'], block['last']))
        source = folder / 'source.txs'
        source.write_bytes(build_container(specs))
        return source, rows

    def test_same_file_hardlink_symlink_and_file_target_rejected(self):
        with tempfile.TemporaryDirectory(prefix='rx-identity-') as tmp:
            folder = Path(tmp)
            source, _ = self._small_damaged(folder)

            code, err, _ = run_main(['recover', str(source), '-o', str(source)])
            self.assertEqual(code, 1)
            self.assertIn('same_file offset=0', err)

            hardlink = folder / 'hardlink.txs'
            os.link(source, hardlink)
            code, err, _ = run_main(['recover', str(source), '-o', str(hardlink)])
            self.assertEqual(code, 1)
            self.assertIn('same_file offset=0', err)
            self.assertEqual(hardlink.read_bytes(), source.read_bytes())

            unrelated_file = folder / 'old-file'
            unrelated_file.write_bytes(b'old target bytes')
            code, err, _ = run_main(['recover', str(source), '-o', str(unrelated_file)])
            self.assertEqual(code, 1)
            self.assertIn('output_type offset=0', err)
            self.assertEqual(unrelated_file.read_bytes(), b'old target bytes')

            real_dir = folder / 'real-dir'
            real_dir.mkdir()
            symlink = folder / 'symlink-pkg'
            symlink.symlink_to(real_dir)
            code, err, _ = run_main(['recover', str(source), '-o', str(symlink)])
            self.assertEqual(code, 1)
            self.assertIn('output_type offset=0', err)
            self.assertTrue(real_dir.is_dir())

    def test_existing_package_preserved_on_structural_failure(self):
        with tempfile.TemporaryDirectory(prefix='rx-preserve-') as tmp:
            folder = Path(tmp)
            source = folder / 'broken.txs'
            source.write_bytes(reference([(0, 0), (1, 1)]) + b'EXTRA')
            package = folder / 'pkg'
            package.mkdir()
            marker = package / 'marker.txt'
            marker.write_bytes(b'old-package-marker')
            old_fragment = package / 'old-fragment.txs1'
            old_fragment.write_bytes(b'not a real fragment but must survive')

            code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 1)
            self.assertIn('trailing_bytes offset=', err)
            self.assertEqual(marker.read_bytes(), b'old-package-marker')
            self.assertEqual(old_fragment.read_bytes(),
                             b'not a real fragment but must survive')
            self.assertFalse((package / 'manifest.json').exists())
            leftovers = [p.name for p in folder.iterdir()
                         if '.recovery-stage' in p.name or '.recovery-old' in p.name]
            self.assertEqual(leftovers, [])

    def test_build_failure_preserves_existing_package(self):
        with tempfile.TemporaryDirectory(prefix='rx-buildfail-') as tmp:
            folder = Path(tmp)
            source, _ = self._small_damaged(folder)
            package = folder / 'pkg'
            package.mkdir()
            marker = package / 'marker.txt'
            marker.write_bytes(b'keep-me')
            with patch('timestamp_xor_series.__main__.build_recovery_package',
                       side_effect=FormatError('simulated_build', 7)):
                code, err, _ = run_main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 1)
            self.assertIn('simulated_build offset=7', err)
            self.assertEqual(marker.read_bytes(), b'keep-me')
            leftovers = [p.name for p in folder.iterdir() if '.recovery-stage' in p.name]
            self.assertEqual(leftovers, [])

    def _start_barrier_recover(self, source, package):
        ready_r, ready_w = os.pipe()
        proceed_r, proceed_w = os.pipe()
        env = dict(CLI_ENV)
        env['TXS_TEST_BARRIER_FDS'] = f'{ready_w},{proceed_r}'
        child = subprocess.Popen(
            CLI + ['recover', str(source), '-o', str(package)],
            cwd=str(ROOT), env=env, pass_fds=(ready_w, proceed_r),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        os.close(ready_w)
        os.close(proceed_r)
        return child, ready_r, proceed_w

    def test_lock_contention_sigkill_preservation_and_rerun(self):
        with tempfile.TemporaryDirectory(prefix='rx-crash-') as tmp:
            folder = Path(tmp)
            source, rows, blocks = make_acceptance_file(folder)
            package = folder / 'pkg'
            package.mkdir()
            marker = package / 'marker.txt'
            marker.write_bytes(b'OLD-PACKAGE')
            key = hashlib.sha256(b'pkg').hexdigest()
            staging_name = f'.txs1-{key}.recovery-stage'

            child, ready_r, proceed_w = self._start_barrier_recover(source, package)
            try:
                self.assertTrue(select.select([ready_r], [], [], 30)[0])
                self.assertEqual(os.read(ready_r, 1), b'!')

                competing = run_cli(['recover', str(source), '-o', str(package)])
                self.assertEqual(competing.returncode, 1)
                self.assertIn(b'output_locked', competing.stderr)
                self.assertEqual(marker.read_bytes(), b'OLD-PACKAGE')

                staging = folder / staging_name
                self.assertTrue(staging.is_dir(), 'staging tree should exist at barrier')
                self.assertTrue((staging / 'manifest.json').is_file())
                self.assertTrue((staging / 'fragments' / 'fragment-002.txs1').is_file())

                child.kill()
                out, err = child.communicate(timeout=30)
                self.assertEqual(child.returncode, -signal.SIGKILL, (out, err))
            finally:
                try:
                    child.kill()
                    child.communicate(timeout=10)
                except Exception:
                    pass
                os.close(ready_r)
                os.close(proceed_w)

            # The old package is untouched after the pre-replacement kill.
            self.assertEqual(marker.read_bytes(), b'OLD-PACKAGE')
            self.assertTrue((folder / staging_name).is_dir())
            lock = folder / f'.txs1-{key}.lock'
            self.assertTrue(lock.is_file())

            # Rerun reclaims the stale staging, publishes a complete new package
            # and decodes the short tail after the last gap.
            restarted = run_cli(['recover', str(source), '-o', str(package)], timeout=180)
            self.assertEqual(restarted.returncode, 0, restarted.stderr.decode())
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual([f['source_record_range'] for f in manifest['fragments']],
                             [[0, 768], [1024, 2304], [2560, 4099]])
            self.assertFalse(marker.exists())
            self.assertFalse((folder / staging_name).exists())
            self.assertFalse(list(folder.glob('*.recovery-old')))
            tail = folder / 'restart-tail.bin'
            tail_cmd = run_cli(['block', str(package / 'fragments' / 'fragment-002.txs1'),
                                '6', '-o', str(tail)])
            self.assertEqual(tail_cmd.returncode, 0, tail_cmd.stderr.decode())
            expected_raw = raw_rows(rows)
            self.assertEqual(tail.read_bytes(), expected_raw[4096 * 16:])

    def test_rerun_replaces_existing_complete_package(self):
        with tempfile.TemporaryDirectory(prefix='rx-rerun-') as tmp:
            folder = Path(tmp)
            source, rows = self._small_damaged(folder)
            package = folder / 'pkg'
            first = run_cli(['recover', str(source), '-o', str(package)])
            self.assertEqual(first.returncode, 0, first.stderr.decode())
            first_manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(first_manifest['fragments'][0]['source_record_range'], [0, 256])

            second = run_cli(['recover', str(source), '-o', str(package)])
            self.assertEqual(second.returncode, 0, second.stderr.decode())
            second_manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(second_manifest['fragments'], first_manifest['fragments'])
            self.assertEqual(second_manifest['gaps'], first_manifest['gaps'])
            self.assertEqual(list(folder.glob('*.recovery-stage')), [])
            self.assertEqual(list(folder.glob('*.recovery-old')), [])
            fragment = package / second_manifest['fragments'][0]['path']
            decoded = folder / 'rerun.raw'
            result = run_cli(['decode', str(fragment), '-o', str(decoded)])
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(decoded.read_bytes(), raw_rows(rows[:256]))

    def test_directory_sync_uncertainty_is_reported_and_rerun_heals(self):
        with tempfile.TemporaryDirectory(prefix='rx-uncertain-') as tmp:
            folder = Path(tmp)
            source, _ = self._small_damaged(folder)
            package = folder / 'pkg'
            real_fsync = os.fsync

            def sync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(5, 'directory sync failure')
                return real_fsync(fd)

            stderr = io.StringIO()
            with patch('os.fsync', side_effect=sync), \
                    contextlib.redirect_stderr(stderr):
                code = main(['recover', str(source), '-o', str(package)])
            self.assertEqual(code, 1)
            self.assertIn('publication_uncertain offset=0', stderr.getvalue())
            # The rename committed before the directory sync failure: the new
            # package is present and structurally complete.
            manifest = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(len(manifest['fragments']), 1)
            self.assertTrue((package / manifest['fragments'][0]['path']).is_file())

            healed = run_cli(['recover', str(source), '-o', str(package)])
            self.assertEqual(healed.returncode, 0, healed.stderr.decode())
            manifest2 = json.loads((package / 'manifest.json').read_text())
            self.assertEqual(manifest2['summary']['fragment_count'], 1)
            verify = run_cli(['verify', str(package / manifest2['fragments'][0]['path'])])
            self.assertEqual(verify.returncode, 0, verify.stderr.decode())


if __name__ == '__main__':
    unittest.main(verbosity=2)
