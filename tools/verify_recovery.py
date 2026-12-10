#!/usr/bin/env python3
"""Offline space acceptance for ``timestamp_xor_series recover``.

Reproduces the acceptance scenario from the task with the repository offline
baseline seed 704921, worker 0, special bit-pattern input (4,099 records):

  1. generate the normal TXS1 with the real CLI encoder;
  2. flip the lowest bit of the first payload byte of zero-based block 3;
  3. set the tag byte of zero-based block 9 to zero;
  4. leave directory and tail untouched;
  5. warm up once, then run one recovery process per measured round in a fresh
     working directory (the acceptance environment is fixed at 2 CPU and
     2048 MiB; the current cgroup limits are recorded);
  6. at the pre-publication barrier instant sum the logical sizes of all newly
     added regular files under the work directory, including the pending
     recovery package staging tree, excluding the source and lock files;
  7. require the maximum of the three barrier sums to be <= 38,307 bytes;
  8. verify the exact record intervals/gaps and prove every fragment works with
     the existing ``verify``/``decode``/``block`` commands and is byte-identical
     to the corresponding original records (short tail, signed zero and NaN
     payloads included).

The final stdout line is one machine-readable JSON report.  Exit status is
nonzero when any acceptance condition fails.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parents[0]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS_DIR))

from timestamp_xor_series import RECORD  # noqa: E402
from verify_baseline import samples  # noqa: E402

SEED = 704921
WORKER = 0
PROFILE = 2  # 'special' index in verify_baseline.PROFILES
COUNT = 4099
CAP_BYTES = 38307
EXPECTED_FRAGMENTS = (
    {'index': 0, 'record_range': [0, 768], 'block_range': [0, 3]},
    {'index': 1, 'record_range': [1024, 2304], 'block_range': [4, 9]},
    {'index': 2, 'record_range': [2560, 4099], 'block_range': [10, 17]},
)
EXPECTED_GAPS = (
    {'block': 3, 'record_range': [768, 1024], 'category': 'crc'},
    {'block': 9, 'record_range': [2304, 2560], 'category': 'block_tag'},
)
PYTHON = sys.executable or '/usr/bin/python3'
CLI = [PYTHON, '-B', '-m', 'timestamp_xor_series']


def cgroup_limits():
    info = {}
    for field, filename in (('cpu_max', 'cpu.max'), ('memory_max_bytes', 'memory.max')):
        path = Path('/sys/fs/cgroup') / filename
        if path.is_file():
            value = path.read_text().strip()
            if field == 'memory_max_bytes' and value != 'max':
                try:
                    value = int(value)
                except ValueError:
                    pass
            info[field] = value
        else:
            info[field] = 'unknown'
    info['cpu_count'] = os.cpu_count()
    return info


def run_cli(args, cwd, timeout=180, env_extra=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    if env_extra:
        env.update(env_extra)
    return subprocess.run(CLI + args, cwd=str(cwd), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout)


def block_layout(txs):
    """Return [(offset, sealed_length, samples, first, last), ...]."""
    import struct
    size = len(txs)
    tail_offset = size - 25
    _, directory_start, directory_length, total = struct.unpack_from('<cQIQ', txs, tail_offset)
    count = struct.unpack_from('<I', txs, directory_start + 1)[0]
    layout = []
    for i in range(count):
        pos = 5 + i * 30
        offset, length, samples, first, last = struct.unpack_from(
            '<QIHqq', txs, directory_start + pos)
        layout.append((offset, length, samples, first, last))
    return layout, directory_start, tail_offset, total


def make_fixture(work):
    rows = list(samples(WORKER, PROFILE))
    assert len(rows) == COUNT
    raw = b''.join(RECORD.pack(time, word) for time, word in rows)
    raw_path = work / 'special.raw'
    raw_path.write_bytes(raw)
    good_path = work / 'special.txs'
    encoded = run_cli(['encode', str(raw_path), '-o', str(good_path)], ROOT)
    if encoded.returncode != 0:
        raise RuntimeError(f'baseline encode failed: {encoded.stderr.decode(errors="replace")}')
    good = bytearray(good_path.read_bytes())
    assert len(good) == CAP_BYTES, f'fixture container {len(good)} != {CAP_BYTES}'
    layout, _, _, total = block_layout(good)
    assert total == COUNT
    o3, l3, _, _, _ = layout[3]
    o9, l9, _, _, _ = layout[9]
    # Flip the lowest bit of block 3's first payload byte (payload starts after
    # the 7-byte B header) and zero block 9's tag byte.  Directory and tail are
    # never touched.
    good[o3 + 7] ^= 0x01
    good[o9] = 0x00
    damaged_path = work / 'damaged.txs'
    damaged_path.write_bytes(bytes(good))
    return damaged_path, raw, rows


def snapshot_bytes(root, source_identity):
    """Logical bytes of newly added regular data files, excluding source/locks."""
    total = 0
    files = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if (st.st_dev, st.st_ino) == source_identity:
                continue
            if name.endswith('.lock'):
                continue
            total += st.st_size
            files.append({'path': str(path.relative_to(root)), 'bytes': st.st_size})
    return total, sorted(files, key=lambda item: item['path'])


class PollingPeak(threading.Thread):
    def __init__(self, root, source_identity):
        super().__init__(daemon=True)
        self.root = root
        self.source_identity = source_identity
        self.peak = 0
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                total, _ = snapshot_bytes(self.root, self.source_identity)
                if total > self.peak:
                    self.peak = total
            except OSError:
                pass
            self._stop_event.wait(0.005)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)

    def note(self, total):
        if total > self.peak:
            self.peak = total


def read_rss_kib(pid):
    try:
        text = Path(f'/proc/{pid}/status').read_text()
        for line in text.splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def run_recover_barrier(round_dir, source, package):
    ready_r, ready_w = os.pipe()
    proceed_r, proceed_w = os.pipe()
    env = {'TXS_TEST_BARRIER_FDS': f'{ready_w},{proceed_r}'}
    env_full = dict(os.environ)
    env_full['PYTHONPATH'] = str(ROOT) + os.pathsep + env_full.get('PYTHONPATH', '')
    env_full.update(env)
    source_stat = os.stat(source)
    sampler = PollingPeak(round_dir, (source_stat.st_dev, source_stat.st_ino))
    sampler.start()
    child = subprocess.Popen(CLI + ['recover', str(source), '-o', str(package)],
                             cwd=str(round_dir), env=env_full,
                             pass_fds=(ready_w, proceed_r),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    os.close(ready_w)
    os.close(proceed_r)
    barrier_bytes = None
    barrier_files = None
    rss_at_barrier = None
    try:
        if not select.select([ready_r], [], [], 60)[0]:
            raise RuntimeError('recovery process did not reach the publication barrier')
        if os.read(ready_r, 1) != b'!':
            raise RuntimeError('bad barrier ready byte')
        # The child is parked at the exact pre-publication instant: measure now.
        barrier_bytes, barrier_files = snapshot_bytes(
            round_dir, (source_stat.st_dev, source_stat.st_ino))
        sampler.note(barrier_bytes)
        rss_at_barrier = read_rss_kib(child.pid)
        os.write(proceed_w, b'+')
        out, err = child.communicate(timeout=180)
        child.wait(timeout=10)
    finally:
        sampler.stop()
        os.close(ready_r)
        os.close(proceed_w)
    return {
        'returncode': child.returncode,
        'stdout': out.decode(errors='replace'),
        'stderr': err.decode(errors='replace'),
        'barrier_bytes': barrier_bytes,
        'barrier_files': barrier_files,
        'poll_peak_bytes': sampler.peak,
        'peak_rss_kib_at_barrier': rss_at_barrier,
    }


def validate_package(package, raw):
    manifest_path = package / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    fragments = manifest['fragments']
    gaps = manifest['gaps']
    assert [f['source_record_range'] for f in fragments] == [
        item['record_range'] for item in EXPECTED_FRAGMENTS], fragments
    assert [f['source_block_range'] for f in fragments] == [
        item['block_range'] for item in EXPECTED_FRAGMENTS], fragments
    assert [{'block': g['block'], 'source_record_range': g['source_record_range'],
             'category': g['category']} for g in gaps] == [
        {'block': g['block'], 'source_record_range': g['record_range'],
         'category': g['category']} for g in EXPECTED_GAPS], gaps
    for fragment in fragments:
        fragment_path = package / fragment['path']
        assert fragment_path.is_file(), fragment_path
        assert hashlib.sha256(fragment_path.read_bytes()).hexdigest() == fragment['sha256']
        verify = run_cli(['verify', str(fragment_path)], ROOT)
        assert verify.returncode == 0, verify.stderr.decode(errors='replace')
        decoded = package.parent / f"decoded-{fragment['index']}.raw"
        decode = run_cli(['decode', str(fragment_path), '-o', str(decoded)], ROOT)
        assert decode.returncode == 0, decode.stderr.decode(errors='replace')
        start, end = fragment['source_record_range']
        assert decoded.read_bytes() == raw[start * RECORD.size:end * RECORD.size], \
            f'fragment {fragment["index"]} records differ from source slice'
        block_a, block_b = fragment['source_block_range']
        for local_index, source_block in enumerate(range(block_a, block_b)):
            block_out = package.parent / 'block-check.raw'
            extracted = run_cli(['block', str(fragment_path), str(local_index),
                                 '-o', str(block_out)], ROOT)
            assert extracted.returncode == 0, extracted.stderr.decode(errors='replace')
            record_start = source_block * 256
            record_end = min(record_start + 256, COUNT)
            assert block_out.read_bytes() == raw[record_start * RECORD.size:
                                                 record_end * RECORD.size], \
                f'block {source_block} (local {local_index}) mismatch'
    # The short tail after the last gap lives in fragment 2, local block 6.
    tail_fragment = package / fragments[-1]['path']
    tail_out = package.parent / 'tail-check.raw'
    tail = run_cli(['block', str(tail_fragment), '6', '-o', str(tail_out)], ROOT)
    assert tail.returncode == 0, tail.stderr.decode(errors='replace')
    assert tail_out.read_bytes() == raw[4096 * RECORD.size:], 'short tail mismatch'
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--keep', action='store_true',
                        help='keep the temporary acceptance work directory')
    args = parser.parse_args(argv)

    started = time.monotonic()
    work = Path(tempfile.mkdtemp(prefix='txs-recovery-accept-'))
    report = {'kind': 'txs1-recovery-acceptance-v1', 'seed': SEED, 'worker': WORKER,
              'profile': 'special', 'record_count': COUNT, 'cap_bytes': CAP_BYTES,
              'environment': cgroup_limits(), 'work_dir': str(work), 'rounds': []}
    try:
        damaged, raw, _rows = make_fixture(work)

        warm_dir = work / 'warmup'
        warm_dir.mkdir()
        warm_source = warm_dir / 'source.txs'
        shutil.copyfile(damaged, warm_source)
        warm_package = warm_dir / 'package'
        warm = run_cli(['recover', str(warm_source), '-o', str(warm_package)], warm_dir)
        if warm.returncode != 0:
            raise RuntimeError(f'warmup recovery failed: {warm.stderr.decode(errors="replace")}')
        validate_package(warm_package, raw)

        max_barrier = 0
        max_poll = 0
        for round_index in range(1, args.rounds + 1):
            round_dir = work / f'round-{round_index}'
            round_dir.mkdir()
            source = round_dir / 'source.txs'
            shutil.copyfile(damaged, source)
            package = round_dir / 'package'
            measured = run_recover_barrier(round_dir, source, package)
            if measured['returncode'] != 0:
                raise RuntimeError(
                    f'round {round_index} recovery failed rc={measured["returncode"]}: '
                    f'{measured["stderr"]}')
            manifest = validate_package(package, raw)
            max_barrier = max(max_barrier, measured['barrier_bytes'])
            max_poll = max(max_poll, measured['poll_peak_bytes'])
            report['rounds'].append({
                'round': round_index,
                'barrier_bytes': measured['barrier_bytes'],
                'poll_peak_bytes': measured['poll_peak_bytes'],
                'barrier_files': measured['barrier_files'],
                'peak_rss_kib_at_barrier': measured['peak_rss_kib_at_barrier'],
                'returncode': measured['returncode'],
                'fragments': [f['source_record_range'] for f in manifest['fragments']],
                'gaps': [{'block': g['block'], 'category': g['category'],
                          'record_range': g['source_record_range']}
                         for g in manifest['gaps']],
            })
            print(f'round {round_index}: barrier_bytes={measured["barrier_bytes"]} '
                  f'poll_peak={measured["poll_peak_bytes"]} rss_hwm_kib='
                  f'{measured["peak_rss_kib_at_barrier"]}', file=sys.stderr, flush=True)

        report['max_barrier_bytes'] = max_barrier
        report['max_poll_peak_bytes'] = max_poll
        report['limit_ok'] = max_barrier <= CAP_BYTES
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        report['passed'] = bool(report['limit_ok'] and len(report['rounds']) == args.rounds)
        text = json.dumps(report, allow_nan=False, sort_keys=True)
        if args.report_dir is not None:
            args.report_dir.mkdir(parents=True, exist_ok=True)
            (args.report_dir / 'recovery-report.json').write_text(text + '\n', encoding='utf-8')
            (args.report_dir / 'recovery-report.sha256').write_text(
                hashlib.sha256(text.encode()).hexdigest() + '  recovery-report.json\n')
        print(text)
        return 0 if report['passed'] else 1
    except Exception as error:
        print(f'recovery acceptance FAILED: {type(error).__name__}: {error}',
              file=sys.stderr)
        report['passed'] = False
        report['error'] = f'{type(error).__name__}: {error}'
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return 1
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
