#!/usr/bin/env python3
"""Offline acceptance for ordered TXS1 segment merging.

Implements the task's space protocol against the repository baseline worker 0
sample (seed 704921, smooth/bursts/special, 4099 records each, later segments
shifted so each first timestamp is exactly one unit past the previous end):

  * one warmup merge;
  * three measured runs on normal inputs in fresh work directories;
  * three measured runs where the last segment is one tail byte short;
  * peak sum of logical bytes of newly created temp data files (inputs, the old
    target and empty lock files excluded), taking the max of each trio;
  * both peaks must be <= 111,704 bytes;
  * the normal archive must be byte-identical to one encode of the concatenated
    records and pass the existing verify/block entry points.

The merge is always a single subprocess (one merge process at a time).  Optional
``--full-limits`` additionally exercises the 1,048,576-record / 16 MiB boundary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools'))

from oracle import reference  # noqa: E402
import verify_baseline as baseline  # noqa: E402
from timestamp_xor_series import RECORD  # noqa: E402

PYTHON = sys.executable or os.readlink('/proc/self/exe')
CLI = [PYTHON, '-B', '-m', 'timestamp_xor_series']
LIMIT = 111_704
SEED = baseline.SEED
COUNT = baseline.COUNT
BAD_OFFSET = 38_306  # size of the unshifted special segment minus one tail byte


def workload():
    segments = [list(baseline.samples(0, profile)) for profile in range(3)]
    first = segments[0]
    shift2 = first[-1][0] + 1 - segments[1][0][0]
    second = [(t + shift2, word) for t, word in segments[1]]
    shift3 = second[-1][0] + 1 - segments[2][0][0]
    third = [(t + shift3, word) for t, word in segments[2]]
    return first, second, third


class PeakMonitor(threading.Thread):
    def __init__(self, workdir, excluded):
        super().__init__(daemon=True)
        self.workdir = str(workdir)
        self.excluded = {Path(p).name for p in excluded}
        self.halt = False
        self.peak = 0
        self.samples = 0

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
                self.samples += 1
            except FileNotFoundError:
                pass
            time.sleep(0.0005)


def write_normal_dir(root, tag, rows):
    folder = Path(root) / tag
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, segment in enumerate(rows):
        path = folder / f'seg{i}.txs'
        path.write_bytes(reference(segment))
        paths.append(path)
    return folder, paths


def write_bad_dir(root, tag, rows):
    folder = Path(root) / tag
    folder.mkdir(parents=True, exist_ok=True)
    s1, s2, s3 = rows
    p0 = folder / 'seg0.txs'
    p1 = folder / 'seg1.txs'
    p2 = folder / 'seg2.txs'
    p0.write_bytes(reference(s1))
    p1.write_bytes(reference(s2))
    p2.write_bytes(reference(s3)[:-1])
    return folder, [p0, p1, p2]


def run_monitored(folder, inputs, expect_rc):
    target = folder / 'target.txs'
    target.write_bytes(b'old-target' * 100)
    monitor = PeakMonitor(folder, list(inputs) + [target])
    monitor.start()
    started = time.monotonic()
    try:
        result = subprocess.run(CLI + ['merge', *map(str, inputs), '-o', str(target)],
                                cwd=str(ROOT), capture_output=True, timeout=120)
    finally:
        monitor.halt = True
        monitor.join(timeout=2)
    elapsed = time.monotonic() - started
    if result.returncode != expect_rc:
        raise AssertionError(f'expected rc={expect_rc}, got {result.returncode}: '
                             f'{result.stderr.decode(errors="replace")}')
    return {'rc': result.returncode, 'peak_bytes': monitor.peak,
            'samples': monitor.samples, 'seconds': round(elapsed, 3),
            'stderr': result.stderr.decode(errors='replace').strip(),
            'target': str(target)}


def run_space_protocol():
    rows = workload()
    expected = reference([record for segment in rows for record in segment])
    report = {'seed': SEED, 'records_per_profile': COUNT, 'limit_bytes': LIMIT,
              'warmup': None, 'normal_runs': [], 'bad_runs': []}
    with tempfile.TemporaryDirectory(prefix='txs-merge-space-') as root:
        warm_dir, warm_paths = write_normal_dir(root, 'warm', rows)
        warm = run_monitored(warm_dir, warm_paths, 0)
        warm_target = Path(warm['target'])
        warm['target_sha256'] = hashlib.sha256(warm_target.read_bytes()).hexdigest()
        warm['identical_to_reference'] = warm_target.read_bytes() == expected
        report['warmup'] = {k: v for k, v in warm.items() if k != 'target'}
        if not warm['identical_to_reference'] or warm['peak_bytes'] > LIMIT:
            raise AssertionError('warmup failed identity or space bound')

        for i in range(3):
            folder, paths = write_normal_dir(root, f'normal-{i}', rows)
            run = run_monitored(folder, paths, 0)
            target = Path(run['target'])
            data = target.read_bytes()
            all_records = [record for segment in rows for record in segment]
            last_block_index = (len(all_records) - 1) // 256
            expected_last_block = b''.join(
                RECORD.pack(*r) for r in all_records[last_block_index * 256:])
            run['target_bytes'] = len(data)
            run['identical_to_reference'] = data == expected
            verify = subprocess.run(CLI + ['verify', str(target)], cwd=str(ROOT),
                                    capture_output=True, timeout=60)
            block = subprocess.run(CLI + ['block', str(target), str(last_block_index), '-o',
                                           str(folder / 'last-block.raw')],
                                   cwd=str(ROOT), capture_output=True, timeout=60)
            run['verify_rc'] = verify.returncode
            run['last_block_rc'] = block.returncode
            run['last_block_exact'] = (block.returncode == 0 and
                                       (folder / 'last-block.raw').read_bytes() ==
                                       expected_last_block)
            report['normal_runs'].append({k: v for k, v in run.items() if k != 'target'})

        for i in range(3):
            folder, paths = write_bad_dir(root, f'bad-{i}', rows)
            run = run_monitored(folder, paths, 1)
            target = Path(run['target'])
            run['old_target_preserved'] = target.read_bytes() == b'old-target' * 100
            run['no_stage_left'] = not [p for p in folder.iterdir()
                                       if p.name.endswith('.stage')]
            run['attribution_ok'] = (
                f'input=3/3 segment=3 category=truncated offset={BAD_OFFSET}' in run['stderr'])
            report['bad_runs'].append({k: v for k, v in run.items() if k != 'target'})

    report['normal_peak_max'] = max(r['peak_bytes'] for r in report['normal_runs'])
    report['bad_peak_max'] = max(r['peak_bytes'] for r in report['bad_runs'])
    report['normal_within_limit'] = report['normal_peak_max'] <= LIMIT
    report['bad_within_limit'] = report['bad_peak_max'] <= LIMIT
    report['all_identity_ok'] = all(r['identical_to_reference'] and r['verify_rc'] == 0
                                    and r['last_block_rc'] == 0 and r['last_block_exact']
                                    for r in report['normal_runs'])
    report['all_bad_checks_ok'] = all(r['old_target_preserved'] and r['no_stage_left']
                                      and r['attribution_ok'] for r in report['bad_runs'])
    report['passed'] = (report['normal_within_limit'] and report['bad_within_limit']
                        and report['all_identity_ok'] and report['all_bad_checks_ok'])
    return report


def run_full_limits():
    """Exactly 1,048,576 records merge byte-identically; one more is rejected."""
    import random
    folder = Path(tempfile.mkdtemp(prefix='txs-merge-limit-'))
    try:
        total = 1_048_576
        half = total // 2
        rng = random.Random(20261210)

        def gen(name, t0, n):
            with (folder / name).open('wb') as out:
                buf = bytearray()
                for i in range(n):
                    word = rng.getrandbits(64)
                    buf += RECORD.pack(t0 + i, word)
                    if len(buf) >= 1 << 20:
                        out.write(buf)
                        buf.clear()
                if buf:
                    out.write(buf)

        gen('half0.raw', 0, half)
        gen('half1.raw', half, half)
        (folder / 'full.raw').write_bytes(
            (folder / 'half0.raw').read_bytes() + (folder / 'half1.raw').read_bytes())
        for name in ('half0', 'half1', 'full'):
            r = subprocess.run(CLI + ['encode', str(folder / f'{name}.raw'), '-o',
                                      str(folder / f'{name}.txs')],
                               cwd=str(ROOT), capture_output=True, timeout=300)
            if r.returncode:
                raise AssertionError(r.stderr.decode())
        merged = folder / 'merged.txs'
        r = subprocess.run(CLI + ['merge', str(folder / 'half0.txs'),
                                  str(folder / 'half1.txs'), '-o', str(merged)],
                           cwd=str(ROOT), capture_output=True, timeout=300)
        if r.returncode:
            raise AssertionError(r.stderr.decode())
        identical = merged.read_bytes() == (folder / 'full.txs').read_bytes()
        extra = folder / 'extra.raw'
        extra.write_bytes(RECORD.pack(total, 0xdeadbeef))
        subprocess.run(CLI + ['encode', str(extra), '-o', str(folder / 'extra.txs')],
                       cwd=str(ROOT), capture_output=True, timeout=60, check=True)
        old = folder / 'old.txs'
        old.write_bytes(b'OLD-TARGET-KEEP')
        r = subprocess.run(CLI + ['merge', str(folder / 'half0.txs'),
                                  str(folder / 'half1.txs'), str(folder / 'extra.txs'),
                                  '-o', str(old)],
                           cwd=str(ROOT), capture_output=True, timeout=300)
        over_rejected = (r.returncode == 1 and
                         b'input=3/3 segment=3 category=input_limit offset=11' in r.stderr
                         and old.read_bytes() == b'OLD-TARGET-KEEP')
        return {'exact_cap_records': total, 'byte_identical': identical,
                'container_bytes': merged.stat().st_size,
                'container_within_20MiB': merged.stat().st_size <= 20 * 1024 ** 2,
                'over_cap_rejected': over_rejected,
                'passed': identical and over_rejected}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--full-limits', action='store_true')
    args = parser.parse_args(argv)
    report = {'kind': 'txs-merge-acceptance-v1', 'space': run_space_protocol()}
    if args.full_limits:
        report['full_limits'] = run_full_limits()
    report['passed'] = report['space']['passed'] and (
        not args.full_limits or report['full_limits']['passed'])
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.report_dir is not None:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(report, allow_nan=False) + '\n').encode()
        (args.report_dir / 'merge-acceptance.json').write_bytes(payload)
        (args.report_dir / 'merge-acceptance.sha256').write_text(
            hashlib.sha256(payload).hexdigest() + '  merge-acceptance.json\n')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
