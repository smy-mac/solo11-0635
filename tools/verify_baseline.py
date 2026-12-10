#!/usr/bin/env python3
"""Offline build, correctness tests and synchronized process measurements."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import select
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable or os.readlink('/proc/self/exe')
SEED = 704921
COUNT = 4099
PROFILES = ('smooth', 'bursts', 'special')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def samples(worker, profile):
    rng = random.Random(SEED + worker * len(PROFILES) + profile)
    time_stamp = -100000
    for i in range(COUNT):
        if profile == 0:
            time_stamp += 10
            word = 0x3ff0000000000000 | ((i // 32) * 16 + rng.randrange(4))
        elif profile == 1:
            time_stamp += 1 if i % 2 == 0 else 100001
            word = rng.getrandbits(64)
        else:
            time_stamp += 10 + rng.randrange(4)
            word = (0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000,
                    0x7ff8000000000000 | rng.getrandbits(51),
                    0xfff0000000000001 | rng.getrandbits(51))[i % 6]
        yield time_stamp, word


def worker(folder, number, notify, gate):
    sys.path.insert(0, str(ROOT))
    from timestamp_xor_series import CHUNK, RECORD
    from timestamp_xor_series.__main__ import main
    original = {}
    for profile, name in enumerate(PROFILES):
        data = b''.join(RECORD.pack(*row) for row in samples(number, profile))
        (folder / f'{name}.raw').write_bytes(data)
        original[name] = data
    os.write(notify, b'R')
    if os.read(gate, 1) != b'S':
        raise RuntimeError('start gate closed')
    for name in PROFILES:
        source, frame, restored = (str(folder / f'{name}.{ext}') for ext in ('raw', 'txs', 'restored'))
        if main(['encode', source, '-o', frame]) or main(['decode', frame, '-o', restored]):
            raise RuntimeError(f'codec failed for {name}')
    completed = time.monotonic()
    os.write(notify, b'D')
    if os.read(gate, 1) != b'V':
        raise RuntimeError('validation gate closed')
    metadata = {}
    for name, data in original.items():
        frame = folder / f'{name}.txs'
        restored = folder / f'{name}.restored'
        if restored.read_bytes() != data:
            raise RuntimeError(f'raw mismatch for {name}')
        if name == 'smooth' and frame.stat().st_size >= len(data):
            raise RuntimeError('smooth input did not compress')
        for index in (0, 8, 16):
            out = folder / f'{name}.{index}.block'
            if main(['block', str(frame), str(index), '-o', str(out)]):
                raise RuntimeError(f'block extraction failed for {name}')
            if out.read_bytes() != data[index*4096:(index+1)*4096]:
                raise RuntimeError(f'independently sliced block mismatch for {name}')
        metadata[name] = {'input_sha256': digest(data), 'raw_bytes': len(data),
                          'container_bytes': frame.stat().st_size, 'io_read_limit_bytes': CHUNK,
                          'sample_blocks': [256] * 16 + [3]}
    (folder / 'result.json').write_text(json.dumps({'completed': completed, 'inputs': metadata}))


def before(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('baseline deadline exceeded')
    return left


def capture(command, cwd, deadline):
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          start_new_session=True) as process:
        try:
            out, err = process.communicate(timeout=before(deadline))
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            out, err = process.communicate()
            print(out.decode(errors='replace'), end='')
            print(err.decode(errors='replace'), end='', file=sys.stderr)
            raise
        info = {'command': command, 'cwd': str(cwd), 'status': process.returncode,
                'stdout': out.decode(), 'stderr': err.decode()}
        print(json.dumps(info), flush=True)
        if process.returncode:
            raise RuntimeError(f'failed command: {command}')
        return info


def phase(children, expected, deadline):
    pending = {child['notify'] for child in children}
    while pending:
        for fd in select.select(list(pending), [], [], before(deadline))[0]:
            if os.read(fd, 1) != expected:
                raise RuntimeError('worker exited before reaching barrier')
            pending.remove(fd)


def round_run(copy, folder, overall):
    deadline = min(overall, time.monotonic() + 90)
    children = []
    execution = []
    try:
        for number in range(2):
            work = folder / str(number)
            work.mkdir(parents=True)
            notify_r, notify_w = os.pipe()
            gate_r, gate_w = os.pipe()
            command = [PYTHON, '-B', str(copy / 'tools/verify_baseline.py'), '--worker',
                       str(work), str(number), str(notify_w), str(gate_r)]
            try:
                pid = os.fork()
            except BaseException:
                for fd in (notify_r, notify_w, gate_r, gate_w):
                    os.close(fd)
                raise
            if pid == 0:
                try:
                    os.chdir(copy)
                    for name, descriptor in (('stdout', 1), ('stderr', 2)):
                        with (work / name).open('wb') as output:
                            os.dup2(output.fileno(), descriptor)
                    for fd in (notify_w, gate_r):
                        os.set_inheritable(fd, True)
                    os.execv(PYTHON, command)
                finally:
                    os._exit(126)
            os.close(notify_w)
            os.close(gate_r)
            children.append(dict(pid=pid, notify=notify_r, gate=gate_w, work=work,
                                 command=command, reaped=False))
        phase(children, b'R', deadline)
        start = time.monotonic()
        for child in children:
            os.write(child['gate'], b'S')
        phase(children, b'D', deadline)
        for child in children:
            os.write(child['gate'], b'V')
        for child in children:
            while True:
                pid, status, usage = os.wait4(child['pid'], os.WNOHANG)
                if pid:
                    child['reaped'] = True
                    child['status'] = os.waitstatus_to_exitcode(status)
                    child['rss'] = usage.ru_maxrss / (1024 if sys.platform == 'darwin' else 1)
                    break
                time.sleep(min(before(deadline), 0.01))
    finally:
        for child in children:
            if not child['reaped']:
                try:
                    os.kill(child['pid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for child in children:
            os.close(child['notify'])
            os.close(child['gate'])
            if not child['reaped']:
                _, status, _ = os.wait4(child['pid'], 0)
                child['status'] = os.waitstatus_to_exitcode(status)
            info = {key: child[key] for key in ('pid', 'command', 'status')}
            for name in ('stdout', 'stderr'):
                path = child['work'] / name
                info[name] = path.read_text(errors='replace') if path.exists() else ''
            execution.append(info)
            print(json.dumps(info), flush=True)
    results = []
    for child in children:
        if child['status'] or child['rss'] <= 0:
            raise RuntimeError(f'worker status or wait4 RSS invalid: {child["pid"]}')
        result = json.loads((child['work'] / 'result.json').read_text())
        results.append({'pid': child['pid'], 'peak_rss_kib': child['rss'], **result})
    seconds = max(result.pop('completed') for result in results) - start
    return {'seconds': seconds, 'samples_per_second': COUNT * 6 / seconds,
            'workers': results, 'execution': execution}


def environment():
    limits = {}
    for field, filename in (('cpu_quota_period', 'cpu.max'), ('memory_bytes', 'memory.max'),
                            ('pids', 'pids.max')):
        path = Path('/sys/fs/cgroup') / filename
        limits[field] = path.read_text().strip() if path.is_file() else 'unknown'
    try:
        interfaces = [name for _, name in socket.if_nameindex()]
    except OSError:
        proc = Path('/proc/net/dev')
        interfaces = ([line.split(':', 1)[0].strip() for line in proc.read_text().splitlines()[2:]]
                      if proc.is_file() else 'unknown')
    return {'platform': sys.platform, 'architecture': platform.machine(), 'host': platform.node(),
            'system': platform.platform(), 'python': platform.python_version(),
            'image': os.environ.get('BASELINE_IMAGE', 'unknown'),
            'image_digest': os.environ.get('BASELINE_IMAGE_DIGEST', 'unknown'), 'limits': limits,
            'network_interfaces': interfaces,
            'target_runner_measurement': 'unknown'}


def receipt_protocol(root, scratch, deadline):
    """Offline acceptance of the multi-frame receive entry point over real pipes.

    Three baseline seed-704921 worker-0 frames are sent in bursts/special/smooth order
    in at most 257-byte writes.  The producer keeps the pipe open at each frame's end
    until the receipt arrives.  A concurrent sampler sums the logical length of every
    unpublished temporary data file, including unlinked-but-open staging files.
    """
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from timestamp_xor_series import RECORD
    from timestamp_xor_series.__main__ import main as cli_main

    directory = scratch / 'receive'
    fixtures = directory / 'fixtures'
    fixtures.mkdir(parents=True)
    order = ('bursts', 'special', 'smooth')
    archives = []
    for name in order:
        rows = list(samples(0, PROFILES.index(name)))
        raw_path = fixtures / f'{name}.raw'
        raw_path.write_bytes(b''.join(RECORD.pack(*row) for row in rows))
        frame_path = fixtures / f'{name}.txs'
        with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet):
            if cli_main(['encode', str(raw_path), '-o', str(frame_path)]):
                raise RuntimeError(f'encoder failed for {name}')
        archives.append(frame_path.read_bytes())
    corrupted = bytearray(archives[1])
    corrupted[-1] ^= 0x01
    archives[1] = bytes(corrupted)
    if [len(item) for item in archives] != [68935, 38307, 4631]:
        raise RuntimeError('baseline frame sizes changed')

    def temporary(folder):
        total = 0
        for entry in folder.iterdir():
            if entry.name.endswith(('.raw', '.lock')):
                continue
            try:
                total += entry.stat().st_size
            except FileNotFoundError:
                pass
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                descriptors = os.listdir(f'/proc/{pid}/fd')
            except OSError:
                continue
            for descriptor in descriptors:
                try:
                    link = os.readlink(f'/proc/{pid}/fd/{descriptor}')
                except OSError:
                    continue
                if ' (deleted)' in link and '.txs1-' in link:
                    try:
                        total += os.stat(link[:link.rindex(' (deleted)')]).st_size
                    except OSError:
                        pass
        return total

    def one_round(target):
        target.mkdir()
        for number in range(3):
            (target / f'{number}.raw').write_bytes(b'preinstalled')
        command = [PYTHON, '-B', '-m', 'timestamp_xor_series', 'receive', str(target)]
        process = subprocess.Popen(command, cwd=str(root), stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        peak = [0]
        done = threading.Event()

        def sample():
            while not done.is_set():
                peak[0] = max(peak[0], temporary(target))
                time.sleep(0.0005)

        sampler = threading.Thread(target=sample)
        sampler.start()
        lines = []
        try:
            for frame in archives:
                stream = struct.pack('<I', len(frame)) + frame
                for start in range(0, len(stream), 257):
                    process.stdin.write(stream[start:start + 257])
                    process.stdin.flush()
                peak[0] = max(peak[0], temporary(target))
                # Block on the receipt, keeping the pipe open, before the next frame.
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(process.stderr.read().decode(errors='replace'))
                lines.append(line)
            process.stdin.close()
            lines.extend(process.stdout.readlines())
            err = process.stderr.read()
            process.wait(timeout=before(deadline))
        finally:
            done.set()
            sampler.join()
            if process.poll() is None:
                process.kill()
                process.wait()
        receipts = [json.loads(line) for line in lines
                    if line.startswith(b'{')]
        expected = [
            {'frame': 0, 'ok': True, 'records': COUNT},
            {'frame': 1, 'ok': False, 'category': 'crc', 'offset': 38303},
            {'frame': 2, 'ok': True, 'records': COUNT},
        ]
        if receipts != expected:
            raise RuntimeError(f'receive receipts differ: {receipts}')
        if process.returncode != 1:
            raise RuntimeError(f'receive exit status {process.returncode}: {err!r}')
        sizes = [(target / f'{number}.raw').stat().st_size for number in range(3)]
        if sizes != [COUNT * RECORD.size, len(b'preinstalled'), COUNT * RECORD.size]:
            raise RuntimeError(f'receive file sizes differ: {sizes}')
        if (target / '1.raw').read_bytes() != b'preinstalled':
            raise RuntimeError('rejected frame replaced its preinstalled file')
        return peak[0]

    limit = COUNT * RECORD.size
    one_round(directory / 'warmup')
    peaks = [one_round(directory / f'round-{number}') for number in range(3)]
    if max(peaks) > limit:
        raise RuntimeError(f'temporary data peak exceeds {limit}: {peaks}')
    return {'receipts': ['ok', 'crc@38303', 'ok'], 'temporary_peak_bytes': peaks,
            'temporary_limit_bytes': limit}


def baseline(report_dir):
    from math import isfinite
    if sys.platform not in ('linux', 'darwin') or not hasattr(os, 'wait4'):
        raise RuntimeError('no supported wait4 RSS accounting')
    deadline = time.monotonic() + 600
    with tempfile.TemporaryDirectory(prefix='txs-baseline-') as tmp:
        scratch = Path(tmp)
        copy = scratch / 'repository'
        copy.mkdir()
        for name in ('timestamp_xor_series', 'tests', 'tools'):
            shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns('__pycache__'))
        log = []
        log.append(capture([PYTHON, '-B', '-c',
                            'import timestamp_xor_series as tx, pathlib; '
                            'p=pathlib.Path(tx.__file__).resolve(); print(p); '
                            'assert p.is_relative_to(pathlib.Path.cwd())'], ROOT, deadline))
        log.append(capture([PYTHON, '-B', '-m', 'compileall', '-q', str(copy)], copy, deadline))
        log.append(capture([PYTHON, '-B', '-m', 'unittest', 'discover', '-s', 'tests'], copy, deadline))
        receipt = receipt_protocol(copy, scratch, deadline)
        rounds = [round_run(copy, scratch / f'round-{i}', deadline) for i in range(4)]
        inputs = [worker_data['inputs'] for worker_data in rounds[0]['workers']]
        if any([item['inputs'] for item in report['workers']] != inputs for report in rounds):
            raise RuntimeError('workload input or output size changed between rounds')
        throughput = statistics.median(report['samples_per_second'] for report in rounds[1:])
        rss = max(item['peak_rss_kib'] for report in rounds[1:] for item in report['workers'])
        if not all(isfinite(value) and value > 0 for value in (throughput, rss)):
            raise RuntimeError('nonpositive or nonfinite measurement')
        report = {
            'kind': 'systems-baseline-v1',
            'workload': {'records': COUNT * 6, 'concurrency': 2, 'warmup': 1, 'repetitions': 3,
                         'seed': SEED, 'inputs': inputs, 'generation_rules': {
                             'rng': 'Random(704921 + 3*worker + profile_index)', 'initial_time': -100000,
                             'smooth': 'gap=10, word=0x3ff0000000000000 | ((i//32)*16 + randrange(4))',
                             'bursts': 'gaps alternate 1/100001, word=getrandbits(64)',
                             'special': 'gap=10+randrange(4), cycles +0,-0,+inf,-inf,+quiet NaN,-NaN; '
                                        'two 51-bit payload draws per record, base flags 0x7ff8000000000000 '
                                        'and 0xfff0000000000001'},
                         'timing': 'release through final decode publish, validation behind second gate'},
            'checks': [{'name': name, 'passed': True} for name in (
                'source import and isolated compilation', 'golden bytes and independent bit oracle',
                'malformed input, session state and output failure', 'encode and decode SIGKILL and restart',
                'two synchronized workers with byte equality, compression and random access',
                'multi-frame receipts, rejection continuation and bounded temporary data')],
            'measurements': [{'name': 'throughput', 'value': throughput, 'unit': 'samples/s'},
                             {'name': 'peak_rss', 'value': rss, 'unit': 'KiB'}],
            'rss_scope': 'Largest of six measured worker PID lifetime wait4 ru_maxrss values; '
                         'Linux KiB, Darwin bytes divided by 1024',
            'receive_protocol': receipt,
            'rounds': rounds, 'execution': log, 'environment': environment(),
            'command': ['python3', '-B', 'tools/verify_baseline.py'], 'actual_argv': sys.argv,
        }
    text = json.dumps(report, allow_nan=False)
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        payload = (text + '\n').encode()
        (report_dir / 'baseline.json').write_bytes(payload)
        (report_dir / 'baseline.sha256').write_text(digest(payload) + '  baseline.json\n')
    print(text)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(Path(sys.argv[2]), *map(int, sys.argv[3:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--report-dir', type=Path)
        baseline(parser.parse_args().report_dir)
