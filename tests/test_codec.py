import hashlib
import fcntl
import io
import json
import os
from pathlib import Path
import random
import select
import signal
import struct
import subprocess
import sys
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from oracle import interpret, reference, segment
from timestamp_xor_series import Decoder, Encoder, FormatError, RECORD, read_block, stream
from timestamp_xor_series.__main__ import StdinReader, main, receive, write_all

CLI = [sys.executable or 'python3', '-B', '-m', 'timestamp_xor_series']
GOLDEN = bytes.fromhex(
    '54585331 420300d2000000 00000000000000000000000000000000'
    '0000000000000003fe0540 ca486781'
    '4401000000 0400000000000000 26000000 0300 0000000000000000 0200000000000000 b2dc36e2'
    '452a00000000000000 27000000 0300000000000000 feca0997')


def raw(rows):
    return b''.join(RECORD.pack(*row) for row in rows)


def drive(cls, data, chunk):
    output = []
    session = cls(output.append)
    for i in range(0, len(data), chunk):
        session.feed(data[i:i+chunk])
    return session.finish(), b''.join(output)


def malformed(bits, count=2, padding=0, first=0):
    payload = first.to_bytes(8, 'big') + bytes(8)
    payload += (int(bits, 2) << (-len(bits) % 8) | padding).to_bytes((len(bits)+7)//8, 'big')
    return b'TXS1' + segment(struct.pack('<cHI', b'B', count, 128 + len(bits)) + payload)


class CodecTests(unittest.TestCase):
    def test_golden(self):
        rows = [(0, 0), (1, 1), (2, 0)]
        # Gap 1 is 62 zeroes and a one. Install window (63, 1), then reuse it.
        codes = '0'*62 + '1' + '11' + '111111' + '000000' + '1' + '0' + '10' + '1'
        self.assertEqual(GOLDEN[27:38], (int(codes, 2) << 6).to_bytes(11, 'big'))
        self.assertEqual(reference(rows), GOLDEN)
        self.assertEqual(drive(Encoder, raw(rows), 1), (3, GOLDEN))
        self.assertEqual(drive(Decoder, GOLDEN, 1), (3, raw(rows)))
        self.assertEqual(interpret(GOLDEN), rows)

    def test_oracle_and_random_access(self):
        rng = random.Random(10)
        values = [0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000,
                  0x7ff8000000000001, 0x7ff0000000000003, 0xffffffffffffffff]
        t = -100000000
        rows = []
        for i in range(529):
            t += [1, 1, 63, 140, 40000][i % 5]
            rows.append((t, rng.choice(values + [rng.getrandbits(64)])))
        for group in ([], [(0, 0)], [(-(1<<63), 0), (-1, 2), (0, 3), ((1<<63)-1, 4)], rows):
            expected = reference(group)
            for chunk in (1, 7, 79, 65536):
                self.assertEqual(drive(Encoder, raw(group), chunk), (len(group), expected))
                self.assertEqual(drive(Decoder, expected, chunk), (len(group), raw(group)))
            self.assertEqual(interpret(expected), group)
        class Trace(io.BytesIO):
            reads = []
            def read(self, count):
                self.reads.append(self.tell())
                return super().read(min(count, 7))
        source = Trace(reference(rows))
        self.assertEqual(read_block(source, 1), raw(rows[256:512]))
        first_bits = struct.unpack_from('<I', source.getvalue(), 7)[0]
        self.assertFalse(any(11 <= p < 15 + (first_bits+7)//8 for p in source.reads))

    def test_bad_data(self):
        gap = '0'*62 + '1'
        for category, data in (
            ('magic', b'BADS'), ('tag', b'TXS1X'),
            ('block_count', b'TXS1' + struct.pack('<cHI', b'B', 257, 128)),
            ('block_bits', b'TXS1' + struct.pack('<cHI', b'B', 2, 0xffffffff)),
            ('directory_limit', b'TXS1D\xff\xff\xff\xff'),
            ('crc', GOLDEN[:11] + b'\x01' + GOLDEN[12:]),
            ('undefined_window', malformed(gap + '10')),
            ('window_bounds', malformed(gap + '11' + '111111' + '111111')),
            ('bit_bounds', malformed(gap + '11' + '000000' + '111111' + '1')),
            ('padding', malformed(gap + '11' + '111111' + '000000' + '1', padding=1)),
            ('time_overflow', malformed(gap + '0', first=(1<<63)-1)),
            ('time_code', malformed(gap + '0' + '10' + '0000000' + '0', 3)),
        ):
            for size in (1, 65536):
                sink = []
                session = Decoder(sink.append)
                with self.assertRaisesRegex(FormatError, '^' + category + ' '):
                    for i in range(0, len(data), size):
                        session.feed(data[i:i+size])
                self.assertEqual(sink, [])
                self.assertEqual(session.state, 'failed')
        for i in range(len(GOLDEN)):
            with self.assertRaisesRegex(FormatError, f'^truncated offset={i}$'):
                drive(Decoder, GOLDEN[:i], 11)
        with self.assertRaisesRegex(FormatError, '^trailing_bytes'):
            drive(Decoder, GOLDEN + b'X', 11)
        for field, replacement in ((0, b'\x05'), (12, b'\x02')):
            start = 42
            body = bytearray(GOLDEN[start:-29])
            body[5 + field:6 + field] = replacement
            changed = GOLDEN[:start] + segment(body) + GOLDEN[-25:]
            for check in (lambda: read_block(io.BytesIO(changed), 0),
                          lambda: drive(Decoder, changed, 1)):
                with self.assertRaisesRegex(FormatError, '^directory_entry'):
                    check()

    def test_cross_block_failure_and_bounded_eof(self):
        rows = [(i, 0) for i in range(257)]
        data = reference(rows)
        first_bits = struct.unpack_from('<I', data, 7)[0]
        start = 15 + (first_bits + 7) // 8
        header = data[start:start + 7]
        invalid = segment(header + (255).to_bytes(8, 'big') + bytes(8))
        sink = []
        decoder = Decoder(sink.append)
        with self.assertRaisesRegex(FormatError, '^time_difference'):
            decoder.feed(data[:start] + invalid)
        self.assertEqual(sink, [raw(rows[:256])])
        decoder.reset(sink.append)
        decoder.feed(data)
        self.assertEqual(decoder.finish(), 257)
        read_fd, write_fd = os.pipe()
        try:
            with os.fdopen(read_fd, 'rb', buffering=0) as source:
                reader = StdinReader(source)
                decoder = Decoder(sink.append)
                with patch('select.select', return_value=([], [], [])):
                    with self.assertRaisesRegex(FormatError, '^stdin_timeout offset=0$'):
                        stream(reader, decoder)
                self.assertEqual(decoder.state, 'failed')
        finally:
            os.close(write_fd)

    def test_sessions(self):
        def fail(_):
            raise OSError('receiver')
        for cls, data in ((Decoder, GOLDEN), (Encoder, raw([(1, 0)]))):
            failed = cls(fail)
            with self.assertRaisesRegex(FormatError, '^receiver'):
                failed.feed(data)
                failed.finish()
            with self.assertRaisesRegex(FormatError, '^session_state'):
                failed.feed(b'')
            a, b = [], []
            failed.reset(a.append)
            other = cls(b.append)
            for byte in data:
                failed.feed(bytes([byte]))
                other.feed(bytes([byte]))
            self.assertEqual(failed.finish(), other.finish())
            self.assertEqual(a, b)
        def recurse(_):
            with self.assertRaisesRegex(FormatError, '^reentry'):
                session.reset(lambda _: None)
        session = Decoder(recurse)
        with self.assertRaisesRegex(FormatError, '^reentry'):
            session.feed(GOLDEN)
        class BadSource:
            def read(self, count):
                raise OSError('closed')
        session.reset(lambda _: None)
        with self.assertRaisesRegex(FormatError, '^read'):
            stream(BadSource(), session)
        self.assertEqual(session.state, 'failed')
        for rows in ([(0, 0), (0, 1)], [(-(1<<63), 0), (0, 0)],
                     [(i, 0) for i in range(256)] + [(255, 1)]):
            with self.assertRaisesRegex(FormatError, '^time_difference'):
                drive(Encoder, raw(rows), 31)

    def test_short_write(self):
        sink = bytearray()
        class Writer:
            def write(self, data):
                sink.extend(data[:2])
                return min(len(data), 2)
        write_all(Writer(), b'12345')
        self.assertEqual(sink, b'12345')


def framed(*archives):
    return b''.join(struct.pack('<I', len(archive)) + archive for archive in archives)


def seed_rows(worker, profile, count=4099):
    """The offline baseline fixture: seed 704921, the given worker and profile index."""
    import random as _random
    rng = _random.Random(704921 + worker * 3 + profile)
    stamp = -100000
    for i in range(count):
        if profile == 0:
            stamp += 10
            word = 0x3ff0000000000000 | ((i // 32) * 16 + rng.randrange(4))
        elif profile == 1:
            stamp += 1 if i % 2 == 0 else 100001
            word = rng.getrandbits(64)
        else:
            stamp += 10 + rng.randrange(4)
            word = (0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000,
                    0x7ff8000000000000 | rng.getrandbits(51),
                    0xfff0000000000001 | rng.getrandbits(51))[i % 6]
        yield stamp, word


def encoded(rows):
    output = []
    session = Encoder(output.append)
    session.feed(raw(rows))
    session.finish()
    return b''.join(output)


class ReceiveTests(unittest.TestCase):
    def receive(self, folder, data, chunk=None):
        """Run the receive CLI over a real pipe, returning receipts and exit status."""
        child = subprocess.Popen(CLI + ['receive', str(folder)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def produce():
            try:
                if chunk is None:
                    child.stdin.write(data)
                else:
                    for i in range(0, len(data), chunk):
                        child.stdin.write(data[i:i + chunk])
                        child.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                child.stdin.close()

        writer = threading.Thread(target=produce)
        writer.start()
        try:
            out = child.stdout.read()
            err = child.stderr.read()
            child.wait(timeout=60)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
            writer.join()
            child.stdin.close()
            child.stdout.close()
            child.stderr.close()
        receipts = [json.loads(line) for line in out.decode().splitlines()
                    if line.startswith('{')]
        return child.returncode, receipts, err.decode()

    def test_frames_split_across_writes(self):
        first = [(i * 3, i) for i in range(40)]
        second = [(i * 5 + 1, 1 << 60) for i in range(23)]
        archives = [encoded(first), encoded(second), encoded([])]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            data = framed(*archives)
            for chunk in (len(data), 257, 1):
                out.mkdir(exist_ok=True)
                code, receipts, err = self.receive(out, data, chunk)
                self.assertEqual(code, 0, err)
                self.assertEqual(receipts, [
                    {'frame': 0, 'ok': True, 'records': 40},
                    {'frame': 1, 'ok': True, 'records': 23},
                    {'frame': 2, 'ok': True, 'records': 0}])
                self.assertEqual((out / '0.raw').read_bytes(), raw(first))
                self.assertEqual((out / '1.raw').read_bytes(), raw(second))
                self.assertEqual((out / '2.raw').read_bytes(), b'')
                for path in out.iterdir():
                    if path.name.endswith('.raw'):
                        path.unlink()

    def test_rejection_keeps_old_frame_and_continues(self):
        good = [(i * 7, i) for i in range(30)]
        broken = bytearray(encoded([(i * 9, i) for i in range(30)]))
        broken[-1] ^= 0x01
        archive = encoded(good)
        split = 4 + len(archive)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            (out / '1.raw').write_bytes(b'previous')
            data = framed(archive, bytes(broken), archive)
            child = subprocess.Popen(CLI + ['receive', str(out)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                child.stdin.write(data[:split])
                child.stdin.flush()
                line = child.stdout.readline()
                self.assertEqual(json.loads(line), {'frame': 0, 'ok': True, 'records': 30})
                # The receipt is only emitted after the frame file is published.
                self.assertEqual((out / '0.raw').read_bytes(), raw(good))
                child.stdin.write(data[split:])
                child.stdin.close()
                rest = child.stdout.read()
                err = child.stderr.read()
                child.wait(timeout=30)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=10)
                child.stdin.close()
                child.stdout.close()
                child.stderr.close()
            receipts = [json.loads(item) for item in rest.decode().splitlines()
                        if item.startswith('{')]
            self.assertEqual(child.returncode, 1, err)
            self.assertEqual(receipts[0]['frame'], 1)
            self.assertFalse(receipts[0]['ok'])
            self.assertEqual(receipts[0]['category'], 'crc')
            self.assertEqual(receipts[0]['offset'], len(broken) - 4)
            self.assertEqual(receipts[1], {'frame': 2, 'ok': True, 'records': 30})
            self.assertEqual((out / '1.raw').read_bytes(), b'previous')
            self.assertEqual((out / '2.raw').read_bytes(), raw(good))

    def test_termination_offsets(self):
        frame = encoded([(i, i) for i in range(5)])
        cases = [
            (struct.pack('<I', 0), 'invalid_length', 0),
            (struct.pack('<I', 20 * 1024**2 + 1), 'invalid_length', 0),
            (b'\x01\x02\x03', 'truncated_length', 3),
            (struct.pack('<I', len(frame)) + frame[:-3], 'truncated_frame',
             4 + len(frame) - 3),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for data, category, offset in cases:
                code, receipts, err = self.receive(Path(folder) / 'out', data)
                self.assertEqual(code, 1)
                self.assertEqual(receipts[-1]['category'], category, receipts)
                self.assertFalse(receipts[-1]['ok'])
                self.assertEqual(receipts[-1]['offset'], offset, (category, err))
            data = struct.pack('<I', len(frame) + 1) + frame + b'X'
            code, receipts, _ = self.receive(Path(folder) / 'out', data)
            self.assertEqual(code, 1)
            self.assertEqual(receipts[-1]['category'], 'trailing_bytes')

    def test_baseline_fixture(self):
        archives = [encoded(list(seed_rows(0, profile))) for profile in (1, 2, 0)]
        self.assertEqual([len(item) for item in archives], [68935, 38307, 4631])
        archives[1] = archives[1][:-1] + bytes([archives[1][-1] ^ 0x01])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            expected = [raw(list(seed_rows(0, profile))) for profile in (1, 2, 0)]
            self.assertEqual([len(item) for item in expected], [65584] * 3)
            for index in range(3):
                (out / f'{index}.raw').write_bytes(b'preinstalled')
            code, receipts, err = self.receive(out, framed(*archives), 257)
            self.assertEqual(code, 1, err)
            self.assertEqual(receipts[0], {'frame': 0, 'ok': True, 'records': 4099})
            self.assertEqual(receipts[1], {'frame': 1, 'ok': False, 'category': 'crc',
                                           'offset': 38303})
            self.assertEqual(receipts[2], {'frame': 2, 'ok': True, 'records': 4099})
            self.assertEqual((out / '0.raw').read_bytes(), expected[0])
            self.assertEqual((out / '1.raw').read_bytes(), b'preinstalled')
            self.assertEqual((out / '2.raw').read_bytes(), expected[2])
            names_seen = sorted(path.name for path in out.iterdir())
            self.assertIn('0.raw', names_seen)

    def test_restart_after_kill(self):
        rows = [(i * 4, i) for i in range(20)]
        archive = encoded(rows)
        data = framed(archive)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            (out / '0.raw').write_bytes(b'old')
            ready_r, ready_w = os.pipe()
            proceed_r, proceed_w = os.pipe()
            env = dict(os.environ, TXS_TEST_BARRIER_FDS=f'{ready_w},{proceed_r}')
            child = subprocess.Popen(CLI + ['receive', str(out)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env=env, pass_fds=(ready_w, proceed_r))
            try:
                child.stdin.write(data)
                child.stdin.close()
                self.assertTrue(select.select([ready_r], [], [], 10)[0])
                self.assertEqual(os.read(ready_r, 1), b'!')
                child.kill()
                child.stdin.close()
                child.wait(timeout=10)
            finally:
                for fd in (ready_r, ready_w, proceed_r, proceed_w):
                    os.close(fd)
                child.stdout.close()
                child.stderr.close()
            self.assertEqual(child.returncode, -signal.SIGKILL)
            self.assertEqual((out / '0.raw').read_bytes(), b'old')
            restarted = subprocess.run(CLI + ['receive', str(out)], input=data,
                                       capture_output=True, timeout=30)
            self.assertEqual(restarted.returncode, 0, restarted.stderr)
            self.assertEqual((out / '0.raw').read_bytes(), raw(rows))

    def test_lock_conflict_is_reported_nonblocking(self):
        archive = encoded([(i, i) for i in range(5)])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            key = '.txs1-' + hashlib.sha256(b'0.raw').hexdigest() + '.lock'
            fd = os.open(out / key, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                code, receipts, _ = self.receive(out, framed(archive))
            finally:
                os.close(fd)
            self.assertEqual(code, 1)
            self.assertEqual(receipts[-1]['category'], 'output_locked')
            self.assertFalse((out / '0.raw').exists())
            code, receipts, _ = self.receive(out, framed(archive))
            self.assertEqual(code, 0)
            self.assertEqual((out / '0.raw').read_bytes(), raw([(i, i) for i in range(5)]))

    def test_publication_uncertain_and_write_failure(self):
        rows = [(i * 2, i) for i in range(600)]
        archive = encoded(rows)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            (out / '0.raw').write_bytes(b'old')
            original = os.fsync

            def sync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(5, 'directory sync failure')
                original(fd)

            stdout = io.StringIO()
            with patch('os.fsync', side_effect=sync), patch('sys.stdout', stdout):
                with self.assertRaisesRegex(FormatError, '^publication_uncertain'):
                    receive(io.BytesIO(framed(archive)), str(out))
            receipt = json.loads(stdout.getvalue().splitlines()[0])
            self.assertEqual(receipt, {'frame': 0, 'ok': False,
                                       'category': 'publication_uncertain', 'offset': 0})
            # The replace happened, so the new bytes are visible after the uncertain sync.
            self.assertEqual((out / '0.raw').read_bytes(), raw(rows))

            # A failed raw write terminates before replacing and keeps the old file.
            with tempfile.TemporaryDirectory() as other:
                target = Path(other) / 'out'
                target.mkdir()
                (target / '0.raw').write_bytes(b'keep')
                calls = []

                def failing(file, data):
                    calls.append(len(data))
                    if len(calls) == 2:
                        raise OSError(28, 'no space')
                    return write_all(file, data)

                with patch('timestamp_xor_series.__main__.write_all', failing):
                    with patch('sys.stdout', io.StringIO()):
                        with self.assertRaises(FormatError):
                            receive(io.BytesIO(framed(archive)), str(target))
                self.assertEqual((target / '0.raw').read_bytes(), b'keep')

    def test_write_failure_keeps_old_file(self):
        rows = [(i, i) for i in range(600)]
        archive = encoded(rows)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'out'
            out.mkdir()
            (out / '0.raw').write_bytes(b'old')
            child = subprocess.Popen(CLI + ['receive', str(out)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                child.stdin.write(framed(archive))
                child.stdin.close()
                out_lines = child.stdout.read()
                err = child.stderr.read()
                child.wait(timeout=30)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=10)
                child.stdout.close()
                child.stderr.close()
            self.assertEqual(child.returncode, 0, err)
            self.assertEqual((out / '0.raw').read_bytes(), raw(rows))
            self.assertIn(b'"ok": true', out_lines)


class FileTests(unittest.TestCase):
    def test_stdin_and_output_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'output'
            source = Path(folder) / 'source'
            source.write_bytes(GOLDEN)
            with subprocess.Popen(CLI + ['decode', '-', '-o', str(target)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as child:
                try:
                    for value in GOLDEN:
                        child.stdin.write(bytes([value]))
                    out, err = child.communicate(timeout=10)
                    self.assertEqual(child.returncode, 0, (out, err))
                finally:
                    if child.poll() is None:
                        child.kill()
            old = target.read_bytes()
            self.assertEqual(old, raw([(0, 0), (1, 1), (2, 0)]))
            with patch('os.replace', side_effect=OSError(28, 'no space')):
                self.assertEqual(main(['decode', str(source), '-o', str(target)]), 1)
            self.assertEqual(target.read_bytes(), old)
            bad = Path(folder) / 'bad'
            bad.write_bytes(GOLDEN[:-1])
            result = subprocess.run(CLI + ['decode', str(bad), '-o', str(target)],
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(target.read_bytes(), old)
            link = Path(folder) / 'link'
            link.symlink_to(target)
            self.assertEqual(main(['decode', str(source), '-o', str(link)]), 1)
            self.assertEqual(main(['decode', str(source), '-o', str(source)]), 1)

    def test_directory_sync_uncertainty(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            target = Path(folder) / 'target'
            source.write_bytes(GOLDEN)
            target.write_bytes(b'old')
            original_sync = os.fsync

            def sync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(5, 'directory sync failure')
                original_sync(fd)

            stderr = io.StringIO()
            with patch('os.fsync', side_effect=sync), patch('sys.stderr', stderr):
                self.assertEqual(main(['decode', str(source), '-o', str(target)]), 1)
            self.assertIn('publication_uncertain', stderr.getvalue())
            self.assertEqual(target.read_bytes(), raw([(0, 0), (1, 1), (2, 0)]))

    def test_sigkill_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            target = Path(folder) / 'target'
            original = raw([(0, 0), (1, 1), (2, 0)])
            for action, data, expected in (('encode', original, GOLDEN), ('decode', GOLDEN, original)):
                source.write_bytes(data)
                old = b'existing\x00target'
                target.write_bytes(old)
                ready_r, ready_w = os.pipe()
                proceed_r, proceed_w = os.pipe()
                cmd = CLI + [action, str(source), '-o', str(target)]
                env = dict(os.environ, TXS_TEST_BARRIER_FDS=f'{ready_w},{proceed_r}')
                try:
                    child = subprocess.Popen(cmd, env=env, pass_fds=(ready_w, proceed_r),
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    try:
                        self.assertTrue(select.select([ready_r], [], [], 10)[0])
                        self.assertEqual(os.read(ready_r, 1), b'!')
                        competing = subprocess.run(cmd, capture_output=True, timeout=10)
                        self.assertEqual(competing.returncode, 1)
                        self.assertIn(b'output_locked', competing.stderr)
                        self.assertEqual(target.read_bytes(), old)
                        child.kill()
                        out, err = child.communicate(timeout=10)
                        self.assertEqual(child.returncode, -signal.SIGKILL, (out, err))
                        print(f'crash action={action} pid={child.pid} status={child.returncode} '
                              f'command={cmd!r} stdout={out!r} stderr={err!r}')
                    finally:
                        if child.poll() is None:
                            child.kill()
                        child.communicate(timeout=10)
                finally:
                    for fd in (ready_r, ready_w, proceed_r, proceed_w):
                        os.close(fd)
                self.assertEqual(target.read_bytes(), old)
                restarted = subprocess.run(cmd, capture_output=True, timeout=10)
                self.assertEqual(restarted.returncode, 0, restarted.stderr)
                self.assertEqual(target.read_bytes(), expected)
                print(f'restart action={action} status={restarted.returncode} '
                      f'stdout={restarted.stdout!r} stderr={restarted.stderr!r} '
                      f'sha256={hashlib.sha256(expected).hexdigest()}')
