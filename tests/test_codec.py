import hashlib
import io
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
import unittest
from unittest.mock import patch

from oracle import interpret, reference, segment
from timestamp_xor_series import Decoder, Encoder, FormatError, RECORD, read_block, stream
from timestamp_xor_series.__main__ import StdinReader, main, write_all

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
