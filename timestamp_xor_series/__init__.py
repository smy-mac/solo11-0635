"""TXS1 streaming codec and random block reader."""
import struct
import zlib

MAGIC = b'TXS1'
RECORD = struct.Struct('<qQ')
HEADER = struct.Struct('<cHI')
ENTRY = struct.Struct('<QIHqq')
TAIL = struct.Struct('<cQIQ')
U32 = struct.Struct('<I')
BLOCK = 256
MAX_BLOCKS = 4096
MAX_RECORDS = BLOCK * MAX_BLOCKS
MAX_RAW = 16 * 1024**2
MAX_FILE = 20 * 1024**2
CHUNK = 65536
MAX_BITS = 128 + 255 * 145
MIN_TIME = -(1 << 63)
MAX_TIME = (1 << 63) - 1


class FormatError(ValueError):
    def __init__(self, category, offset):
        self.category, self.offset = category, offset
        super().__init__(f'{category} offset={offset}')


def require(condition, category, offset):
    if not condition:
        raise FormatError(category, offset)


def seal(data):
    return data + U32.pack(zlib.crc32(data))


def check_crc(data, offset):
    require(zlib.crc32(data[:-4]) == U32.unpack(data[-4:])[0],
            'crc', offset + len(data) - 4)


class BitsOut:
    def __init__(self):
        self.pending = self.count = self.length = 0
        self.data = bytearray()

    def put(self, word, width):
        self.pending = (self.pending << width) | (word & ((1 << width) - 1))
        self.count += width
        self.length += width
        while self.count >= 8:
            self.count -= 8
            self.data.append(self.pending >> self.count)
            self.pending &= (1 << self.count) - 1

    def finish(self):
        if self.count:
            self.data.append(self.pending << (8 - self.count))
        return self.data


class BitsIn:
    def __init__(self, data, length, offset):
        self.data, self.length, self.offset = data, length, offset
        self.pos = 0

    def take(self, width):
        start = self.pos
        end = start + width
        require(end <= self.length, 'bit_bounds', self.offset + start // 8)
        word = int.from_bytes(self.data[start // 8:(end + 7) // 8], 'big')
        self.pos = end
        return (word >> (-end % 8)) & ((1 << width) - 1)


def signed(word, width):
    return word - ((word >> (width - 1)) << width)


def time_width(delta):
    if delta == 0:
        return 0
    if -64 <= delta < 64:
        return 7
    if -32768 <= delta < 32768:
        return 16
    return 64


def difference(time, previous, offset):
    delta = time - previous
    require(1 <= delta <= MAX_TIME, 'time_difference', offset)
    return delta


def encode_block(records):
    bits = BitsOut()
    previous, old = records[0]
    bits.put(previous, 64)
    bits.put(old, 64)
    window = None
    prev_delta = 0
    for index, (time, value) in enumerate(records[1:], 1):
        delta = time - previous
        if index == 1:
            bits.put(delta, 63)
        else:
            change = delta - prev_delta
            width = time_width(change)
            prefix, size = {0: (0, 1), 7: (2, 2), 16: (6, 3), 64: (7, 3)}[width]
            bits.put(prefix, size)
            bits.put(change, width)
        xor = old ^ value
        if not xor:
            bits.put(0, 1)
        else:
            high = xor.bit_length()
            low = (xor & -xor).bit_length() - 1
            if window and low >= window[0] and high <= window[1]:
                bits.put(2, 2)
            else:
                window = low, high
                bits.put(3, 2)
                bits.put(64 - high, 6)
                bits.put(high - low - 1, 6)
            low, high = window
            bits.put(xor >> low, high - low)
        previous, old, prev_delta = time, value, delta
    return seal(HEADER.pack(b'B', len(records), bits.length) + bits.finish())


def block_header(data, offset):
    tag, count, length = HEADER.unpack_from(data)
    require(tag == b'B', 'block_tag', offset)
    require(1 <= count <= BLOCK, 'block_count', offset + 1)
    minimum = 128 if count == 1 else 192 + 2 * (count - 2)
    maximum = 128 + (count - 1) * 145
    require(minimum <= length <= maximum and (count != 1 or length == 128),
            'block_bits', offset + 3)
    return count, length, HEADER.size + (length + 7) // 8 + 4


def decode_block(data, offset, previous=None):
    count, length, _ = block_header(data, offset)
    payload = data[HEADER.size:-4]
    base = offset + HEADER.size
    check_crc(data, offset)
    require(not payload[-1] & ((1 << (-length % 8)) - 1), 'padding', base + len(payload) - 1)
    bits = BitsIn(payload, length, base)
    time, value = signed(bits.take(64), 64), bits.take(64)
    first = time
    if previous is not None:
        difference(time, previous, base)
    raw = bytearray(RECORD.pack(time, value))
    window = None
    delta = 0
    for index in range(1, count):
        time_offset = base + bits.pos // 8
        if index == 1:
            delta = bits.take(63)
        elif bits.take(1):
            width = 7 if not bits.take(1) else (64 if bits.take(1) else 16)
            change = signed(bits.take(width), width)
            require(time_width(change) == width, 'time_code', time_offset)
            delta += change
        require(1 <= delta <= MAX_TIME, 'time_difference', time_offset)
        time += delta
        require(time <= MAX_TIME, 'time_overflow', time_offset)
        value_offset = base + bits.pos // 8
        if bits.take(1):
            if not bits.take(1):
                require(window is not None, 'undefined_window', value_offset)
                low, high = window
                word = bits.take(high - low)
                require(word != 0, 'zero_xor', value_offset)
            else:
                high = 64 - bits.take(6)
                width = bits.take(6) + 1
                low = high - width
                require(low >= 0, 'window_bounds', value_offset)
                word = bits.take(width)
                require(word.bit_length() == width and word & 1, 'window_edges', value_offset)
                require(not window or low < window[0] or high > window[1],
                        'window_reuse', value_offset)
                window = low, high
            value ^= word << low
        raw.extend(RECORD.pack(time, value))
    require(bits.pos == length, 'extra_bits', base + bits.pos // 8)
    return bytes(raw), first, time


class _Session:
    def __init__(self, receiver):
        self._busy = False
        self.reset(receiver)

    def reset(self, receiver):
        self._guard()
        if not callable(receiver):
            self.state = 'failed'
            raise TypeError('receiver must be callable')
        self.receiver = receiver
        self.state = 'open'
        self.offset = self.received = self.total = 0
        self.entries = []
        self.buffer = bytearray()
        self.previous = None
        self._reset()

    def _guard(self):
        if self._busy:
            self.state = 'failed'
            raise FormatError('reentry', self.offset)

    def _run(self, operation, *args):
        self._guard()
        require(self.state == 'open', 'session_state', self.offset)
        self._busy = True
        try:
            return operation(*args)
        except BaseException:
            self.state = 'failed'
            raise
        finally:
            self._busy = False

    def feed(self, data):
        self._run(self._feed, data)

    def finish(self):
        def finish_stream():
            self._finish()
            self.state = 'finished'
            return self.total
        return self._run(finish_stream)

    def _publish(self, data):
        try:
            self.receiver(data)
        except Exception as error:
            raise FormatError('receiver', self.offset) from error
        require(self.state == 'open', 'reentry', self.offset)

    def _feed(self, data):
        incoming = memoryview(data).cast('B')
        while incoming:
            take = min(len(incoming), self.need - len(self.buffer), self.limit - self.received)
            require(take > 0, self._excess(), self.received)
            self.buffer.extend(incoming[:take])
            incoming = incoming[take:]
            self.received += take
            if len(self.buffer) == self.need:
                self._consume()

    def _excess(self):
        return 'input_limit'


class Encoder(_Session):
    limit = MAX_RAW

    def _reset(self):
        self.need = RECORD.size
        self.records = []
        self.written = 0

    def _write(self, data):
        require(self.written + len(data) <= MAX_FILE, 'container_limit', self.offset)
        self._publish(data)
        self.written += len(data)

    def _consume(self):
        time, value = RECORD.unpack(self.buffer)
        if self.previous is not None:
            difference(time, self.previous, self.offset)
        self.previous = time
        self.records.append((time, value))
        self.buffer.clear()
        self.total += 1
        self.offset += RECORD.size
        if len(self.records) == BLOCK:
            self._flush()

    def _flush(self):
        if not self.written:
            self._write(MAGIC)
        if self.records:
            data = encode_block(self.records)
            self.entries.append((self.written, len(data), len(self.records),
                                 self.records[0][0], self.records[-1][0]))
            self._write(data)
            self.records.clear()

    def _finish(self):
        require(not self.buffer, 'truncated_record', self.received)
        self._flush()
        directory = seal(b'D' + U32.pack(len(self.entries)) +
                         b''.join(ENTRY.pack(*entry) for entry in self.entries))
        start = self.written
        self._write(directory)
        self._write(seal(TAIL.pack(b'E', start, len(directory), self.total)))


class Decoder(_Session):
    limit = MAX_FILE

    def _reset(self):
        self.phase = 'magic'
        self.need = 4
        self.directory_offset = self.directory_size = 0

    def _excess(self):
        return 'trailing_bytes' if self.phase == 'eof' else 'input_limit'

    def _consume(self):
        data, offset = self.buffer, self.offset
        phase = self.phase
        if phase == 'magic':
            if data != MAGIC:
                mismatch = next(i for i, word in enumerate(data) if word != MAGIC[i])
                raise FormatError('magic', mismatch)
        elif phase == 'tag':
            if data == b'B':
                require(len(self.entries) < MAX_BLOCKS, 'block_limit', offset)
                require(not self.entries or self.entries[-1][2] == BLOCK, 'short_block', offset)
                self.phase, self.need = 'header', HEADER.size
            elif data == b'D':
                self.phase, self.need = 'directory_header', 5
            else:
                raise FormatError('tag', offset)
            return
        elif phase == 'header':
            count, _, length = block_header(data, offset)
            require(self.total + count <= MAX_RECORDS and (self.total + count) * RECORD.size <= MAX_RAW,
                    'output_limit', offset + 1)
            require(offset + length <= MAX_FILE, 'input_limit', offset + 3)
            self.phase, self.need = 'block', length
            return
        elif phase == 'block':
            raw, first, last = decode_block(data, offset, self.previous)
            count = len(raw) // RECORD.size
            self._publish(raw)
            self.entries.append((offset, len(data), count, first, last))
            self.previous = last
            self.total += count
        elif phase == 'directory_header':
            count = U32.unpack_from(data, 1)[0]
            require(count <= MAX_BLOCKS, 'directory_limit', offset + 1)
            require(count == len(self.entries), 'directory_count', offset + 1)
            length = 9 + count * ENTRY.size
            require(offset + length + TAIL.size + 4 <= MAX_FILE, 'input_limit', offset + 1)
            self.phase, self.need = 'directory', length
            return
        elif phase == 'directory':
            check_crc(data, offset)
            for index, entry in enumerate(self.entries):
                start = 5 + index * ENTRY.size
                actual = ENTRY.unpack_from(data, start)
                for a, b, field in zip(actual, entry, (0, 8, 12, 14, 22)):
                    require(a == b, 'directory_entry', offset + start + field)
            self.directory_offset, self.directory_size = offset, len(data)
            self._advance('tail', TAIL.size + 4)
            return
        elif phase == 'tail':
            check_tail(data, offset)
            _, start, size, total = TAIL.unpack_from(data)
            require(start == self.directory_offset, 'tail_directory', offset + 1)
            require(size == self.directory_size, 'tail_directory', offset + 9)
            require(total == self.total, 'tail_count', offset + 13)
            self._advance('eof', 0)
            return
        self._advance('tag', 1)

    def _advance(self, phase, need):
        self.offset += len(self.buffer)
        self.buffer.clear()
        self.phase, self.need = phase, need

    def _finish(self):
        require(self.phase == 'eof', 'truncated', self.received)


def check_tail(data, offset):
    require(data[0:1] == b'E', 'tail_tag', offset)
    check_crc(data, offset)


def stream(source, session, chunk_size=CHUNK, observe=None):
    """Drive a session until EOF and poison it on source failure."""
    session._guard()
    try:
        require(session.state == 'open', 'session_state', session.offset)
        require(1 <= chunk_size <= CHUNK, 'chunk_size', session.received)
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                require(chunk == b'', 'read', session.received)
                return session.finish()
            require(len(chunk) <= chunk_size, 'read', session.received)
            if observe is not None:
                observe(chunk)
            session.feed(chunk)
    except OSError as error:
        session.state = 'failed'
        raise FormatError('read', session.received) from error
    except BaseException:
        session.state = 'failed'
        raise


def read_at(source, offset, length):
    source.seek(offset)
    data = bytearray()
    while len(data) < length:
        chunk = source.read(min(CHUNK, length - len(data)))
        require(bool(chunk), 'truncated', offset + len(data))
        require(len(chunk) <= length - len(data), 'read', offset + len(data))
        data.extend(chunk)
    return data


def read_block(source, index):
    """Read one block from a stable seekable binary source."""
    size = source.seek(0, 2)
    require(size <= MAX_FILE, 'input_limit', MAX_FILE)
    magic = read_at(source, 0, 4)
    for i, (actual, expected) in enumerate(zip(magic, MAGIC)):
        require(actual == expected, 'magic', i)
    require(size >= 4 + 9 + TAIL.size + 4, 'truncated', size)
    tail_offset = size - TAIL.size - 4
    trailer = read_at(source, tail_offset, TAIL.size + 4)
    check_tail(trailer, tail_offset)
    _, start, length, total = TAIL.unpack_from(trailer)
    require(4 <= start <= tail_offset - 9, 'tail_directory', tail_offset + 1)
    require(9 <= length <= 9 + MAX_BLOCKS * ENTRY.size and start + length == tail_offset,
            'tail_directory', tail_offset + 9)
    require(total <= MAX_RECORDS and total * RECORD.size <= MAX_RAW, 'output_limit', tail_offset + 13)
    directory = read_at(source, start, length)
    require(directory[0:1] == b'D', 'directory_tag', start)
    count = U32.unpack_from(directory, 1)[0]
    require(count <= MAX_BLOCKS and length == 9 + count * ENTRY.size, 'directory_count', start + 1)
    check_crc(directory, start)
    expected, records, previous = 4, 0, None
    chosen = None
    for i in range(count):
        pos = 5 + i * ENTRY.size
        offset, length, samples, first, last = ENTRY.unpack_from(directory, pos)
        require(offset == expected, 'directory_entry', start + pos)
        require(HEADER.size + 20 <= length <= HEADER.size + (MAX_BITS + 7) // 8 + 4
                and offset + length <= start, 'directory_entry', start + pos + 8)
        require(1 <= samples <= BLOCK and (i == count - 1 or samples == BLOCK),
                'directory_entry', start + pos + 12)
        require(samples - 1 <= last - first <= (samples - 1) * MAX_TIME,
                'directory_entry', start + pos + 22)
        if previous is not None:
            difference(first, previous, start + pos + 14)
        actual_count, _, actual_length = block_header(read_at(source, offset, HEADER.size), offset)
        require(actual_length == length, 'directory_entry', start + pos + 8)
        require(actual_count == samples, 'directory_entry', start + pos + 12)
        if i == index:
            chosen = offset, length, first, last, pos
        previous, expected = last, offset + length
        records += samples
    require(expected == start, 'directory_coverage', start)
    require(records == total, 'tail_count', tail_offset + 13)
    require(chosen is not None, 'block_index', start + 1)
    offset, length, first, last, pos = chosen
    raw, actual_first, actual_last = decode_block(read_at(source, offset, length), offset)
    require(first == actual_first, 'directory_entry', start + pos + 14)
    require(last == actual_last, 'directory_entry', start + pos + 22)
    return raw


# Multi-window sparse export (CLI subcommand ``windows``); see windows.py.
from .windows import (  # noqa: E402,F401
    WINDOW_ALIASES,
    WINDOW_LIMIT,
    export_windows,
    extract_windows,
    parse_endpoint,
    read_windows,
    validate_windows,
    window_intersects_span,
    windows_from_options,
)
