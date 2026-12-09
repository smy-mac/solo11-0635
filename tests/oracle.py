"""Independent TXS1 interpreter, using lists of individual bits."""
from struct import pack, unpack_from
from zlib import crc32


def segment(data):
    return data + pack('<I', crc32(data))


def reference(rows):
    output = b'TXS1'
    directory = []
    for start in range(0, len(rows), 256):
        group = rows[start:start + 256]
        bits = []

        def put(word, width):
            bits.extend(int(c) for c in format(word % (2**width), f'0{width}b'))

        t, v = group[0]
        put(t, 64)
        put(v, 64)
        window = None
        previous_gap = None
        for time, value in group[1:]:
            gap = time - t
            change = gap - (previous_gap or 0)
            if previous_gap is None:
                put(gap, 63)
            elif change == 0:
                put(0, 1)
            elif -64 <= change <= 63:
                put(2, 2)
                put(change, 7)
            elif -32768 <= change <= 32767:
                put(6, 3)
                put(change, 16)
            else:
                put(7, 3)
                put(change, 64)
            word = format(v ^ value, '064b')
            if '1' not in word:
                put(0, 1)
            else:
                left, right = word.index('1'), word.rindex('1') + 1
                if window and window[0] <= left and right <= window[1]:
                    put(2, 2)
                else:
                    put(3, 2)
                    put(left, 6)
                    put(right - left - 1, 6)
                    window = left, right
                bits.extend(map(int, word[slice(*window)]))
            t, v, previous_gap = time, value, gap
        n = len(bits)
        bits.extend([0] * (-n % 8))
        payload = bytes(sum(bit * 2**(7 - j) for j, bit in enumerate(bits[k:k+8]))
                        for k in range(0, len(bits), 8))
        block = segment(pack('<cHI', b'B', len(group), n) + payload)
        directory.append(pack('<QIHqq', len(output), len(block), len(group), group[0][0], t))
        output += block
    index = segment(pack('<cI', b'D', len(directory)) + b''.join(directory))
    return output + index + segment(pack('<cQIQ', b'E', len(output), len(index), len(rows)))


def interpret(data):
    assert data[:4] == b'TXS1'
    position = 4
    rows = []
    while data[position:position+1] == b'B':
        count, used = unpack_from('<HI', data, position + 1)
        stop = position + 7 + (used + 7) // 8
        assert crc32(data[position:stop]) == unpack_from('<I', data, stop)[0]
        bits = iter([int(c) for byte in data[position + 7:stop] for c in f'{byte:08b}'][:used])

        def get(width, signed=False):
            digits = [next(bits) for _ in range(width)]
            return sum(bit * 2**(width - i - 1) for i, bit in enumerate(digits)) - (
                2**width if signed and digits[0] else 0)

        t, v = get(64, True), get(64)
        rows.append((t, v))
        for i in range(1, count):
            if i == 1:
                gap = get(63)
            elif get(1):
                gap += get(7 if not get(1) else (64 if get(1) else 16), True)
            t += gap
            if get(1):
                if get(1):
                    left, width = get(6), get(6) + 1
                v ^= get(width) * 2**(64 - left - width)
            rows.append((t, v))
        assert next(bits, None) is None
        position = stop + 4
    return rows
