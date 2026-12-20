"""Test-only independent coordinate equations; extracted unchanged from the
original numerical home so both consumers use the same exact oracle.
"""
from fractions import Fraction as F
import struct

LAYOUT = {8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210)}

def half(bits):
    sign, exponent, mantissa = (-1 if bits >> 15 else 1), (bits >> 10) & 31, bits & 1023
    if exponent == 31:
        raise ValueError("nonfinite scale")
    return sign * F(mantissa if not exponent else 1024 + mantissa) * F(2) ** (-24 if not exponent else exponent - 25)


def reference(kind, raw):
    count, size = LAYOUT[kind]
    if len(raw) != size:
        raise ValueError("not one exact block")
    if kind == 8:
        d = half(int.from_bytes(raw[:2], 'little'))
        return [d * q for q in struct.unpack('32b', raw[2:])]
    d = half(int.from_bytes(raw[208:210] if kind == 14 else raw[:2], 'little'))
    if kind == 14:
        out = []
        # Independent coordinate traversal: chunk, lane, two-bit plane -> dst.
        for index in range(count):
            chunk, local = divmod(index, 128)
            plane, lane = divmod(local, 32)
            low_byte = raw[64 * chunk + 32 * (plane % 2) + lane]
            low = (low_byte // (16 if plane >= 2 else 1)) % 16
            high = (raw[128 + 32 * chunk + lane] // 4 ** plane) % 4
            scale = int.from_bytes(raw[192 + index // 16:193 + index // 16], 'little', signed=True)
            out.append(d * scale * (low + 16 * high - 32))
        return out
    dm = half(int.from_bytes(raw[2:4], 'little'))
    # Expand the eight pairs before visiting quant bytes (not native loop order).
    scales = raw[4:16]
    ds = [s % 64 for s in scales[:4]] + [scales[j + 8] % 16 + 16 * (scales[j] // 64) for j in range(4)]
    ms = [s % 64 for s in scales[4:8]] + [scales[j + 8] // 16 + 16 * (scales[j + 4] // 64) for j in range(4)]
    out = []
    for index in range(count):
        group, lane = divmod(index, 32)
        byte = raw[(16 if kind == 12 else 48) + 32 * (group // 2) + lane]
        q = byte % 16 if group % 2 == 0 else byte // 16
        if kind == 13:
            q += 16 * ((raw[16 + lane] // 2 ** group) % 2)
        out.append(d * ds[group] * q - dm * ms[group])
    return out
