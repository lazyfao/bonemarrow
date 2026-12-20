#!/usr/bin/env python3
"""Execute the NASM proof against independent, coordinate-based exact equations.

No models/network/devices. Serialized test-only source blocks, not quantizers.
Reference follows the format facts in FIRST_PROOF; it does not call native code.
Use --library for an already built shared object. Hard failure, never skip on ISA.
"""
import argparse
import ctypes as C
from quant_equations import half, reference, LAYOUT
from fractions import Fraction as F
import hashlib
import importlib.util
import io
import mmap
import json
import math
from pathlib import Path
import random
import struct
import unittest

LIB = None



def fixture(kind, seed):
    rng = random.Random(seed)
    raw = bytearray(rng.randrange(256) for _ in range(LAYOUT[kind][1]))
    # Dyadic positive/negative/subnormal/zero scales, including extreme finite.
    choices = [0, 0x8000, 1, 0x8001, 0x0400, 0x2000, 0x3400, 0x3c00, 0xbc00, 0x7bff]
    at = 208 if kind == 14 else 0
    raw[at:at+2] = struct.pack('<H', choices[seed % len(choices)])
    if kind in (12, 13):
        raw[2:4] = struct.pack('<H', choices[(seed + 3) % len(choices)])
    return bytes(raw)


def decode(kind, raw):
    count = LAYOUT[kind][0]
    source = (C.c_ubyte * len(raw)).from_buffer_copy(raw)
    output = (C.c_float * (count + 2))(*([123456.0] * (count + 2)))
    # Deliberately unaligned destination by one float, surrounded by canaries.
    result = LIB.mw_decode_block(kind, source, len(raw), C.byref(output, 4), count)
    if result != 0:
        raise RuntimeError(f"native decode refused {kind}: {result}")
    assert output[0] == output[-1] == 123456.0
    return list(output)[1:-1]


class NumericTests(unittest.TestCase):
    def test_all_coordinates_random_and_extreme_scales(self):
        for kind in LAYOUT:
            for seed in range(32):
                with self.subTest(kind=kind, seed=seed):
                    raw = fixture(kind, seed)
                    for i, (actual, exact) in enumerate(zip(decode(kind, raw), reference(kind, raw))):
                        expected = float(exact)
                        self.assertTrue(math.isclose(actual, expected, rel_tol=3e-7, abs_tol=0), (kind, seed, i, actual, expected))

    def test_one_hot_dot_recovers_every_coordinate(self):
        for kind in LAYOUT:
            values = decode(kind, fixture(kind, 7))
            array = (C.c_float * len(values))(*values)
            for i, value in enumerate(values):
                activation = (C.c_float * len(values))()
                activation[i] = 1
                self.assertEqual(LIB.mw_dot_scalar(array, activation, len(values)), value)
                self.assertEqual(LIB.mw_dot_avx2(array, activation, len(values)), value)

    def test_dot_tails_unaligned_multiblock_and_error_bound(self):
        rng = random.Random(491)
        for n in [0, 1, 7, 8, 9, 15, 17, 31, 32, 33, 255, 256, 257, 768]:
            a = (C.c_float * (n + 2))(*[rng.uniform(-2, 2) for _ in range(n + 2)])
            b = (C.c_float * (n + 2))(*[rng.uniform(-2, 2) for _ in range(n + 2)])
            expected = math.fsum(float(a[i+1]) * float(b[i+1]) for i in range(n))
            magnitude = math.fsum(abs(float(a[i+1]) * float(b[i+1])) for i in range(n))
            for name in ('mw_dot_scalar', 'mw_dot_avx2'):
                value = getattr(LIB, name)(C.byref(a, 4), C.byref(b, 4), n)
                self.assertLessEqual(abs(value - expected), max(1e-7, 2 * max(1, n) * 2 ** -24 * magnitude))
        for kind in LAYOUT:
            blocks = [fixture(kind, seed) for seed in [6, 7, 8]]
            weights = sum([decode(kind, raw) for raw in blocks], [])
            oracle = sum([reference(kind, raw) for raw in blocks], [])
            # Three source blocks, distinct scales and payloads; no padded row crossing.
            for start in range(0, len(weights), LAYOUT[kind][0]):
                self.assertEqual(weights[start:start+LAYOUT[kind][0]], [float(x) for x in oracle[start:start+LAYOUT[kind][0]]])

    def test_refusal_precedes_writes(self):
        for kind, (n, size) in LAYOUT.items():
            raw = fixture(kind, 7)
            src = (C.c_ubyte * size).from_buffer_copy(raw)
            out = (C.c_float * (n + 2))(*([71] * (n + 2)))
            for k, s, size_arg, dest, cap in [(99, src, size, out, n), (kind, src, size-1, out, n), (kind, src, size+1, out, n), (kind, src, size, out, n-1), (kind, None, size, out, n), (kind, src, size, None, n)]:
                self.assertEqual(LIB.mw_decode_block(k, s, size_arg, dest, cap), -1)
                self.assertEqual(list(out), [71] * (n+2))
            for at in ([208] if kind == 14 else ([0, 2] if kind in (12, 13) else [0])):
                for value in (0x7c00, 0xfc00, 0x7fff):
                    bad = bytearray(raw)
                    bad[at:at+2] = struct.pack('<H', value)
                    source = (C.c_ubyte * size).from_buffer_copy(bad)
                    self.assertEqual(LIB.mw_decode_block(kind, source, size, out, n), -2)
                    self.assertEqual(list(out), [71] * (n+2))

    def test_independently_hand_calculated_sparse_goldens(self):
        cases = [
            (8, {1:0x3c, 2:0x80, 3:0x7f}, {0:-128, 1:127}),
            (12, {1:0x3c, 3:0x38, 4:0x81, 5:2, 8:0xc3, 9:5, 12:0xa5, 16:0xa3, 80:5}, {0:1.5, 1:-1.5, 32:17.5, 128:156}),
            (13, {1:0x3c, 3:0x38, 4:0x81, 5:2, 8:0xc3, 9:5, 12:0xa5, 16:0x11, 48:0x73, 112:5}, {0:17.5, 32:11.5, 128:748}),
            (14, {0:0xa3, 64:7, 128:0xe4, 192:0x80, 193:0x7f, 194:0xff, 196:3, 198:4, 200:5, 209:0x3c}, {0:3712, 16:-4064, 32:16, 64:30, 96:64, 128:-125}),
        ]
        for kind, patches, expected in cases:
            raw = bytearray(LAYOUT[kind][1])
            for at, byte in patches.items():
                raw[at] = byte
            actual, oracle = decode(kind, raw), reference(kind, raw)
            for at, value in expected.items():
                self.assertEqual(actual[at], value, (kind, at))
                self.assertEqual(oracle[at], value, (kind, at, 'independent oracle'))

    def test_sysv_callee_saved_registers(self):
        abi = C.CDLL(str(Path(__file__).resolve().parents[1] / 'build/libmw_abi.so'))
        abi.mw_check_abi.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        abi.mw_check_abi.restype = C.c_int
        source = (C.c_ubyte * 210).from_buffer_copy(fixture(14, 7))
        out = (C.c_float * 256)()
        for fn, args in [(LIB.mw_numeric_supported, []),
                         (LIB.mw_decode_block, [14, C.addressof(source), 210, C.addressof(out), 256]),
                         (LIB.mw_decode_block, [99, 0, 0, 0, 0]),
                         (LIB.mw_dot_scalar, [C.addressof(out), C.addressof(out), 256]),
                         (LIB.mw_dot_avx2, [C.addressof(out), C.addressof(out), 256])]:
            argv = (C.c_uint64 * 6)(*(args + [0]*(6-len(args))))
            self.assertEqual(abi.mw_check_abi(C.cast(fn,C.c_void_p), argv), 0)

    def test_guard_pages_prevent_tail_and_block_overreads(self):
        libc = C.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
        page = mmap.PAGESIZE
        def guarded():
            obj = mmap.mmap(-1, page*2)
            addr = C.addressof(C.c_char.from_buffer(obj))
            if libc.mprotect(addr+page, page, 0):
                obj.close()
                raise OSError(C.get_errno(), 'mprotect')
            return obj, addr+page
        a, end_a = guarded()
        b, end_b = guarded()
        try:
            for kind,(n,size) in LAYOUT.items():
                raw = fixture(kind,7)
                C.memmove(end_a-size,raw,size)
                self.assertEqual(LIB.mw_decode_block(kind,end_a-size,size,end_b-4*n,n),0)
            for n in [0,1,7,8,9,31,32,33,255,256,257]:
                values = (C.c_float*n)(*([1]*n))
                C.memmove(end_a-4*n,values,4*n)
                C.memmove(end_b-4*n,values,4*n)
                for name in ('mw_dot_scalar','mw_dot_avx2'):
                    self.assertEqual(getattr(LIB,name)(end_a-4*n,end_b-4*n,n),n)
        finally:
            a.close()
            b.close()

    def test_tiny_gguf_directory_to_three_block_rows_to_dot(self):
        path = Path(__file__).resolve().parents[1] / 'tools/gguf_census.py'
        spec = importlib.util.spec_from_file_location('mw_census',path)
        census = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(census)
        for kind,(n,size) in LAYOUT.items():
            name = b'tiny.weight'
            header = b'GGUF'+struct.pack('<IQQ',3,1,0)+struct.pack('<Q',len(name))+name
            header += struct.pack('<IQQIQ',2,n*3,2,kind,0)
            payload = b''.join(fixture(kind,i) for i in range(6))
            stream = io.BytesIO(header+b'\x00'*((-len(header))%32)+payload)
            table = census.parse_header(stream)
            tensor = table['tensors'][0]
            self.assertEqual(tensor['bytes'],len(payload))
            stream.seek(table['data_offset']+tensor['offset'])
            for row in range(2):
                raws = [stream.read(size) for _ in range(3)]
                weights = sum([decode(kind,raw) for raw in raws],[])
                oracle = sum([reference(kind,raw) for raw in raws],[])
                activation = [(-1 if i%2 else 1)*(i%7)/8 for i in range(n*3)]
                want = float(sum((w*F(x) for w,x in zip(oracle,activation)),F()))
                aa,bb = (C.c_float*len(weights))(*weights),(C.c_float*len(weights))(*activation)
                magnitude = sum(abs(float(w)*x) for w,x in zip(oracle,activation))
                for function in (LIB.mw_dot_scalar,LIB.mw_dot_avx2):
                    self.assertLessEqual(abs(function(aa,bb,len(weights))-want), max(1e-7,2*len(weights)*2**-24*magnitude))

    def test_q8_all_half_encodings(self):
        src = (C.c_ubyte * 34)()
        out = (C.c_float * 32)()
        src[2] = 1
        for bits in range(65536):
            src[0], src[1] = bits & 255, bits >> 8
            result = LIB.mw_decode_block(8, src, 34, out, 32)
            if bits & 0x7c00 == 0x7c00:
                self.assertEqual(result, -2)
            else:
                self.assertEqual(result, 0)
                self.assertEqual(out[0], float(half(bits)))


def main():
    global LIB
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    args = parser.parse_args()
    LIB = C.CDLL(str(args.library.resolve()))
    LIB.mw_numeric_supported.restype = C.c_int
    if not LIB.mw_numeric_supported():
        parser.error('required AVX2/FMA/F16C/OS YMM state unavailable; numerical proof NOT RUN')
    LIB.mw_decode_block.argtypes = [C.c_uint32, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
    LIB.mw_decode_block.restype = C.c_int
    for name in ('mw_dot_scalar', 'mw_dot_avx2'):
        fn = getattr(LIB, name)
        fn.argtypes, fn.restype = [C.c_void_p, C.c_void_p, C.c_size_t], C.c_float
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NumericTests))
    print(json.dumps({'kind': 'TINY_NATIVE_NUMERIC_PROOF_NOT_MODEL_PARITY', 'tests': result.testsRun, 'success': result.wasSuccessful(), 'library_sha256': hashlib.sha256(args.library.read_bytes()).hexdigest(), 'source_types': list(LAYOUT)}))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
