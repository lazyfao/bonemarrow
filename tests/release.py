# SPDX-License-Identifier: Apache-2.0
"""Model-free release checks, including the production row assembly and importer."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import build
import chat
import model


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Release(unittest.TestCase):
    def test_tables(self):
        for size in model.MODELS:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                build.headers(size,out)
                d = json.loads((build.ROOT/'profiles'/size/'directory.json').read_bytes())
                self.assertEqual(d['role_end'], model.MODELS[size][0])
                self.assertEqual(d['file_bytes'], d['role_end'])
                self.assertFalse(d['unreferenced'])
                with self.assertRaises(ValueError):
                    build.build(size,out/'text_model.h',out)

    def test_exact_rows(self):
        # Use the scalar-format build as a second implementation of the two fast paths.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            libs = []
            for kind,flags in [('ordinary',[]), ('fast',['-DMW_Q8_FUSED','-DMW_Q6_AVX2'])]:
                target = tmp/(kind+'.so')
                subprocess.run(['nasm','-felf64',*flags,'src/numeric.asm','-o',tmp/'num.o'],check=True)
                subprocess.run(['gcc','-shared','-fPIC','-Wl,-z,noexecstack','-Isrc','tests/row.c',tmp/'num.o','-o',target],check=True)
                fn = C.CDLL(str(target)).row
                fn.argtypes = [C.c_int,C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
                libs.append(fn)
            for q, stride, n, scale in [(8,34,32,0),(14,210,256,208)]:
                for count in (1,3,3072//n):
                    x = struct.pack('<%df'%(n*count), *[(i%23-11)/7 for i in range(n*count)])
                    data = bytearray((i*37+11)%256 for i in range(stride*count))
                    for j in range(count):
                        struct.pack_into('<H',data,j*stride+scale,[0xbc00,1,0x3811][j%3])
                    for bad in (None,count-1,0):
                        if bad is not None:
                            struct.pack_into('<H',data,bad*stride+scale,0x7c01)
                        results = []
                        for fn in libs:
                            scratch, dest = C.create_string_buffer(1024), C.c_double(123)
                            code = fn(q,bytes(data),x,count,scratch,C.byref(dest))
                            self.assertEqual(code, 0 if bad is None else -2)
                            results.append((scratch.raw, bytes(dest)))
                        self.assertEqual(*results)

    def test_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = [root/str(i) for i in range(3)]
            raw = [b'first',b'second123',b'third4567']
            for path,b in zip(inputs,raw):
                path.write_bytes(b)
            spec = [(len(b),0,None,sha(b)) for b in raw]
            plan = {'ranges':[{'skip':i} for i in (5,6,5)]}
            with patch.object(model.oversized,'prepare',return_value=(b'hd',plan)), patch.object(model.oversized,'PARTS',spec), patch.object(model,'LARGE',(9,sha(b'hd1234567'))):
                dest = root/'large'
                model.pack('122',inputs,dest)
                self.assertEqual(dest.read_bytes(),b'hd1234567'+bytes(503))
                with self.assertRaises(FileExistsError):
                    model.pack('122',inputs,dest)
                inputs[2].write_bytes(b'third456X')
                with self.assertRaises(ValueError):
                    model.pack('122',inputs,root/'bad')
                self.assertFalse((root/'bad').exists())
            with patch.object(model,'SMALL',(5,sha(raw[0]))):
                model.pack('35',inputs[:1],root/'small')
                self.assertEqual((root/'small').read_bytes(),b'first'+bytes(507))
            self.assertEqual(model.padded(model.LARGE[0]),76536964608)
            self.assertEqual(model.padded(model.SMALL[0]),22016023552)

    def test_guest(self):
        for name,ram in [('122','45056'),('35','8192')]:
            with tempfile.TemporaryDirectory() as tmp, patch.object(chat,'ROOT',Path(tmp)), patch.dict(chat.MODELS,{name:(511,'dummy')}):
                root = Path(tmp)
                folder = root/'build'/name
                folder.mkdir(parents=True)
                (folder/'BOOTX64.EFI').write_bytes(b'test')
                (folder/'OFL.txt').write_bytes(b'test')
                disk = root/'two,words image'
                disk.write_bytes(bytes(511))
                with self.assertRaises(ValueError):
                    chat.launch(name,disk,root)
                disk.write_bytes(bytes(512))
                cmd = chat.launch(name,disk,root)
                self.assertEqual(cmd[cmd.index('-m')+1],ram)
                self.assertIn('q35,accel=kvm',cmd)
                self.assertNotIn('-debugcon',cmd)
                block = json.loads(cmd[cmd.index('-blockdev')+1])
                self.assertTrue(block['read-only'] and block['file']['read-only'])
                self.assertEqual(block['file']['filename'],str(disk))
                # Let QEMU parse all devices without KVM or starting any guest CPU.
                cmd[cmd.index('q35,accel=kvm')]='q35,accel=tcg'
                cmd[cmd.index('-cpu')+1]='max,pdpe1gb=off,x2apic=off'
                cmd[cmd.index('-m')+1]='256'
                run = subprocess.run(cmd+['-display','none','-S','-qmp','stdio'],text=True,input='{"execute":"qmp_capabilities"}\n{"execute":"quit"}\n',capture_output=True,timeout=15)
                self.assertEqual(run.returncode,0,run.stderr)
                self.assertEqual(sum('return' in json.loads(row) for row in run.stdout.splitlines()),2)


if __name__ == '__main__':
    unittest.main()
