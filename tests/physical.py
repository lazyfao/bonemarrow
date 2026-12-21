#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the physical profile offline: fake firmware on the host, then OVMF in QEMU.

No model, drive or machine access. Without --image only the scripted console
runs under OVMF; with it the built image is booted against empty stand-in
drives to see which one it accepts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import build as vm
import physical

# A 300000-byte image with odd offsets: three fixed spans, two layers of four experts.
SPANS = [(101, 700), (60001, 2000), (299667, 333)]
LAYERS = [((20001, 1000, 12), (30003, 1000, 12), (40007, 1500, 13)),
          ((120011, 900, 12), (130013, 1100, 12), (140017, 1300, 13))]
EXPERTS = 4


def case():
    """The documented digests, stated with hashlib rather than the image's own SHA-256."""
    data = bytearray((((i ^ 0x5555)*0x9e3779b97f4a7c15) >> 56) & 255 for i in range(300000))
    data[:16] = b'GGUF' + struct.pack('<IQ', 3, 5)
    sha = lambda b: hashlib.sha256(b).digest()
    fixed = bytes(32)
    for off, n in SPANS:
        fixed = sha(fixed + sha(data[off:off+n]))
    experts = []
    for roles in LAYERS:
        for e in range(EXPERTS):
            a = bytes(32)
            for off, n, _ in roles:
                plane = data[off+e*n:off+(e+1)*n]
                # Seven segments [n*j/7, n*(j+1)/7), as the 122B checksums are defined.
                a = sha(a + sha(b''.join(sha(plane[n*j//7:n*(j+1)//7]) for j in range(7))))
            experts.append(a)
    large = bytes(range(256))*(6*4096) + b'x'*63
    staged = bytes(32)
    for span in [large, large[::-1]]:
        staged = sha(staged + sha(span))
    row = lambda d: '{'+','.join(map(str, d))+'}'
    role = lambda r: '{%d,%d,%d,0,0,EXPERTS}' % r
    return '\n'.join([
        'enum { FILE_BYTES=300000, LAYERS=%d, EXPERTS=%d, SPANS=%d };' % (len(LAYERS), EXPERTS, len(SPANS)),
        'static const MwLayerRoles layers[LAYERS]={',
        *['{.gate_exps=%s,.up_exps=%s,.down_exps=%s},' % tuple(map(role, roles)) for roles in LAYERS], '};',
        'static const MwStreamSpan spans[SPANS]={'+','.join('{%d,%d}' % s for s in SPANS)+'};',
        'static const uint8_t staged_sha[32]='+row(staged)+';',
        'static const uint8_t fixed_sha[32]='+row(fixed)+';',
        'static const uint8_t expert_sha[][32]={'+','.join(map(row, experts))+'};', ''])


def host(out):
    vm.run('gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-Isrc',
           'tests/efi_queue.c', 'src/efi_source.c', '-o', out/'queue')
    print(vm.run(out/'queue'), end='')
    physical.headers(out)
    (out/'physical_case.h').write_text(case())
    objects = []
    for name in ('src/numeric', 'src/dense_math', 'src/hybrid_math', 'vendor/llm-asm/math'):
        obj = out/(Path(name).name+'.o')
        flags = vm.VENDOR if name.endswith('/math') else ['-DMW_Q6_AVX2', '-DMW_Q8_FUSED'] if name == 'src/numeric' else []
        vm.run('nasm', '-Werror', '-felf64', *flags, name+'.asm', '-o', obj)
        objects.append(obj)
    workers = out/'workers'
    vm.run('gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-no-pie', '-pthread', '-ffp-contract=off', '-fshort-wchar',
           '-Wl,--wrap=mw_gguf_matvec_range', '-Isrc', *physical.MODE, '-DMW_PHYSICAL_TEST',
           'tests/worker_host.c', 'src/efi_workers.c', 'src/gguf_math.c', 'src/image_sha256.c',
           *objects, '-lm', '-o', workers)
    subprocess.run([workers], check=True, timeout=90)
    exe = out/'physical'
    vm.run('gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-no-pie', '-mf16c', '-ffp-contract=off',
           '-fshort-wchar', '-funroll-loops', '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
           '-Wl,--wrap=mw_text_step,--wrap=mw_text_advance,--wrap=mw_stream_load',
           '-Isrc', '-I'+str(out), *physical.MODE, '-DMW_PHYSICAL_TEST=1',
           'tests/physical_host.c', 'src/efi_workers.c', 'src/efi_source.c', 'src/efi_screen.c', 'src/local_chat.c', 'src/stream_read.c',
           'src/image_sha256.c', 'src/text_cycle_probe.c', 'src/text_owner.c', 'src/text_math.c', 'src/gguf_math.c',
           *objects, '-lm', '-o', exe)
    print(vm.run(exe), end='')


def frame():
    """The physical loop must send the model exactly the VM's chat frame and stops."""
    def parts(path):
        text = (ROOT/path).read_text()
        return (re.search(r'static const uint32_t stops\[\]=.*', text).group(0).strip(),
                re.search(r'static int terminal_encode\(.*?\n}\n', text, re.S).group(0))
    stops, encode = parts('src/native_text.c')
    # The VM passes its payload; here the same objects are file-scope.
    for old, new in (('MwNativeTextPayload *p,', ''), ('p->owner.', 'owner.'),
                     ('&p->live_input', '&input'), ('&p->live_codec', '&codec')):
        encode = encode.replace(old, new)
    if (stops, encode) != parts('src/physical.c'):
        raise SystemExit('chat frame differs from src/native_text.c')
    print('chat frame: stops, role template and marker check identical to the VM loop')


class Guest:
    """One OVMF boot from a FAT directory. Firmware console on a pipe, QMP on another."""
    def __init__(self, image, root, *drives, memory=512):
        boot = root/'esp/EFI/BOOT'
        boot.mkdir(parents=True)
        shutil.copyfile(image, boot/'BOOTX64.EFI')
        shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', root/'vars.fd')
        self.root = root
        self.serial = root/'serial.txt'
        self.p = subprocess.Popen(
            ['qemu-system-x86_64', '-machine', 'q35,accel=tcg', '-cpu', 'max,pdpe1gb=off', '-m', str(memory),
             '-nodefaults', '-device', 'VGA,addr=02.0', '-nic', 'none', '-no-reboot', '-display', 'none',
             '-serial', 'file:'+str(self.serial), '-monitor', 'none', '-qmp', 'stdio',
             '-drive', 'if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd',
             '-drive', f'if=pflash,format=raw,file={root}/vars.fd',
             '-drive', f'if=none,id=boot,format=raw,readonly=on,file=fat:{root}/esp',
             '-device', 'virtio-blk-pci,drive=boot,addr=03.0,bootindex=1', *drives],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.qmp(None)
        self.qmp('qmp_capabilities')

    def qmp(self, name, **args):
        if name:
            self.p.stdin.write((json.dumps(dict(execute=name, arguments=args))+'\n').encode())
        while select.select([self.p.stdout], [], [], 20)[0]:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('QEMU exited')
            reply = json.loads(line)
            if 'event' not in reply:
                if name and 'return' not in reply:
                    raise RuntimeError(reply)
                return reply
        raise TimeoutError('QMP')

    def keys(self, *codes):
        for code in codes:
            self.qmp('send-key', keys=[dict(type='qcode', data=k) for k in code.split('+')], **{'hold-time': 20})
            time.sleep(.12)

    def screen(self):
        path = self.root/'screen.ppm'
        self.qmp('screendump', filename=str(path))
        kind, size, depth, rgb = path.read_bytes().split(b'\n', 3)
        w, h = map(int, size.split())
        assert kind == b'P6' and depth == b'255'
        return w, h, rgb

    def said(self, text, seconds=90):
        """Firmware mirrors its text console to the serial port."""
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            seen = re.sub(rb'\x1b\[[0-9;=]*[A-Za-z]', b'', self.serial.read_bytes() if self.serial.exists() else b'')
            if text.encode() in seen:
                return seen.decode('latin1')
            if self.p.poll() is not None:
                break
            time.sleep(.2)
        raise TimeoutError(text, seen[-512:])

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            self.p.wait(timeout=10)


def reader(out):
    """Exercise optional Block I/O 2 and actual event lifetimes under OVMF."""
    image = out/'reader.EFI'
    vm.run(vm.CROSS+'gcc', *vm.FLAGS, '-mno-avx', '-mgeneral-regs-only', *physical.MODE,
           '-nostdlib', '-Wl,--subsystem,10,--entry,fixture,--image-base,0,--enable-reloc-section,--no-insert-timestamp',
           'tests/efi_read_fixture.c', 'src/efi_source.c', '-o', image)
    with tempfile.TemporaryDirectory(dir=out) as d:
        raw = Path(d)/'read.raw'
        raw.write_bytes(b'GGUF'+struct.pack('<IQ', 3, 5)+bytes(range(16, 256))+bytes(range(256))*(20*4096-1))
        guest = Guest(image, Path(d), '-drive', f'if=none,id=r,format=raw,readonly=on,file={raw}',
                      '-device', 'nvme,drive=r,serial=read-test,bootindex=2,mdts=5')
        try:
            log = guest.said('UEFI reader OK')
            print('OVMF 128 KiB MDTS: all available reader modes matched, queue sampled:', 'Q2 OK' in log)
        finally:
            guest.close()


def console(out):
    """The real editor through Graphics Output and firmware keys, scripted replies, then both exits."""
    font = out/'preview'
    font.mkdir(exist_ok=True)
    physical.console_font.bake(font)

    objects = []
    for name in ('numeric', 'dense_math', 'hybrid_math', 'efi_vector', 'math'):
        source = 'vendor/llm-asm/math.asm' if name == 'math' else f'src/{name}.asm'
        opts = vm.VENDOR if name == 'math' else ['-DMW_EFI_STREAM', '-DMW_Q6_AVX2', '-DMW_Q8_FUSED']
        obj = font/(name+'.obj')
        vm.run('nasm', *opts, '-Werror', '-fwin64', source, '-o', obj)
        objects.append(obj)
    for name in ('gguf_math', 'efi_workers', 'image_sha256'):
        obj = font/(name+'.obj')
        opts = [] if name == 'gguf_math' else ['-mgeneral-regs-only']
        vm.run(vm.CROSS+'gcc', *vm.FLAGS, '-mno-avx', *opts, *physical.MODE, '-c', f'src/{name}.c', '-o', obj)
        objects.append(obj)

    def link(name, *defines):
        image = out/name
        vm.run(vm.CROSS+'gcc', *vm.FLAGS, '-mno-avx', '-mgeneral-regs-only', *physical.MODE,
               *defines, '-I'+str(font), '-nostdlib',
               '-Wl,--subsystem,10,--entry,fixture,--image-base,0,--enable-reloc-section,--no-insert-timestamp',
               'tests/physical_fixture.c', 'src/local_chat.c', 'src/efi_screen.c', *objects, '-o', image)
        return image

    def pixel(shot, x, y):
        w, h, rgb = shot
        at = ((y+(h-768)//2)*w+x+(w-1024)//2)*3
        return rgb[at:at+3].hex()

    def until(guest, check, what):
        deadline = time.monotonic()+120
        while time.monotonic() < deadline:
            shot = guest.screen()
            if shot[0] >= 1024 and shot[1] >= 768 and check(shot):
                return shot
            time.sleep(.2)
        raise TimeoutError(what)

    def editor(shot):
        """Rows below the reply area. The artwork above them moves until the first prompt is sent."""
        w, h, rgb = shot
        return [rgb[((y+(h-768)//2)*w+(w-1024)//2)*3:][:3072] for y in range(577, 768)]

    ready = lambda s: pixel(s, 65, 545) == '86dbac' and pixel(s, 64, 577) == 'ffb279'
    busy = lambda s: pixel(s, 65, 545) == '82d6de'
    with tempfile.TemporaryDirectory(dir=out) as d:
        guest = Guest(link('console.EFI'), Path(d), '-smp', '3')
        try:
            guest.said('MP rows 3/3 match serial', 35)
            print('OVMF MP Services: 3/3 CPUs computed rows, Q8 and grouped Q4 match serial')
            w, h, rgb = until(guest, ready, 'editor')
            # Outside the centred picture the screen is the console's paper colour.
            assert rgb[:3].hex() == '141c25' and rgb[-3:].hex() == '141c25'
            guest.keys('ret')
            until(guest, lambda s: pixel(s, 65, 545) == 'ff967f', 'empty prompt refused')
            guest.keys('tab')
            draft = editor(until(guest, lambda s: pixel(s, 113+56*10, 600) == 'ffb279', 'example prompt'))
            guest.keys('home', 'x', 'left', 'delete', 'end', 'left', 'right')
            until(guest, lambda s: editor(s) == draft, 'insert, move and delete')
            guest.keys('f1')
            until(guest, lambda s: pixel(s, 64, 577) == '334351', 'help')
            guest.keys('esc')
            until(guest, lambda s: editor(s) == draft, 'help closed')
            guest.keys('ret')
            until(guest, busy, 'reply')
            until(guest, ready, 'answer')
            guest.keys('a', 'ret')
            until(guest, busy, 'second reply')
            guest.keys('esc')
            until(guest, ready, 'stopped')
            guest.keys('slash', *'clear', 'ret')
            until(guest, ready, 'cleared')
            guest.keys('slash', *'quit', 'ret')
            guest.said('BoneMarrow session ended.')
            print(f'console under OVMF at {w}x{h}: editor keys, help, reply, stop, clear and /quit returned to firmware')
        finally:
            guest.close()
    with tempfile.TemporaryDirectory(dir=out) as d:
        guest = Guest(link('idle.EFI', '-DMW_IDLE_SECONDS=4'), Path(d), '-smp', '3')
        try:
            until(guest, ready, 'editor')
            guest.keys('z')
            began = time.monotonic()
            guest.said('BoneMarrow closed: no key for a while.')
            assert time.monotonic()-began > 3
            print('console under OVMF: left alone with a draft, it returned to firmware by itself')
        finally:
            guest.close()


def gpt(path, sectors, first=2048):
    """A sparse disk with one GPT partition. Only its tables are written."""
    entry = (bytes.fromhex('a2a0d0ebe5b9334487c068b6b72699c7') + bytes(range(16)) +
             struct.pack('<QQQ', first, sectors-34, 0) + 'model'.encode('utf-16le').ljust(72, b'\0'))
    table = entry.ljust(128*128, b'\0')

    def header(own, other, entries):
        h = struct.pack('<8sIIIIQQQQ16sQIII', b'EFI PART', 0x10000, 92, 0, 0, own, other, 34, sectors-34,
                        bytes(range(16, 32)), entries, 128, 128, zlib.crc32(table))
        return (h[:16]+struct.pack('<I', zlib.crc32(h))+h[20:]).ljust(512, b'\0')
    with open(path, 'wb') as f:
        f.truncate(sectors*512)
        f.write(bytes(446)+struct.pack('<BBBBBBBBII', 0, 0, 2, 0, 0xee, 255, 255, 255, 1, min(sectors-1, 0xffffffff))
                + bytes(48)+b'\x55\xaa')
        f.write(header(1, sectors-1, 2)+table)
        f.seek((sectors-33)*512)
        f.write(table+header(sectors-1, 1, sectors-33))
    return first


def selection(image, out):
    """Which of OVMF's drives the built image takes. Stand-ins hold a header and no weights."""
    roles = json.loads((ROOT/'profiles/122/directory.json').read_bytes())
    sectors = (roles['file_bytes']+511)//512
    head = b'GGUF'+struct.pack('<IQ', 3, roles['tensors'])

    def disk(path, start=0, size=sectors, text=head):
        with open(path, 'r+b' if path.exists() else 'wb') as f:
            f.truncate(max(size*512, path.stat().st_size))
            f.seek(start*512)
            f.write(text)
        return path

    # OVMF may skip connecting disks omitted from an explicit boot order.
    def nvme(path, n, extra=''):
        return ['-drive', f'if=none,id=d{n},format=raw,readonly=on,file={path}',
                '-device', f'nvme,drive=d{n},serial=stand-in-{n},bootindex={n+1}{extra}']

    def boot(expect, *drives):
        with tempfile.TemporaryDirectory(dir=out) as d:
            guest = Guest(image, Path(d), *drives)
            try:
                guest.said(expect)
                guest.said('Returning to firmware in 5 seconds')
            finally:
                guest.close()

    with tempfile.TemporaryDirectory(dir=out) as d:
        d = Path(d)
        whole = disk(d/'whole.raw')
        part = d/'gpt.raw'
        disk(part, gpt(part, sectors+4096))
        small = disk(d/'small.raw', size=sectors-1)
        other = disk(d/'other.raw', text=b'GGUF'+struct.pack('<IQ', 3, 733))
        four = disk(d/'four.raw', size=sectors+(-sectors) % 8)
        none = 'No NVMe drive or GPT partition'
        memory = 'Not enough free memory'
        boot(none)
        # The same header on a SATA disk, a 4096-byte namespace, a short one and another model.
        # A SATA disk cannot be attached read-only; its writes, if any, go to a discarded overlay.
        boot(none, '-drive', f'if=none,id=s,format=raw,snapshot=on,file={whole}', '-device', 'ide-hd,drive=s,bus=ide.0,bootindex=5',
             *nvme(four, 1, ',logical_block_size=4096,physical_block_size=4096'), *nvme(small, 2), *nvme(other, 3))
        # Accepted, then this small guest cannot hold the model.
        boot(memory, *nvme(whole, 1))
        boot(memory, *nvme(part, 1), *nvme(other, 2))
        boot('More than one drive', *nvme(whole, 1), *nvme(part, 2))
    print('image under OVMF: refused no drive, SATA, 4096-byte, short and other-model drives and two candidates;')
    print('  accepted one whole namespace and one GPT partition, then reported insufficient memory')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--image', type=Path, help='a built physical BOOTX64.EFI to boot against stand-in drives')
    cli.add_argument('--out', type=Path, default=ROOT/'build/physical-test')
    cli.add_argument('--no-qemu', action='store_true')
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame()
    host(args.out)
    if not args.no_qemu:
        reader(args.out)
        console(args.out)
        if args.image:
            selection(args.image.resolve(), args.out)
    print('physical profile checks passed')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main()
