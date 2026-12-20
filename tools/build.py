#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an ordinary Q35 chat image. No weights, network or machine access."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import console_font
import stream8_manifest
import text_roles

ROOT = Path(__file__).resolve().parents[1]
CROSS = 'x86_64-w64-mingw32-'
CODEC = '381ec0ea56d0e5ec8fd6d3b601959ff3d30d3cd8b477fcc5857af27e6fb56352'
# Directory and extent commitments from the verified GGUFs, not local filenames.
PINS = {
    '35': ('48c86ecf43ca76ebe58f9a2874a5ba185328096606fe6ff6074a0e8f5637b2b7',
           'c0b4a16db45b08f1767516671752ace1a77e45be5e3745f8b17bfc211f63ac5e', 107806720, 2048),
    '122': ('8fee8e4aa8767b8e82561cca5a171ac82dd355587d84cb59bdd37fc6f7e81003',
            '4d26b59183b75f7a4f341ff9783e8e451bd97813406e5d244bf01c7237ad8d5d', 206635008, 6400),
}
CONTROL = '''ebs_probe nvme_profile nvme_platform nvme_transport efi_mp smp_pages smp_probe
             nvme_core native_text image_sha256 smp_lane tokenizer text_cycle_probe
             local_chat local_screen stream_read'''.split()
MATH = ['gguf_math', 'text_math', 'text_owner']
ASM = ['numeric', 'dense_math', 'hybrid_math', 'smp_vector', 'efi_vector']
FLAGS = '''-std=c11 -O2 -mabi=sysv -D_WIN64 -mno-red-zone -mno-stack-arg-probe
           -ffreestanding -fno-builtin -fno-stack-protector -fno-asynchronous-unwind-tables
           -fno-tree-loop-distribute-patterns -ffp-contract=off -fno-fast-math -fshort-wchar
           -Wall -Wextra -Werror -Isrc'''.split()
VENDOR = ['-DQWEN35=1', '-DSSE2=0', '-DAVX1=0', '-Ivendor/llm-asm/']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True)


def modes(model):
    flags = ['PHASE3','LOCAL_CHAT','STREAM8','STREAM_DIRECT_SLOTS','STREAM_PARALLEL_HASH']
    if model == '122':
        flags += ['STREAM122', 'STREAM_SHA7', 'STREAM_WIDE_SLOTS', 'STREAM_BATCH3']
    return ['-DMW_'+flag+'=1' for flag in flags]


def headers(model, out):
    directory, chain, state, slots = PINS[model]
    source = ROOT/'profiles'/model
    data = (source/'directory.json').read_bytes()
    if sha(data) != directory:
        raise ValueError('wrong tensor directory')
    roles = json.loads(data)
    fixed, *experts = (source/'checksums.txt').read_text().splitlines()
    hashes = [fixed, *experts]
    if (len(experts) != roles['layers'] * roles['experts'] or
            not all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes) or
            sha(bytes.fromhex(''.join(hashes))) != chain):
        raise ValueError('wrong extent checksums')
    manifest = dict(fixed_sha256=fixed, expert_sha256=experts)
    (out/'stream_model.h').write_text(stream8_manifest.emit(roles, manifest, slots, direct_slots=True))
    (out/'text_model.h').write_text(text_roles.emit(roles))
    (out/'resident_model.h').write_text(f"#define MW_RESIDENT_FILE_BYTES UINT64_C({roles['file_bytes']})\n")
    (out/'row_history.h').write_text(f'#define MW_ROW_STATE_BYTES UINT64_C({state})\n')
    console_font.bake(out)


def check_image(image, codec, trampoline, large):
    raw = image.read_bytes()
    pe = struct.unpack_from('<I', raw, 60)[0]
    info = run(CROSS+'objdump', '-p', image)
    symbols = run(CROSS+'nm', image)
    if ('DLL Name:' in info or 'HIGHLOW' in info or re.search(r'\bsyscall\b', run(CROSS+'objdump','-d',image))
            or struct.unpack_from('<I', raw, pe+24+56)[0] > 0x1000000):
        raise ValueError('unexpected dependency, relocation or image size')
    if raw.count(codec) != 1 or raw.count(trampoline) != 1:
        raise ValueError('linked payload differs')
    if (any(marker in raw for marker in (b'Fixture replay', b'MW-STREAM-', b'MW-LOCAL-', b'def gcd(a, b):'))
            or any(s in symbols for s in ('mw_replay_ids', 'mw_stream_time', 'mw_ebs_serial_receive'))
            or not all(s in symbols for s in ('mw_stream_span', 'mw_nvme_read_slot', 'mw_cycle_choose'))
            or ('mw_stream_hash7_join' in symbols) != large or ('mw_stream_hash_join' in symbols) == large):
        raise ValueError('unexpected chat, trace or storage mode')
    return sha(raw)


def build(model, codec, out, host_test=False):
    blob = codec.read_bytes()
    if sha(blob) != CODEC:
        raise ValueError('wrong tokenizer data')
    large = model == '122'
    mode = modes(model)
    headers(model, out)
    objects = []

    def assemble(source, name, *opts):
        obj = out/(name+'.obj')
        run('nasm', *opts, '-Werror', '-fwin64', source, '-o', obj)
        objects.append(obj)

    def embed(name, label, align):
        carrier = out/(name+'-blob.asm')
        end = label.removesuffix('_start')+'_end'
        carrier.write_text(f'bits 64\nsection .rdata align={align}\nglobal {label},{end}\n'
                           f'{label}:\nincbin "{name}.bin"\n{end}:\n')
        obj = out/(name+'-blob.obj')
        subprocess.run(['nasm','-Werror','-fwin64',carrier.name,'-o',obj.name],cwd=out,check=True)
        objects.append(obj)

    run('nasm','-Wall','-Werror',*mode,'-fbin','src/smp_trampoline.asm','-o',out/'trampoline.bin')
    trampoline = (out/'trampoline.bin').read_bytes()
    if not 74 < len(trampoline) <= 4096 or int.from_bytes(trampoline[8:16],'little') != 0x315041574d:
        raise ValueError('trampoline header')
    (out/'tokenizer.bin').write_bytes(blob)
    embed('tokenizer','mw_tokenizer_blob_start',64)
    assemble('vendor/llm-asm-tokenizer/merge.asm','tokenizer-merge')
    for name in CONTROL + MATH:
        extra = ['-mf16c' if name == 'text_math' else '-mno-avx']
        if name in CONTROL:
            extra.append('-mgeneral-regs-only')
        if large and name == 'image_sha256':
            extra.append('-funroll-loops')
        if name == 'text_owner':
            extra.append('-DMW_TEXT_FREESTANDING')
        obj = out/(name+'.obj')
        run(CROSS+'gcc',*FLAGS,*extra,*mode,'-I'+str(out),'-c','src/'+name+'.c','-o',obj)
        objects.append(obj)
    for name in ASM:
        opts = ['-DMW_Q6_AVX2=1','-DMW_Q8_FUSED=1'] if name == 'numeric' and large else []
        assemble('src/'+name+'.asm', name, *opts)
    assemble('vendor/llm-asm/math.asm','upstream-hybrid-math',*VENDOR)
    embed('trampoline','mw_smp_trampoline',16)
    assemble('src/chat_mode.asm','direct.EFI')
    for name in CONTROL + ['tokenizer-merge']:
        code = run(CROSS+'objdump','-d',out/(name+'.obj'))
        if not re.search(r'^\s*[0-9a-f]+:',code,re.M) or re.search(r'\b[xyz]mm\d+\b|^\s*[0-9a-f]+:\s+(?:c4|c5|62) ',code,re.M):
            raise ValueError('unchecked vector control: '+name)
    image = out/'direct.EFI'
    run(CROSS+'ld','-mi386pep','--subsystem','10','--entry','mw_ebs_main','--image-base','0',
        '--enable-reloc-section','--no-insert-timestamp','-o',image,*objects)
    digest = check_image(image,blob,trampoline,large)
    if host_test:
        import sys
        subprocess.run([sys.executable,'-B','tests/session.py',model,out],cwd=ROOT,check=True)
        print(model+'B: hosted session checks passed (simulated steps and input)')
    return image, digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', choices=PINS)
    cli.add_argument('--codec',type=Path,default=ROOT/'build/codec/tokenizer.bin')
    cli.add_argument('--test',action='store_true',help='also run the hosted session tests')
    args = cli.parse_args()
    if not args.codec.is_file():
        cli.error('missing codec; first run python3 -B tools/tokenizer_prepare.py --source DIR --out build/codec')
    dest = ROOT/'build'/args.model
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        image, digest = build(args.model,args.codec,Path(tmp),args.test)
        dest.mkdir(exist_ok=True)
        shutil.copyfile(image.parent/'OFL.txt',dest/'OFL.txt')
        image.replace(dest/'BOOTX64.EFI')
        print(args.model+'B',digest,dest/'BOOTX64.EFI')


if __name__ == '__main__':
    main()
