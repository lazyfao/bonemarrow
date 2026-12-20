#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the returning UEFI 122B chat for a physical machine. No weights, network or machine access."""
import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import build as vm
import console_font
import stream8_manifest
import text_roles

ROOT = vm.ROOT
MODEL = '122'
MODE = ['-DMW_'+flag+'=1' for flag in ('PHASE3', 'LOCAL_CHAT', 'STREAM122', 'STREAM_SHA7', 'EFI_STREAM')]
CONTROL = 'physical efi_workers efi_source efi_screen local_chat stream_read tokenizer text_cycle_probe image_sha256'.split()
ASM = ['numeric', 'dense_math', 'hybrid_math', 'efi_vector']


def headers(out):
    """The VM's pinned 122B tables with copied, undivided cache slots."""
    directory, chain, state, slots = vm.PINS[MODEL]
    source = ROOT/'profiles'/MODEL
    data = (source/'directory.json').read_bytes()
    if vm.sha(data) != directory:
        raise ValueError('wrong tensor directory')
    roles = json.loads(data)
    fixed, *experts = (source/'checksums.txt').read_text().splitlines()
    hashes = [fixed, *experts]
    if (len(experts) != roles['layers'] * roles['experts'] or
            not all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes) or
            vm.sha(bytes.fromhex(''.join(hashes))) != chain):
        raise ValueError('wrong extent checksums')
    manifest = dict(fixed_sha256=fixed, expert_sha256=experts)
    (out/'stream_model.h').write_text(stream8_manifest.emit(roles, manifest, slots, direct_slots=False))
    (out/'text_model.h').write_text(text_roles.emit(roles))
    (out/'row_history.h').write_text(f'#define MW_ROW_STATE_BYTES UINT64_C({state})\n')
    # Selects the drive only. The digests above decide whether its weights are used.
    (out/'source_model.h').write_text(f"#define MW_MODEL_TENSORS UINT64_C({roles['tensors']})\n")
    console_font.bake(out)


def check_image(image, codec):
    raw = image.read_bytes()
    pe = struct.unpack_from('<I', raw, 60)[0]
    info = vm.run(vm.CROSS+'objdump', '-p', image)
    code = vm.run(vm.CROSS+'objdump', '-d', image)
    symbols = vm.run(vm.CROSS+'nm', image)
    # Firmware loads the image anywhere, so its size is bounded only against
    # accidents: the artwork baked into glyphs.h and intro_data.h may grow.
    if ('DLL Name:' in info or 'HIGHLOW' in info or re.search(r'\bsyscall\b', code)
            or struct.unpack_from('<I', raw, pe+24+56)[0] > 0x4000000):
        raise ValueError('unexpected dependency, relocation or image size')
    if raw.count(codec) != 1:
        raise ValueError('linked payload differs')
    if (any(marker in raw for marker in (b'Fixture replay', b'MW-STREAM-', b'MW-LOCAL-', b'def gcd(a, b):'))
            or any(s in symbols for s in ('mw_nvme', 'mw_smp', 'mw_ebs', 'mw_lane', 'mw_replay_ids'))
            or not all(s in symbols for s in ('mw_source_read', 'mw_stream_load', 'mw_cycle_choose', 'mw_vector_call',
                                           'mw_workers_rows', 'mw_workers_group', 'mw_workers_hash', 'mw_image_slice'))):
        raise ValueError('unexpected chat, trace or storage mode')
    return vm.sha(raw)


def build(codec, out, pinned=True, defines=()):
    """defines and pinned=False are for tests: a shorter idle timeout, a stand-in codec."""
    blob = codec.read_bytes()
    if pinned and vm.sha(blob) != vm.CODEC:
        raise ValueError('wrong tokenizer data')
    headers(out)
    objects = []

    def assemble(source, name, *opts):
        obj = out/(name+'.obj')
        vm.run('nasm', *opts, '-Werror', '-fwin64', source, '-o', obj)
        objects.append(obj)

    (out/'tokenizer.bin').write_bytes(blob)
    carrier = out/'tokenizer-blob.asm'
    carrier.write_text('bits 64\nsection .rdata align=64\nglobal mw_tokenizer_blob_start,mw_tokenizer_blob_end\n'
                       'mw_tokenizer_blob_start:\nincbin "tokenizer.bin"\nmw_tokenizer_blob_end:\n')
    subprocess.run(['nasm', '-Werror', '-fwin64', carrier.name, '-o', 'tokenizer-blob.obj'], cwd=out, check=True)
    objects.append(out/'tokenizer-blob.obj')
    assemble('vendor/llm-asm-tokenizer/merge.asm', 'tokenizer-merge')
    for name in CONTROL + vm.MATH:
        extra = ['-mf16c' if name == 'text_math' else '-mno-avx']
        if name in CONTROL:
            extra.append('-mgeneral-regs-only')
        if name == 'image_sha256':
            extra.append('-funroll-loops')
        if name == 'text_owner':
            extra.append('-DMW_TEXT_FREESTANDING')
        obj = out/(name+'.obj')
        vm.run(vm.CROSS+'gcc', *vm.FLAGS, *extra, *MODE, *defines, '-I'+str(out), '-c', 'src/'+name+'.c', '-o', obj)
        objects.append(obj)
    for name in ASM:
        assemble('src/'+name+'.asm', name, *(['-DMW_Q6_AVX2=1', '-DMW_Q8_FUSED=1'] if name == 'numeric' else ['-DMW_EFI_STREAM'] if name == 'efi_vector' else []))
    assemble('vendor/llm-asm/math.asm', 'upstream-hybrid-math', *vm.VENDOR)
    for name in CONTROL + ['tokenizer-merge']:
        code = vm.run(vm.CROSS+'objdump', '-d', out/(name+'.obj'))
        if not re.search(r'^\s*[0-9a-f]+:', code, re.M) or re.search(r'\b[xyz]mm\d+\b|^\s*[0-9a-f]+:\s+(?:c4|c5|62) ', code, re.M):
            raise ValueError('unchecked vector control: '+name)
        # Firmware keeps the machine: no port, MSR, interrupt, paging or
        # control-register writes outside the vector scope in efi_vector.asm.
        if re.search(r'\t(?:outs?[bwl]?|ins?[bwl]|wrmsr|rdmsr|lidt|lgdt|ltr|hlt|invlpg|cli|sti|xsetbv|syscall|int\d?)\b|,%cr\d', code):
            raise ValueError('privileged control: '+name)
    image = out/'physical.EFI'
    vm.run(vm.CROSS+'ld', '-mi386pep', '--subsystem', '10', '--entry', 'mw_physical_main', '--image-base', '0',
           '--enable-reloc-section', '--no-insert-timestamp', '-o', image, *objects)
    return image, check_image(image, blob)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--codec', type=Path, default=ROOT/'build/codec/tokenizer.bin')
    args = cli.parse_args()
    if not args.codec.is_file():
        cli.error('missing codec; first run python3 -B tools/tokenizer_prepare.py --source DIR --out build/codec')
    dest = ROOT/'build/physical122'
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        image, digest = build(args.codec, Path(tmp))
        dest.mkdir(exist_ok=True)
        shutil.copyfile(image.parent/'OFL.txt', dest/'OFL.txt')
        image.replace(dest/'BOOTX64.EFI')
        print('122B physical', digest, dest/'BOOTX64.EFI')


if __name__ == '__main__':
    main()
