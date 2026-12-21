#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the returning UEFI chat for a physical machine: 122B, or Qwen3.8-Flash-Next
from its parsed headers and digest manifest. No weights, network or machine access."""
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
import next_roles
import next_storage
import stream8_manifest
import text_roles

ROOT = vm.ROOT
MODEL = '122'
MODE = ['-DMW_'+flag+'=1' for flag in ('PHASE3', 'LOCAL_CHAT', 'STREAM122', 'STREAM_SHA7', 'EFI_STREAM')]
CONTROL = 'physical efi_workers efi_source efi_screen local_chat stream_read tokenizer text_cycle_probe image_sha256'.split()
ASM = ['numeric', 'dense_math', 'hybrid_math', 'efi_vector']
NEXT = 'next'
NEXT_HEADERS = ROOT/'build/next-input'
NEXT_NOTICE = ROOT/'profiles/next/Qwen-LICENSE'
NEXT_STATE = 168370240  # conversation state at 2048 positions, the n-gram history included
# SHA-256 of manifest.bin from tools/next_storage.py over all four verified shards.
NEXT_MANIFEST = 'e84c1e0886ba311ff1c11a7e6d8ac90b7a002a367a1b68a7a1627d1239e6a0b4'


def next_headers(out, source=NEXT_HEADERS):
    """Flash Next roles and layout from the pinned shard directory. Digests are linked, not printed."""
    shards = next_storage.load(source)
    (out/'stream_model.h').write_text(next_storage.stream_header(shards))
    (out/'text_model.h').write_text(next_roles.header(shards))
    (out/'row_history.h').write_text(f'#define MW_ROW_STATE_BYTES UINT64_C({NEXT_STATE})\n')
    (out/'source_model.h').write_text(next_storage.source_header(shards))
    console_font.bake(out)
    return next_storage.manifest_bytes(next_storage.plan(shards))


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


def check_image(image, codec, manifest=None):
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
    if raw.count(codec) != 1 or (manifest is not None and raw.count(manifest) != 1):
        raise ValueError('linked payload differs')
    if (manifest is None) != ('mw_next_chat_encode' not in symbols):
        raise ValueError('unexpected model profile')
    if (any(marker in raw for marker in (b'Fixture replay', b'MW-STREAM-', b'MW-LOCAL-', b'def gcd(a, b):'))
            or any(s in symbols for s in ('mw_nvme', 'mw_smp', 'mw_ebs', 'mw_lane', 'mw_replay_ids'))
            or not all(s in symbols for s in ('mw_source_read', 'mw_stream_load', 'mw_cycle_choose', 'mw_vector_call',
                                           'mw_workers_rows', 'mw_workers_group', 'mw_workers_hash', 'mw_image_slice'))):
        raise ValueError('unexpected chat, trace or storage mode')
    return vm.sha(raw)


def build(codec, out, pinned=True, defines=(), manifest=None, source=NEXT_HEADERS, base=0):
    """defines and pinned=False are for tests: a shorter idle timeout, a stand-in codec.
    A manifest selects Flash Next, read from `base` bytes into its drive."""
    blob = codec.read_bytes()
    if pinned and vm.sha(blob) != vm.CODEC:
        raise ValueError('wrong tokenizer data')
    mode = MODE
    digests = None
    if manifest is None:
        if base:
            raise ValueError('the 122B image starts its drive')
        headers(out)
    else:
        digests = manifest.read_bytes()
        if len(digests) != next_headers(out, source) or (pinned and vm.sha(digests) != NEXT_MANIFEST):
            raise ValueError('wrong Flash Next manifest')
        if type(base) is not int or base < 0 or base % 4096:
            raise ValueError('the image base is a multiple of 4096')
        mode = MODE + ['-DMW_FLASH_NEXT=1', f'-DMW_BASE_BYTES={base}ULL']
    objects = []

    def assemble(source, name, *opts):
        obj = out/(name+'.obj')
        vm.run('nasm', *opts, '-Werror', '-fwin64', source, '-o', obj)
        objects.append(obj)

    def embed(name, label, data):
        (out/(name+'.bin')).write_bytes(data)
        carrier = out/(name+'-blob.asm')
        carrier.write_text(f'bits 64\nsection .rdata align=64\nglobal {label}_start,{label}_end\n'
                           f'{label}_start:\nincbin "{name}.bin"\n{label}_end:\n')
        subprocess.run(['nasm', '-Werror', '-fwin64', carrier.name, '-o', name+'-blob.obj'], cwd=out, check=True)
        objects.append(out/(name+'-blob.obj'))

    embed('tokenizer', 'mw_tokenizer_blob', blob)
    if digests is not None:
        notice = NEXT_NOTICE.read_bytes()
        if vm.sha(notice) != 'a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08':
            raise ValueError('missing or changed Qwen Community License')
        embed('notice', 'mw_next_notice', notice)
        embed('manifest', 'mw_stream_manifest', digests)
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
        vm.run(vm.CROSS+'gcc', *vm.FLAGS, *extra, *mode, *defines, '-I'+str(out), '-c', 'src/'+name+'.c', '-o', obj)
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
    return image, check_image(image, blob, digests)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', nargs='?', choices=[MODEL, NEXT], default=MODEL)
    cli.add_argument('--codec', type=Path)
    cli.add_argument('--headers', type=Path, default=NEXT_HEADERS, help='Flash Next: parsed shard1.json .. shard4.json')
    cli.add_argument('--manifest', type=Path, help='Flash Next: manifest.bin from tools/next_storage.py')
    cli.add_argument('--base-bytes', type=int, default=0, help='Flash Next: where the image starts on its drive')
    args = cli.parse_args()
    large = args.model == MODEL
    codec = args.codec or ROOT/('build/codec/tokenizer.bin' if large else 'build/next-codec/tokenizer.bin')
    if not codec.is_file():
        cli.error('missing codec; first run python3 -B tools/tokenizer_prepare.py --source DIR --out build/codec'
                  if large else 'missing codec; first run tools/next_codec.py')
    if large and (args.manifest or args.base_bytes):
        cli.error('--manifest and --base-bytes belong to next')
    manifest = None if large else args.manifest or args.headers/'manifest.bin'
    if manifest and not manifest.is_file():
        cli.error('missing manifest; first run python3 -B tools/next_storage.py --headers DIR --fd N --out '+str(manifest))
    dest = ROOT/('build/physical122' if large else 'build/physical-next')
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        image, digest = build(codec, Path(tmp), manifest=manifest, source=args.headers, base=args.base_bytes)
        dest.mkdir(exist_ok=True)
        shutil.copyfile(image.parent/'OFL.txt', dest/'OFL.txt')
        image.replace(dest/'BOOTX64.EFI')
        print('122B physical' if large else f'Flash Next physical, image base {args.base_bytes},', digest, dest/'BOOTX64.EFI')


if __name__ == '__main__':
    main()
