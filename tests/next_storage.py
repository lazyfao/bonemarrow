#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Flash Next storage offline: the manifest generator, the firmware readers, the build.

A synthetic four-shard model stands in for the weights. With the parsed
headers of the real one (--headers, default build/next-input) the layout is
also compared with tools/next_roles.py, and with a codec the image is built
and booted under OVMF against stand-in drives. No model, drive or machine access.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import next_roles
import next_storage
import physical

BLOCK = next_storage.BLOCK
BASE = 40960
sha = lambda b: hashlib.sha256(b).digest()


def synthetic(out):
    """Shards shaped like the real ones: metadata alone, experts across two files, the table last."""
    rnd = random.Random(38)
    noise = lambda n: rnd.randbytes(n)
    widths = lambda i: (9+i % 3, 11+i % 5, 13+i % 7)   # unequal layers
    plans = [[], [('output.weight', 2*(1 << 20)+(1 << 19)+17), ('token_embd.weight', 700)], [], []]
    for i in range(48):
        g, u, d = widths(i)
        # Layer 28 has its gate in one file and the rest in the next, as published.
        plans[1 if i <= 28 else 2].append((f'blk.{i}.ffn_gate_exps.weight', g*512))
        plans[1 if i < 28 else 2] += [(f'blk.{i}.ffn_up_exps.weight', u*512), (f'blk.{i}.attn_k_norm.weight', 100+i),
                                      (f'blk.{i}.ffn_down_exps.weight', d*512)]
    plans[3] = [(next_storage.TABLE, 90*3000)]
    shards, files = [], []
    for k, tensors in enumerate(plans):
        size = (70001, 1000, 777, 173)[k]
        header = b'GGUF'+struct.pack('<IQQ', 3, len(tensors), 3)+noise(size-24)
        data, listed = bytearray(), []
        for name, n in tensors:
            data += bytes(-len(data) % 32)
            listed.append(dict(name=name, dims=[1, n//512, 512] if '_exps' in name else [n], type='X',
                               offset=len(data), bytes=n, elements=n))
            data += noise(n)
        offset = size + -size % 32
        shards.append(dict(version=3, alignment=32, header_bytes=size, header_sha256=sha(header).hex(),
                           data_offset=offset, tensor_data_bytes=len(data),
                           inter_tensor_padding_bytes=len(data)-sum(n for _, n in tensors),
                           metadata={}, tensors=listed))
        files.append(header + (bytes(offset-size)+bytes(data) if tensors else b''))
    image = b''.join(f + bytes(-len(f) % 4096) for f in files)
    source = out/'headers'
    source.mkdir(exist_ok=True)
    paths = []
    for k, (shard, raw) in enumerate(zip(shards, files), 1):
        (source/f'shard{k}.json').write_text(json.dumps(shard))
        paths.append(out/f'shard{k}.gguf')
        paths[-1].write_bytes(raw)
    return shards, files, image, source, paths


def reference(shards, image):
    """The manifest from its definition, over the whole image in memory."""
    at = lambda k, t: sum(len(f) for f in STARTS[:k]) + shards[k]['data_offset'] + t['offset']
    fixed, experts, table = [], {}, None
    for k, shard in enumerate(shards):
        for t in shard['tensors']:
            m = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight', t['name'])
            if m:
                experts[int(m[1]), 'gud'.index(m[2][0])] = (at(k, t), t['bytes']//512)
            elif t['name'] == next_storage.TABLE:
                table = image[at(k, t):at(k, t)+t['bytes']]
            else:
                fixed.append((at(k, t), t['bytes']))
    rows = [bytes(32)]
    for off, n in sorted(fixed):
        rows[0] = sha(rows[0] + sha(image[off:off+n]))
    for layer in range(48):
        for e in range(512):
            a = bytes(32)
            for k in range(3):
                off, n = experts[layer, k]
                plane = image[off+e*n:off+(e+1)*n]
                a = sha(a + sha(b''.join(sha(plane[n*j//7:n*(j+1)//7]) for j in range(7))))
            rows.append(a)
    rows += [sha(table[i:i+BLOCK]) for i in range(0, len(table), BLOCK)]
    return b''.join(rows), sorted(fixed), experts


def generate(*args):
    """tools/next_storage.py as its command line runs, in this process. Returns its record."""
    said = io.StringIO()
    argv, sys.argv = sys.argv, ['next_storage.py', *map(str, args)]
    try:
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(io.StringIO()):
            next_storage.main()
    finally:
        sys.argv = argv
    return json.loads(said.getvalue())


def refuses(*args):
    try:
        generate(*args)
    except (ValueError, SystemExit, OSError):
        return True
    return False


def generator(out):
    shards, files, image, source, paths = synthetic(out)
    global STARTS
    STARTS = [f + bytes(-len(f) % 4096) for f in files]
    want, fixed, experts = reference(shards, image)
    p = next_storage.plan(shards)
    assert [f['bytes'] for f in p['files']] == list(map(len, files)) and p['image_bytes'] == len(image)
    assert p['fixed'] == fixed and len(want) == next_storage.manifest_bytes(p) and p['blocks'] == 3
    assert p['slot_bytes'] == (max(sum(experts[i, k][1] for k in range(3)) for i in range(48))+384+63) & -64

    # The image some way into a drive that holds other things before and after it.
    drive = out/'drive.raw'
    drive.write_bytes(b'GGUF'+struct.pack('<IQ', 3, 5)+bytes(range(256))*((BASE-16)//256+1))
    with open(drive, 'r+b') as f:
        f.truncate(BASE)
        f.seek(BASE)
        f.write(image + b'after the image')
    drive.chmod(0o444)
    before = sha(drive.read_bytes())
    common = ('--headers', source)
    outputs = []
    for k, where in enumerate([('--shards', *paths), ('--image', drive, '--base-bytes', BASE), 'fd']):
        target = out/f'manifest{k}.bin'
        target.unlink(missing_ok=True)
        if where == 'fd':
            fd = os.open(drive, os.O_RDONLY)
            os.lseek(fd, 7, os.SEEK_SET)
            record = generate(*common, '--fd', fd, '--base-bytes', BASE, '--out', target)
            # Borrowed: still open, where the caller left it.
            assert os.lseek(fd, 0, os.SEEK_CUR) == 7 and os.fstat(fd).st_size == drive.stat().st_size
            os.close(fd)
        else:
            record = generate(*common, *where, '--out', target)
        blob = target.read_bytes()
        assert blob == want and record['manifest_sha256'] == sha(blob).hex() and record['manifest_bytes'] == len(want)
        assert [s['sha256'] for s in record['shards']] == [sha(f).hex() for f in files]
        assert [s['bytes'] for s in record['shards']] == list(map(len, files))
        assert record['image_bytes'] == len(image) and record['blocks'] == 3 and record['experts'] == 24576
        outputs.append(target)
    assert sha(drive.read_bytes()) == before and sorted(x.name for x in out.glob('manifest*')) == [
        'manifest0.bin', 'manifest1.bin', 'manifest2.bin']

    # Nothing existing is replaced or removed, whether the run fails or succeeds.
    kept = outputs[0]
    kept.write_bytes(b'mine')
    stale = out/'new.bin.tmp'
    stale.write_bytes(b'also mine')
    assert refuses(*common, '--shards', *paths, '--out', kept) and kept.read_bytes() == b'mine'
    generate(*common, '--shards', *paths, '--out', out/'new.bin')
    assert stale.read_bytes() == b'also mine' and (out/'new.bin').read_bytes() == want
    assert sorted(x.name for x in out.glob('new.bin*')) == ['new.bin', 'new.bin.tmp']
    (out/'new.bin').unlink()
    stale.unlink()
    kept.write_bytes(want)

    def damaged(name, edit):
        """A changed copy of the drive is refused, or gives a manifest differing in the rows named."""
        copy = out/'damaged.raw'
        raw = bytearray(drive.read_bytes())
        edit(raw)
        copy.write_bytes(raw)
        target = out/'damaged.bin'
        target.unlink(missing_ok=True)
        try:
            generate(*common, '--image', copy, '--base-bytes', BASE, '--out', target)
            got = target.read_bytes()
            rows = [i for i in range(len(want)//32) if got[32*i:32*i+32] != want[32*i:32*i+32]]
            target.unlink()
        except ValueError:
            rows = None
            assert not target.exists() and not list(out.glob('damaged.bin*')), name
        copy.unlink()
        return rows

    def flip(at):
        def edit(raw):
            raw[BASE+at] ^= 1
        return edit

    table_at = p['table'][0]
    gate, width = experts[47, 0]
    assert damaged('header', flip(len(files[0])-1)) is None
    assert damaged('later header', flip(p['files'][2]['start']+9)) is None
    assert damaged('padding', flip(len(files[0])+1)) is None
    assert damaged('last padding', flip(len(image)-1)) is None
    assert damaged('short', lambda raw: raw.__delitem__(slice(BASE+len(image)-4097, None))) is None
    assert damaged('fixed', flip(fixed[-1][0])) == [0]
    assert damaged('expert', flip(gate+511*width+width-1)) == [24576]
    assert damaged('table', flip(table_at+BLOCK)) == [24577+1]
    assert damaged('table end', flip(table_at+p['table'][1]-1)) == [24577+2]
    assert refuses(*common, '--image', drive, '--base-bytes', BASE+1, '--out', out/'no.bin')
    assert refuses(*common, '--image', drive, '--base-bytes', BASE-4096, '--out', out/'no.bin')
    assert refuses(*common, '--shards', *paths, '--base-bytes', 4096, '--out', out/'no.bin')
    assert refuses(*common, '--shards', *paths[:3], drive, '--out', out/'no.bin')
    assert refuses(*common, '--shards', paths[1], paths[0], *paths[2:], '--out', out/'no.bin')
    assert not (out/'no.bin').exists()
    print('generator: shards, image at a base and borrowed descriptor give the reference manifest and shard digests;')
    print('  read-only, nothing replaced; changed headers, padding and lengths refused, changed weights change their row')
    return shards, image, outputs[0], experts


def host(out, shards, image, manifest, experts):
    """The firmware reader accepts exactly what the generator wrote."""
    (out/'stream_model.h').write_text(next_storage.stream_header(shards))
    role = lambda r: '{%dULL,%dULL,12,0,0,512}' % r
    (out/'next_case.h').write_text('\n'.join([
        'enum { FILE_BYTES=%d };' % len(image), 'static const MwLayerRoles layers[48]={',
        *['{.gate_exps=%s,.up_exps=%s,.down_exps=%s},' % tuple(role(experts[i, k]) for k in range(3)) for i in range(48)],
        '};', '']))
    (out/'image.raw').write_bytes(image)
    (out/'manifest.S').write_text(
        '.section .rodata\n.globl mw_stream_manifest_start\n.globl mw_stream_manifest_end\n'
        f'mw_stream_manifest_start:\n.incbin "{manifest}"\nmw_stream_manifest_end:\n'
        '.section .note.GNU-stack,"",@progbits\n')
    subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-Isrc', '-I'+str(out),
                    '-DMW_EFI_STREAM', '-DMW_STREAM122', '-DMW_STREAM_SHA7', '-DMW_FLASH_NEXT', f'-DMW_BASE_BYTES={BASE}ULL',
                    'tests/next_storage_host.c', 'src/stream_read.c', 'src/efi_source.c', 'src/image_sha256.c',
                    out/'manifest.S', '-o', out/'host'], cwd=ROOT, check=True)
    subprocess.run([out/'host', out/'image.raw'], check=True, timeout=300)


def real(source):
    """The storage layout and the math author's roles describe the same image."""
    shards = next_storage.load(source)
    p = next_storage.plan(shards)
    text = next_roles.header(shards)
    assert [f['bytes'] for f in p['files']] == [10946618, 49720539552, 32803030176, 28800138432]
    assert p['image_bytes'] == 111334662144 and f".file_bytes={p['image_bytes']}ULL" in text
    assert next_storage.manifest_bytes(p) == 32*(1+24576+219728) == 7817760 and p['slot_bytes'] <= 4 << 20
    regions = {at: n for at, n in p['fixed']}
    routed = {at: n for layer in p['routed'] for at, n in layer}
    seen = set()
    for at, n, experts in re.findall(r'=\{(\d+)ULL,(\d+)ULL,\d+,\d+,\d+,(\d+)\}', text):
        at, n, experts = int(at), int(n), int(experts)
        # Every role is one whole fixed span, one layer's experts or the table.
        assert (regions.get(at) == n and not experts) or (routed.get(at) == n and experts == 512) or (at, n) == p['table']
        seen.add(at)
    unused = set(regions) - seen
    assert set(routed) <= seen and p['table'][0] in seen and len(unused) == 48  # the indexer, still verified
    assert 'MW_STREAM_SPAN_COUNT 1079ULL' in next_storage.stream_header(shards)
    pinned = re.search(r'mw_source_header_sha256\[32\]=\{([\d,]+)\}', next_storage.source_header(shards))[1]
    assert bytes(map(int, pinned.split(','))).hex() == shards[0]['header_sha256']
    print(f"real headers: {len(p['fixed'])} fixed spans, 48x512 experts in {p['slot_bytes']}-byte slots and the "
          f"{p['table'][1]}-byte table cover every role; image {p['image_bytes']} bytes")
    return shards, p


def firmware(out, source, shards, p, qemu):
    """Build the returning image and let OVMF show which drives it takes."""
    codec = ROOT/'build/next-codec/tokenizer.bin'
    first = source/'shard1.header'
    if not codec.is_file():
        print('firmware build skipped: no build/next-codec/tokenizer.bin')
        return
    manifest = out/'stand-in-manifest.bin'
    manifest.write_bytes(hashlib.shake_256(b'no model').digest(next_storage.manifest_bytes(p)))
    base = 1 << 20
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        for wrong in (dict(base=4097), dict(manifest=first)):
            try:
                physical.build(codec, tmp, **dict(dict(pinned=False, manifest=manifest, source=source, base=base), **wrong))
            except ValueError:
                continue
            raise AssertionError(wrong)
        try:
            physical.build(codec, tmp, manifest=manifest, source=source, base=base)
            raise AssertionError('unpinned manifest built')
        except ValueError:
            pass
        image, digest = physical.build(codec, tmp, pinned=False, manifest=manifest, source=source, base=base)
        raw = image.read_bytes()
        assert 'Flash Next image'.encode('utf-16le') in raw and '122B image'.encode('utf-16le') not in raw
        print('Flash Next image built with a stand-in manifest:', digest, len(raw), 'bytes')
        if not qemu or not first.is_file():
            print('OVMF boots skipped')
            return
        header = first.read_bytes()
        assert sha(header).hex() == shards[0]['header_sha256']
        spec = importlib.util.spec_from_file_location('physical_checks', ROOT/'tests/physical.py')
        checks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checks)
        sectors = (base + p['image_bytes'] + 511)//512

        def disk(name, at=base, size=sectors, text=header):
            path = tmp/name
            with open(path, 'wb') as f:
                f.truncate(size*512)
                f.write(b'GGUF'+struct.pack('<IQ', 3, 733))  # another model where this one is not looked for
                if text:
                    f.seek(at)
                    f.write(text)
            return path

        def nvme(path, n):
            return ['-drive', f'if=none,id=d{n},format=raw,readonly=on,file={path}',
                    '-device', f'nvme,drive=d{n},serial=stand-in-{n},bootindex={n+1}']

        def boot(expect, *drives):
            with tempfile.TemporaryDirectory(dir=tmp) as d:
                guest = checks.Guest(image, Path(d), *drives, memory=256)
                try:
                    guest.said(expect, 240)
                    guest.said('Returning to firmware in 5 seconds', 240)
                finally:
                    guest.close()

        good = disk('good.raw')
        none = 'No NVMe drive or GPT partition'
        boot(none, *nvme(disk('start.raw', at=0), 1), *nvme(disk('short.raw', size=sectors-1), 2))
        forged = bytearray(header)
        forged[len(header)//2] ^= 1
        boot('not the pinned Flash Next header', *nvme(disk('forged.raw', text=forged), 1))
        boot('More than one drive', *nvme(good, 1), *nvme(disk('twin.raw'), 2))
        # Accepted with its exact header, then this small guest cannot hold the model.
        boot('Not enough free memory', *nvme(good, 1))
    print('image under OVMF: refused the header at sector 0, a short drive, one changed header bit and two candidates;')
    print(f'  accepted the exact {len(header)}-byte header {base} bytes into one namespace, then reported insufficient memory')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--headers', type=Path, default=ROOT/'build/next-input')
    cli.add_argument('--out', type=Path, default=ROOT/'build/storage-test')
    cli.add_argument('--no-qemu', action='store_true')
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The synthetic directory is not the pinned one. Everything else is the tool as it runs.
    pinned = next_storage.next_roles
    next_storage.next_roles = types.SimpleNamespace(header=lambda shards: '', DIRECTORY='synthetic')
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            tmp = Path(tmp)
            shards, image, manifest, experts = generator(tmp)
            host(tmp, shards, image, manifest, experts)
    finally:
        next_storage.next_roles = pinned
    if (args.headers/'shard1.json').is_file():
        shards, p = real(args.headers)
        firmware(out, args.headers, shards, p, not args.no_qemu)
    else:
        print('real headers absent: layout comparison and firmware build skipped')
    print('Flash Next storage checks passed')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main()
