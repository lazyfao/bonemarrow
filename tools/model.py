#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble one verified, sector-padded regular file. Never opens a disk for writing."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import oversized

SMALL = (22016023168, '3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375')
LARGE = (76536964288, '5d2b7f3a566a1dab7d29eaf22026907cc5117ea8ab3a5d4c04c3532a36185867')
MODELS = {'35': SMALL, '122': LARGE}


def padded(size):
    return (size + 511) // 512 * 512


def write_image(dest, header, parts, expected):
    size, digest = expected
    merged = hashlib.sha256(header)
    # Publish only the completed file. link() refuses even a racing destination.
    with tempfile.NamedTemporaryFile(dir=dest.parent) as out:
        out.write(header)
        for path, length, skip, pin in parts:
            if not path.is_file() or path.stat().st_size != length or not 0 <= skip <= length:
                raise ValueError(f'wrong input size or type: {path}')
            h = hashlib.sha256()
            with path.open('rb') as f:
                pos = 0
                while block := f.read(4 << 20):
                    h.update(block)
                    data = block[max(0, skip-pos):]
                    merged.update(data)
                    out.write(data)
                    pos += len(block)
                if pos != length or h.hexdigest() != pin:
                    raise ValueError(f'input digest mismatch: {path}')
        if out.tell() != size or merged.hexdigest() != digest:
            raise ValueError('incorrect merged GGUF length or digest')
        out.write(bytes(padded(size)-size))
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, dest)


def pack(model, paths, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if len(paths) != (3 if model == '122' else 1) or not all(p.is_file() for p in paths):
        raise ValueError('expected one 35B file or three 122B shards in publisher order')
    if model == '35':
        write_image(dest, b'', [(paths[0], SMALL[0], 0, SMALL[1])], SMALL)
    else:
        header, plan = oversized.prepare(paths)
        parts = [(path, spec[0], span['skip'], spec[3]) for path, spec, span in
                 zip(paths, oversized.PARTS, plan['ranges'], strict=True)]
        write_image(dest, header, parts, LARGE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pack(args.model, args.files, args.out)
    print('Verified logical GGUF:', MODELS[args.model][1], 'padded bytes:', args.out.stat().st_size)
