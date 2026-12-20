#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MW-028: build one GGUF directory for the split 122B candidate, offline.

Only the three headers are needed. The result is NOT a verified model. The
payload plan concatenates unchanged tensor data, not the original file bytes.
Full shard hashes must be verified separately before admitting any weights.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

from gguf_census import GGML_TYPES, census, parse_header

REPO = 'unsloth/Qwen3.5-122B-A10B-GGUF'
REV = '51eab4d59d53f573fb9206cb3ce613f1d0aa392b'
# File length, unpadded header length, observed header digest, publisher LFS digest.
PARTS = (
    (10943552, 10943537, 'd93f25d564afd0269ce1591a8a7cf5bed95161ab4fd7ac44dcf2a24916ed1fac',
     '467c9bd92ea518539cf75bf5a5fbfbd35e9a0b40d766ccaa67bf120e12041df3'),
    (49968146912, 36309, '48ad32f83b38709d6403af2eefc6ebd39b7f0a5a2ac150971f6a04e8417da9ed',
     '90db14846413aebdac365b57206441437cac5f7e5037d94b325f0167f902e6e7'),
    (26557874144, 19415, '58d0224b0d7d20f10a77ac359540e9f7d3ce4462a81701dadfbe0ee05094f5e2',
     'e3c24b8ebec070bb4f69ea0aca25a16531da7440cd515529953e046882901f97'),
)


def _join(raw, sizes):
    """Metadata-only first shard, then tensor shards with split keys only."""
    headers = [parse_header(io.BytesIO(b), len(b)) for b in raw]
    count = sum(len(h['tensors']) for h in headers)
    types = {row[0]: key for key, row in GGML_TYPES.items()}
    first = headers[0]
    if first['tensors'] or not count:
        raise ValueError('expected a metadata shard followed by tensor data')
    body = bytearray()
    tensors = []
    ranges = []
    cursor = 0
    for i, (h, size) in enumerate(zip(headers, sizes, strict=True)):
        # These files end their metadata in this exact order and representation.
        tail = b''.join(struct.pack('<Q', len(k)) + k + struct.pack('<I'+fmt, t, v)
                        for k, fmt, t, v in ((b'split.no', 'H', 2, i),
                                             (b'split.tensors.count', 'i', 5, count),
                                             (b'split.count', 'H', 2, len(headers))))
        if i == 0:
            if not raw[0].endswith(tail):
                raise ValueError('split metadata trailer')
            body.extend(struct.pack('<4sIQQ', b'GGUF', 3, count, len(first['metadata']) - 3))
            body.extend(raw[0][24:-len(tail)])
        elif raw[i][24:24+len(tail)] != tail or len(h['metadata']) != 3 or not h['tensors']:
            raise ValueError('tensor shard metadata/order')
        if (h['version'] != 3 or h['alignment'] != 32 or h['header_bytes'] != len(raw[i]) or
                h['data_offset'] + h['tensor_data_bytes'] != size or size % 32):
            raise ValueError('shard length or format')
        for t in h['tensors']:
            name = t['name'].encode()
            dims = t['dims']
            offset = cursor + t['offset']
            body.extend(struct.pack('<Q', len(name)) + name)
            body.extend(struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, types[t['type']], offset))
            tensors.append(dict(t, offset=offset))
        ranges.append(dict(part=i, skip=h['data_offset'], length=h['tensor_data_bytes'], offset=cursor))
        cursor += h['tensor_data_bytes']
    body.extend(bytes(-len(body) % 32))
    merged = parse_header(io.BytesIO(body))
    expected = {k:v for k,v in first['metadata'].items() if not k.startswith('split.')}
    if (merged['metadata'] != expected or merged['tensors'] != tensors or
            merged['data_offset'] != len(body) or merged['tensor_data_bytes'] != cursor):
        raise ValueError('merged directory mismatch')
    for r in ranges:
        r['offset'] += len(body)
    return bytes(body), merged, ranges


def prepare(paths):
    raw = []
    for path, (_, n, digest, _) in zip(paths, PARTS, strict=True):
        with path.open('rb') as f:
            b = f.read(n)
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError('unexpected shard header: '+str(path))
        raw.append(b)
    body, h, ranges = _join(raw, [s for s, *_ in PARTS])
    size = len(body) + h['tensor_data_bytes']
    c = census(h, size)
    if c['warnings'] or c['auxiliary_layers']:
        raise ValueError('inconsistent or auxiliary tensors')
    routed = c['routed_experts']
    return body, dict(status='HEADERS_ONLY', repo=REPO, revision=REV,
                      input_bytes=sum(p[0] for p in PARTS), merged_bytes=size, ranges=ranges,
                      header_sha256=h['header_sha256'], data_offset=len(body), tensors=c['tensor_count'],
                      by_type=c['by_type'], fixed_bytes=c['non_routed_tensor_bytes'],
                      **{k:v for k,v in routed.items() if k != 'per_layer'})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parts', nargs=3, type=Path, help='GGUF files or exact prefixes in publisher order')
    cli.add_argument('--header', type=Path, help='write a NEW merged header including alignment padding')
    args = cli.parse_args()
    body, report = prepare(args.parts)
    if args.header:
        with args.header.open('xb') as f:
            f.write(body)
    print(json.dumps(report, indent=2))
