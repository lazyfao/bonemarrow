#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare the Flash Next firmware tokenizer from its pinned GGUF header."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import struct

from gguf_census import _Reader, _read_string, _read_value
from tokenizer_prepare import BASE, FIB, PATTERN, SLOTS, V, align, byte_alphabet, sha, unicode_ranges

HEADER_BYTES = 10946618
HEADER_SHA = 'acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858'
PREFIX = 'tokenizer.ggml.'
ELIGIBLE = 248077
MERGES = 247587
STOPS = [248046, 248044]


def metadata(source):
    with (source / 'shard1.header').open('rb') as f:
        raw = f.read(HEADER_BYTES + 1)
    if len(raw) != HEADER_BYTES or sha(raw) != HEADER_SHA:
        raise ValueError('expected the complete, pinned Flash Next shard1 header')
    r = _Reader(BytesIO(raw), HEADER_BYTES)
    if r.take(8) != b'GGUF\x03\0\0\0':
        raise ValueError('GGUF version')
    r.scalar('<Q')  # tensor count
    values = {}
    for _ in range(r.scalar('<Q')):
        key = _read_string(r, 1024, 'metadata key').decode()
        kind = r.scalar('<I')
        if key in (PREFIX + 'tokens', PREFIX + 'merges'):
            if kind != 9 or r.scalar('<I') != 8:
                raise ValueError(key)
            values[key] = [_read_string(r, 1024, key).decode() for _ in range(r.scalar('<Q'))]
        elif key == PREFIX + 'token_type':
            if kind != 9 or r.scalar('<I') != 5 or r.scalar('<Q') != V:
                raise ValueError(key)
            values[key] = struct.unpack(f'<{V}i', r.take(V * 4))
        elif key == 'tokenizer.chat_template':
            if kind != 8:
                raise ValueError(key)
            values[key] = _read_string(r, HEADER_BYTES, key).decode()
        else:
            values[key] = _read_value(r, kind, 0, HEADER_BYTES)
    return values


def prepare(values):
    tokens, types, merges = (values[PREFIX + key] for key in ('tokens', 'token_type', 'merges'))
    if (values[PREFIX + 'model'] != 'gpt2' or values[PREFIX + 'pre'] != 'qwen35'
            or values[PREFIX + 'bos_token_id'] != 248044 or values[PREFIX + 'eos_token_id'] != 248046
            or values[PREFIX + 'add_bos_token'] or values.get(PREFIX + 'add_eos_token', False)
            or len(tokens) != V or len(merges) != MERGES
            or any(t != 1 for t in types[:BASE])
            or any(t not in (3, 4) for t in types[BASE:ELIGIBLE])
            or any(t != 5 for t in types[ELIGIBLE:])):
        raise ValueError('unsupported codec geometry or policy')

    inverse = byte_alphabet()
    vocab = {token: i for i, token in enumerate(tokens[:BASE])}
    forward = {b: c for c, b in inverse.items()}
    b2t = struct.pack('<256I', *(vocab[forward[b]] for b in range(256)))
    pieces = [bytes(inverse[c] for c in word) for word in tokens[:BASE]]
    pieces.extend(word.encode() for word in tokens[BASE:ELIGIBLE])
    pieces.extend([b''] * (V - ELIGIBLE))
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))

    table = bytearray(struct.pack('<QII', 0, 0, 0xffffffff) * SLOTS)
    for rank, merge in enumerate(merges):
        a, b = merge.split(' ')
        key = (vocab[a] << 32) | vocab[b]
        slot = ((key * FIB) & 0xffffffffffffffff) >> 45
        while struct.unpack_from('<I', table, slot * 16 + 12)[0] != 0xffffffff:
            slot = (slot + 1) & (SLOTS - 1)
        struct.pack_into('<QII', table, slot * 16, key, vocab[a + b], rank)

    ranges = unicode_ranges()
    sections = (b2t, struct.pack(f'<{V + 1}I', *offsets), b''.join(pieces),
                table, bytes(types), b''.join(struct.pack('<4I', *r) for r in ranges))
    blob = bytearray(64)
    starts = []
    for section in sections:
        starts.append(len(blob))
        blob.extend(section)
        blob.extend(bytes(align(len(blob)) - len(blob)))
    struct.pack_into('<8Q', blob, 0, *starts, len(ranges), len(blob))
    return blob


def main():
    import tokenizers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != '0.22.1':
        raise ValueError('prepared Unicode ranges require tokenizers 0.22.1')
    values = metadata(args.source)
    blob = prepare(values)
    record = dict(header_sha256=HEADER_SHA, tokenizer_sha256=sha(blob), bytes=len(blob),
                  template_sha256=sha(values['tokenizer.chat_template'].encode()),
                  vocabulary=V, eligible=ELIGIBLE, merges=MERGES, regex=PATTERN,
                  tokenizers_version=tokenizers.__version__, eog_ids=STOPS)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'tokenizer.bin').write_bytes(blob)
    (args.out / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
