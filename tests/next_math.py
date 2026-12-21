#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Flash Next math checks. Supply the directory containing shard1..4.json."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import next_roles


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def main(directory):
    shards = [json.loads((directory/f'shard{i}.json').read_bytes()) for i in range(1, 5)]
    header = next_roles.header(shards)
    # In one unpadded sequence QSA ranks complete groups and always keeps
    # the unfinished group. Check the bounded shortcut in reverse score order.
    meta = shards[0]['metadata']
    ratios = meta['qwen4exp.attention.compress_ratios']['value']['values']
    budget = meta['qwen4exp.attention.indexer.top_k']['value']
    assert ratios == [0, 0, 0, 4] * 12 and budget == 2048
    group = ratios[3]
    for n in range(1, 2053):
        complete = n // group
        selected = range(complete-1, max(-1, complete-1-budget//group), -1)
        keys = {group*i+j for i in selected for j in range(group)}
        keys.update(range(complete*group, n))
        assert (keys == set(range(n))) == (n < 2052)
    for bad in (shards[::-1], shards):
        if bad is shards:
            shards[1]['tensors'][1]['offset'] += 32
        try:
            next_roles.header(bad)
        except ValueError:
            continue
        raise AssertionError('wrong directory accepted')

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp/'text_model.h').write_text(header)
        objects = []
        for asm in ['src/numeric', 'src/hybrid_math', 'src/dense_math', 'vendor/llm-asm/math']:
            obj = tmp/(Path(asm).name + '.o')
            run('nasm', '-felf64', '-Werror', '-DMW_Q6_AVX2', '-DMW_Q8_FUSED',
                '-DQWEN35', '-DSSE2=0', '-DAVX1=0', '-Ivendor/llm-asm/', asm + '.asm', '-o', obj)
            objects.append(obj)
        run('gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off',
            '-DMW_FLASH_NEXT', '-DMW_STREAM122', '-mf16c', '-Isrc', '-I'+d,
            'tests/next_math.c', 'src/text_math.c', 'src/gguf_math.c', *objects,
            '-Wl,-z,noexecstack', '-lm', '-o', tmp/'test')
        run(tmp/'test')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'build/next-input')
