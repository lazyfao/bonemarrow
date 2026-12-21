#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare native Flash Next framing and BPE to the supplied model metadata."""
import argparse
import ctypes as C
import json
from pathlib import Path
import random
import subprocess
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
# The test has the same filename as the producer.
from next_codec import BASE, ELIGIBLE, HEADER_SHA, PREFIX, STOPS, V, byte_alphabet, metadata, sha

PROMPT = 'Python: implement gcd(a,b) with Euclid for signed integers and zeros. Only code, no fences.'
FOLLOW = 'What does your function return for gcd(-54, 24)?'
REPLY = 'def gcd(a, b):\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a'
START = '<|im_start|>'
END = '<|im_end|>\n'
OPEN = START + 'assistant\n<think>\n\n</think>\n\n'


class Work(C.Structure):
    _fields_ = [('scratch', C.c_uint32 * 32768), ('ids', C.c_uint32 * 2048),
                ('count', C.c_uint32), ('capacity', C.c_uint32)]


def check(args):
    values = metadata(args.source)
    tokens = values[PREFIX + 'tokens']
    official_path = args.source / 'tokenizer.json'
    official = json.loads(official_path.read_text())
    assert len(official['model']['vocab']) == BASE
    assert all(tokens[i] == word for word, i in official['model']['vocab'].items())
    assert [' '.join(m) if isinstance(m, list) else m for m in official['model']['merges']] == values[PREFIX + 'merges']
    assert [row['id'] for row in official['added_tokens']] == list(range(BASE, ELIGIBLE))
    assert all(tokens[row['id']] == row['content'] for row in official['added_tokens'])
    assert json.loads((args.source / 'generation_config.json').read_text())['eos_token_id'] == STOPS
    engine = Tokenizer.from_file(str(official_path))
    # GGUF qwen35 uses the same pre-tokenizer without HF's NFC stage.
    official['normalizer'] = None
    gguf = Tokenizer.from_str(json.dumps(official, ensure_ascii=False))

    subprocess.run(['nasm', '-Werror', '-felf64', 'vendor/llm-asm-tokenizer/merge.asm',
                    '-o', args.out / 'merge.o'], cwd=ROOT, check=True)
    subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
                    '-ffunction-sections', '-fvisibility=hidden', '-Isrc', '-DMW_FLASH_NEXT',
                    '-Wl,-z,noexecstack,--gc-sections', 'src/tokenizer.c', 'src/text_cycle_probe.c',
                    'tests/next_codec_lib.c', args.out / 'merge.o', '-o', args.out / 'codec.so'],
                   cwd=ROOT, check=True)
    lib = C.CDLL(str(args.out / 'codec.so'))
    lib.open_codec.argtypes = [C.c_void_p, C.c_uint64]
    lib.encode.argtypes = [C.c_char_p, C.c_uint64, C.c_uint, C.POINTER(Work)]
    lib.chat.argtypes = [C.c_char_p, C.c_uint, C.c_uint, C.POINTER(Work)]
    lib.piece.argtypes = [C.c_uint32, C.c_uint, C.POINTER(C.c_void_p), C.POINTER(C.c_uint32)]
    lib.choose.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_uint32)]
    record = json.loads((args.codec / 'preparation.json').read_text())
    raw = (args.codec / 'tokenizer.bin').read_bytes()
    assert record['header_sha256'] == HEADER_SHA and record['tokenizer_sha256'] == sha(raw)
    blob = C.create_string_buffer(raw)
    assert lib.open_codec(blob, len(raw)) == 0
    w = Work()

    def call(fn, data, flag, capacity=2048, rc=0):
        w.capacity = capacity
        w.count = 17
        assert fn(data, len(data), flag, C.byref(w)) == rc, (data[:80], flag, capacity, rc)
        if rc:
            assert w.count == 0
        return list(w.ids[:w.count])

    def ids(text, tokenizer=engine):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def decoded(token_ids, special=1):
        parts = []
        for token in token_ids:
            ptr, length = C.c_void_p(), C.c_uint32()
            assert lib.piece(token, special, C.byref(ptr), C.byref(length)) == 0
            parts.append(C.string_at(ptr, length.value))
        return b''.join(parts)

    def user(content):
        return START + 'user\n' + content.strip() + END

    first = user(PROMPT) + OPEN
    append = END + user(FOLLOW) + OPEN
    full = first + REPLY + append
    official_template = (args.source / 'chat_template.jinja').read_text()
    for template in (values['tokenizer.chat_template'], official_template):
        assert "'<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n'" in template
        assert "'<|im_start|>assistant\\n'" in template
        assert "'<think>\\n\\n</think>\\n\\n'" in template
        assert "preserve_thinking is undefined or preserve_thinking is true" in template
        assert "reasoning_content + '\\n</think>\\n\\n' + content" in template
        try:
            from jinja2 import Environment
        except ImportError:
            continue
        # The generation extension marks a span and emits its body.
        template = template.replace('{%- generation %}', '').replace('{%- endgeneration %}', '')
        render = Environment().from_string(template).render
        options = dict(enable_thinking=False, preserve_thinking=True, add_generation_prompt=True)
        messages = [dict(role='user', content=PROMPT)]
        assert render(messages=messages, **options) == first
        messages += [dict(role='assistant', content=REPLY), dict(role='user', content=FOLLOW)]
        assert render(messages=messages, **options) == full

    prompt = call(lib.chat, PROMPT.encode(), 0)
    follow = call(lib.chat, FOLLOW.encode(), 1)
    reply = ids(REPLY)
    assert prompt == ids(first) and follow == ids(append)
    assert ids(full) == prompt + reply + follow
    assert decoded(prompt) == first.encode() and decoded(follow) == append.encode()
    assert call(lib.chat, ('\u2003' + FOLLOW + '\t ').encode(), 1) == follow
    assert call(lib.chat, FOLLOW.encode(), 0) == follow[2:]  # after clear
    assert call(lib.chat, FOLLOW.encode(), 1, capacity=len(follow)) == follow
    call(lib.chat, FOLLOW.encode(), 1, capacity=len(follow)-1, rc=-4)
    call(lib.chat, b' ', 0, rc=-1)
    call(lib.chat, b'x'*257, 0, rc=-1)
    call(lib.chat, b'\xff', 0, rc=-3)
    for token in tokens[BASE:ELIGIBLE]:
        call(lib.chat, ('before ' + token + ' after').encode(), 0, rc=-1)

    corpus = ['  signed  -42?\r\n\t  ', "WE'RE, I'll; a\u0301 e\u0301 café",
              'שלום العربية 中文 👋🏽 \u00a0 １２３', 'line\0end',
              '1'*2048, 'b'*256, '\u200d\ufe0f\U0001f9b4', PROMPT, FOLLOW]
    rng = random.Random(2106)
    alphabet = "abcd sT'234!?\t\n\r\u0301é가你。Ω७😀\u0085"
    corpus.extend(''.join(rng.choices(alphabet, k=rng.randrange(80))) for _ in range(256))
    for sample in corpus:
        native = call(lib.encode, sample.encode(), 1)
        assert native == ids(sample, gguf), (sample, native, ids(sample, gguf))
        assert decoded(native) == sample.encode()
    call(lib.encode, b'1'*2049, 1, rc=-4)
    assert decoded([248045, 248046, ELIGIBLE], 0) == b''
    assert decoded([248045, 248046, ELIGIBLE]) == (START + '<|im_end|>').encode()
    inverse = byte_alphabet()
    types = values[PREFIX + 'token_type']
    for i, (token, kind) in enumerate(zip(tokens, types)):
        if kind == 1:
            expected = bytes(inverse[c] for c in token)
        else:
            expected = token.encode() if kind in (3, 4) else b''
        assert decoded([i]) == expected
        assert decoded([i], 0) == (b'' if kind == 3 else expected)
    scores = (C.c_float * V)()
    choice = (C.c_uint32 * 2)()
    scores[ELIGIBLE] = 2
    for i in [0, *STOPS, 248063, 248064, 248065]:
        scores[i] = 1
        assert lib.choose(scores, choice) == 0 and list(choice) == [i, int(i in STOPS)]
        scores[i] = 0
    result = dict(prompt=prompt, followup=follow, fixture_reply=reply, full=prompt+reply+follow,
                  stops=STOPS, corpus_cases=len(corpus), piece_ids=len(tokens), tokenizer_sha256=sha(raw),
                  official_tokenizer_sha256=sha(official_path.read_bytes()),
                  official_template_sha256=sha(official_template.encode()),
                  jinja_render='jinja2' in sys.modules)
    (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({**result, 'full': len(result['full'])}, ensure_ascii=False))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--codec', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    check(args)
