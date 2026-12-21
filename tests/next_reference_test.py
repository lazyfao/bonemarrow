#!/usr/bin/env python3
"""Synthetic end-to-end test of tests/next_reference.c (pure Python, no numpy).

Builds a tiny qwen4exp model in HF layout with random weights whose values are
exactly the dequantised values of random ggml blocks, converts it the way the
llama.cpp converter does (V heads grouped->tiled by permuting whole quantised
rows/blocks, RMSNorm gamma +1 except linear_attn.norm, A_log -> -exp, conv
squeeze, indexer qk split, experts gate_up split), writes 3 GGUF shards, builds
the padded image behind a BASE prefix, generates the table, compiles the C
reference and compares it position by position with a float64 forward written
literally from HF modeling_qwen4_exp.py (grouped repeat_interleave V heads,
(1+w) norms, HF n-gram shift/segment logic, HF QSA group selection).

Negative controls: wrong BASE must be rejected; an image converted without the
V-head reorder, or without the +1 norm folding, must disagree.

Unit harness (tests/next_reference_unit.c): decoders bit-identical to ggml's
dequantize_row_* extracted verbatim from GGML_SRC/ggml-quants.c, fp16 both ways
against the compiler's _Float16.  Skipped (reported) if GGML_SRC lacks the files.

usage: next_reference_test.py [SCRATCH_DIR [GGML_SRC]]
       (defaults build/ref-test/synth, build/next-input)
"""
import math, os, random, struct, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "ref-test", "synth"))
GGML_SRC = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "build", "next-input"))


def extract_oracle(src, out):
    """Copy ggml's scalar dequantize_row_* (and get_scale_min_k4) verbatim into out."""
    text = open(os.path.join(src, "ggml-quants.c")).read()
    pre = ("#include <assert.h>\n#define GGML_COMMON_DECL_C\n#define GGML_COMMON_IMPL_C\n#include \"ggml-common.h\"\n"
           "#define GGML_RESTRICT restrict\n"
           "static float oracle_h2f(ggml_half h) { _Float16 f; memcpy(&f, &h, 2); return (float)f; }\n"
           "#define GGML_FP16_TO_FP32(x) oracle_h2f(x)\n")
    body = []
    for sig in ("static inline void get_scale_min_k4(", "void dequantize_row_q8_0(", "void dequantize_row_q5_1(",
                "void dequantize_row_q4_K(", "void dequantize_row_q5_K(", "void dequantize_row_iq4_nl("):
        i = text.index("\n" + sig) + 1
        j = text.index("{", i); depth = 0
        while True:
            depth += {"{": 1, "}": -1}.get(text[j], 0); j += 1
            if depth == 0: break
        body.append(text[i:j])
    open(out, "w").write(pre + "\n\n".join(body) + "\n")

# ---- tiny config ----
E, HC, LR = 256, 4, 32
NL, FAI = 4, 4
NH, NKV, D, ROPE = 4, 2, 64, 16
NK, NV, S, KCONV = 2, 6, 32, 4
KD, VD = NK * S, NV * S
CONV_CH = 2 * KD + VD
NE, NUSED, FF, FFS = 16, 4, 64, 64
VOCAB, EOS = 384, 5
NG, HPN, PLE_D, PLE_K = 3, 2, 32, 4
PLE_NH = (NG - 1) * HPN
PLE_E = PLE_NH * PLE_D
PLE_LAYER = 1                     # 0-based; HF ple_layer_ids = [2]
IDX_H, IDX_D, IDX_BUDGET, IDX_RATIO = 4, 32, 2048, 4
EPS, BASE_THETA = 1e-6, 10000000.0
SEED = 1234
TOKENS = [17, EOS, 200, 17, 301]
REC = [0 if (i + 1) % FAI == 0 else 1 for i in range(NL)]

rng = random.Random(20261221)

F32, F16, Q5_1, Q8_0, Q4_K, Q5_K, IQ4_NL, BF16 = 0, 1, 7, 8, 12, 13, 20, 30
BLK = {Q5_1: (32, 24), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), IQ4_NL: (32, 18)}
KV4 = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def f16b(v): return struct.pack("<e", v)
def f16v(b): return struct.unpack("<e", b)[0]
def f32r(v): return struct.unpack("<f", struct.pack("<f", v))[0]


def k4(j, q):
    if j < 4: return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def rand_block(t, amp):
    rb = lambda n: bytes(rng.getrandbits(8) for _ in range(n))
    if t == Q8_0:
        return f16b(amp / 127 * rng.uniform(0.5, 1.5)) + bytes((rng.randint(-127, 127) & 255) for _ in range(32))
    if t == Q5_1:
        d = amp / 16 * rng.uniform(0.5, 1.5)
        return f16b(d) + f16b(-15.5 * d * rng.uniform(0.9, 1.1)) + rb(20)
    if t == IQ4_NL:
        return f16b(amp / 127 * rng.uniform(0.5, 1.5)) + rb(16)
    if t in (Q4_K, Q5_K):
        top = 15 if t == Q4_K else 31
        d = amp / (40 * top) * rng.uniform(0.5, 1.5)
        dmin = amp / 80 * rng.uniform(0.5, 1.5)
        return f16b(d) + f16b(dmin) + rb(12) + rb(BLK[t][1] - 16)
    raise ValueError(t)


def deq_block(t, b):
    if t == Q8_0:
        d = f16v(b[:2]); return [d * (x - 256 if x > 127 else x) for x in b[2:34]]
    if t == Q5_1:
        d, m = f16v(b[:2]), f16v(b[2:4]); qh = int.from_bytes(b[4:8], "little"); qs = b[8:24]
        lo = [((qs[j] & 15) | (((qh >> j) & 1) << 4)) * d + m for j in range(16)]
        hi = [((qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) * d + m for j in range(16)]
        return lo + hi
    if t == IQ4_NL:
        d = f16v(b[:2]); qs = b[2:18]
        return [d * KV4[q & 15] for q in qs] + [d * KV4[q >> 4] for q in qs]
    if t in (Q4_K, Q5_K):
        d, dmin = f16v(b[:2]), f16v(b[2:4]); sc = b[4:16]
        qh, ql = (None, b[16:144]) if t == Q4_K else (b[16:48], b[48:176])
        out = []
        for j in range(4):
            a, m1 = k4(2 * j, sc); c, m2 = k4(2 * j + 1, sc)
            seg = ql[32 * j:32 * j + 32]
            lo = [q & 15 for q in seg]; hi = [q >> 4 for q in seg]
            if qh is not None:
                lo = [lo[l] + (16 if (qh[l] >> (2 * j)) & 1 else 0) for l in range(32)]
                hi = [hi[l] + (16 if (qh[l] >> (2 * j + 1)) & 1 else 0) for l in range(32)]
            out += [d * a * q - dmin * m1 for q in lo] + [d * c * q - dmin * m2 for q in hi]
        return out
    raise ValueError(t)


class W:
    """HF-layout weight: rows of values plus their ggml encoding (bytes per row)."""
    def __init__(self, rows, cols, t, amp=None):
        self.t, self.rows, self.cols = t, rows, cols
        amp = amp if amp is not None else 1.0 / math.sqrt(cols)
        self.rb, self.v = [], []
        for _ in range(rows):
            if t == F32:
                vals = [f32r(rng.gauss(0, amp)) for _ in range(cols)]
                self.rb.append(struct.pack("<%df" % cols, *vals)); self.v.append(vals)
            elif t == BF16:
                vals = [struct.unpack("<f", b"\0\0" + struct.pack("<H", rng.getrandbits(7) | 0x3c00 | (rng.getrandbits(1) << 15)))[0] for _ in range(cols)]
                self.rb.append(b"".join(struct.pack("<f", x)[2:] for x in vals)); self.v.append(vals)
            else:
                be = BLK[t][0]; assert cols % be == 0
                blocks = [rand_block(t, amp) for _ in range(cols // be)]
                self.rb.append(b"".join(blocks)); self.v.append(sum((deq_block(t, x) for x in blocks), []))

    @staticmethod
    def f32(rows, cols, fn):
        w = W(0, cols, F32); w.rows = rows
        for r in range(rows):
            vals = [f32r(fn(r, c)) for c in range(cols)]
            w.v.append(vals); w.rb.append(struct.pack("<%df" % cols, *vals))
        return w

    def blob(self): return b"".join(self.rb)


def vecw(n, fn): return W.f32(1, n, lambda r, c: fn(c))


# ---- model (HF layout) ----
def build():
    m = {}
    m["embed"] = W(VOCAB, E, Q8_0, 1.0)
    m["lm_head"] = W(VOCAB, E, Q8_0)
    m["mix.norm"] = vecw(HC * E, lambda c: rng.gauss(0, 0.1))
    m["mix.down"] = W(LR, HC * E, Q8_0); m["mix.up"] = W(HC * E, LR, Q8_0)
    for il in range(NL):
        p = "L%d." % il
        for hcn in ("ahc", "mhc"):
            m[p + hcn + ".norm"] = vecw(HC * E, lambda c: rng.gauss(0, 0.1))
            m[p + hcn + ".down"] = W(LR, HC * E, Q8_0); m[p + hcn + ".up"] = W(HC * E, LR, Q8_0)
            m[p + hcn + ".inject"] = W(HC, HC * E, F32)
        if REC[il]:
            m[p + "qkv"] = W(CONV_CH, E, Q8_0); m[p + "z"] = W(VD, E, Q8_0)
            m[p + "b"] = W(NV, E, F32); m[p + "a"] = W(NV, E, F32)
            m[p + "conv"] = W.f32(CONV_CH, KCONV, lambda r, c: rng.gauss(0, 0.5))
            m[p + "dt_bias"] = vecw(NV, lambda c: rng.uniform(-1, 1))
            m[p + "A_log"] = vecw(NV, lambda c: math.log(rng.uniform(0.5, 8)))
            m[p + "lnorm"] = vecw(S, lambda c: 1 + rng.gauss(0, 0.1))
            m[p + "out"] = W(E, VD, Q8_0)
        else:
            m[p + "q"] = W(2 * NH * D, E, Q8_0); m[p + "k"] = W(NKV * D, E, Q8_0); m[p + "v"] = W(NKV * D, E, Q8_0)
            m[p + "o"] = W(E, NH * D, Q8_0)
            m[p + "qn"] = vecw(D, lambda c: rng.gauss(0, 0.1)); m[p + "kn"] = vecw(D, lambda c: rng.gauss(0, 0.1))
            m[p + "idx_qk"] = W((IDX_H + 1) * IDX_D, E, BF16)
            m[p + "idx_qn"] = vecw(IDX_D, lambda c: rng.gauss(0, 0.1)); m[p + "idx_kn"] = vecw(IDX_D, lambda c: rng.gauss(0, 0.1))
        m[p + "router"] = W(NE, E, F32, 0.5)
        gu = Q5_K if il == 0 else Q4_K
        m[p + "egate"] = [W(FF, E, gu) for _ in range(NE)]
        m[p + "eup"] = [W(FF, E, gu) for _ in range(NE)]
        m[p + "edown"] = [W(E, FF, Q8_0 if il == 2 else Q5_1) for _ in range(NE)]
        m[p + "sgate"] = W(FFS, E, Q8_0); m[p + "sup"] = W(FFS, E, Q8_0); m[p + "sdown"] = W(E, FFS, Q8_0)
        m[p + "sgw"] = W(1, E, F32)
        if il == PLE_LAYER:
            m[p + "ple_key"] = W(HC * E, PLE_E, Q8_0); m[p + "ple_val"] = W(E, PLE_E, Q8_0)
            for n in ("nkey", "nquery", "nconv"):
                m[p + "ple_" + n] = vecw(HC * E, lambda c: rng.gauss(0, 0.1))
            m[p + "ple_conv"] = W.f32(HC * E, PLE_K, lambda r, c: rng.gauss(0, 0.3))
    return m


def splitmix(v):
    M = (1 << 64) - 1
    v = (v + 0x9E3779B97F4A7C15) & M; v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M; return (v ^ (v >> 31)) & M


def ple_consts():
    M = (1 << 64) - 1
    hb = max(1, (((1 << 63) - 1) // VOCAB) // 2)
    mult = [2 * (splitmix((SEED + 0x9E3779B97F4A7C15 * (i + 1)) & M) % hb) + 1 for i in range(NG)]
    sizes = [101, 103, 107, 109][:PLE_NH]
    offs = [sum(sizes[:i]) for i in range(PLE_NH)]
    rows = (sum(sizes) + 127) // 128 * 128
    return mult, offs, sizes, rows


# ---- conversion (llama.cpp rules) ----
def tiled_perm(n_units):
    """grouped index k*R+r -> stored at r*NK+k; returns list src index for each dst."""
    R = NV // NK
    return [k * R + r for r in range(R) for k in range(NK)][:n_units]


def convert(m, reorder=True, plus1=True):
    perm = tiled_perm(NV) if reorder else list(range(NV))
    T = []  # (name, ggml type, dims, bytes)
    def add(name, t, dims, data): T.append((name, t, dims, data))
    def rows_perm(w, unit, first=0):
        rb = w.rb[:first]
        rest = w.rb[first:]
        for g in perm: rb += rest[g * unit:(g + 1) * unit]
        return b"".join(rb)
    def norm(w): return struct.pack("<%df" % w.cols, *[f32r(x + (1 if plus1 else 0)) for x in w.v[0]])
    add("token_embd.weight", Q8_0, [E, VOCAB], m["embed"].blob())
    add("output.weight", Q8_0, [E, VOCAB], m["lm_head"].blob())
    add("output_hc_norm.weight", F32, [HC * E], norm(m["mix.norm"]))
    add("output_hc_down.weight", Q8_0, [HC * E, LR], m["mix.down"].blob())
    add("output_hc_up.weight", Q8_0, [LR, HC * E], m["mix.up"].blob())
    mult, offs, sizes, prow = ple_consts()
    for il in range(NL):
        p, b = "L%d." % il, "blk.%d." % il
        for hcn, gn in (("ahc", "hc_attn"), ("mhc", "hc_ffn")):
            add(b + gn + "_norm.weight", F32, [HC * E], norm(m[p + hcn + ".norm"]))
            add(b + gn + "_down.weight", Q8_0, [HC * E, LR], m[p + hcn + ".down"].blob())
            add(b + gn + "_up.weight", Q8_0, [LR, HC * E], m[p + hcn + ".up"].blob())
            add(b + gn + "_inject.weight", F32, [HC * E, HC], m[p + hcn + ".inject"].blob())
        if REC[il]:
            add(b + "attn_qkv.weight", Q8_0, [E, CONV_CH], rows_perm(m[p + "qkv"], S, 2 * KD))
            add(b + "attn_gate.weight", Q8_0, [E, VD], rows_perm(m[p + "z"], S))
            add(b + "ssm_beta.weight", F32, [E, NV], rows_perm(m[p + "b"], 1))
            add(b + "ssm_alpha.weight", F32, [E, NV], rows_perm(m[p + "a"], 1))
            add(b + "ssm_conv1d.weight", F32, [KCONV, CONV_CH], rows_perm(m[p + "conv"], S, 2 * KD))
            dt, al = m[p + "dt_bias"].v[0], m[p + "A_log"].v[0]
            add(b + "ssm_dt.bias", F32, [NV], struct.pack("<%df" % NV, *[dt[g] for g in perm]))
            add(b + "ssm_a", F32, [NV], struct.pack("<%df" % NV, *[-math.exp(al[g]) for g in perm]))
            add(b + "ssm_norm.weight", F32, [S], m[p + "lnorm"].blob())   # linear_attn.norm: no +1
            wo = m[p + "out"]; nb = S // 32; out = []
            for rr in wo.rb:                                                 # column permutation by head
                blocks = [rr[i * 34:(i + 1) * 34] for i in range(VD // 32)]
                out += [b"".join(blocks[g * nb:(g + 1) * nb]) for g in perm]
            add(b + "ssm_out.weight", Q8_0, [VD, E], b"".join(out))
        else:
            add(b + "attn_q.weight", Q8_0, [E, 2 * NH * D], m[p + "q"].blob())
            add(b + "attn_k.weight", Q8_0, [E, NKV * D], m[p + "k"].blob())
            add(b + "attn_v.weight", Q8_0, [E, NKV * D], m[p + "v"].blob())
            add(b + "attn_output.weight", Q8_0, [NH * D, E], m[p + "o"].blob())
            add(b + "attn_q_norm.weight", F32, [D], norm(m[p + "qn"]))
            add(b + "attn_k_norm.weight", F32, [D], norm(m[p + "kn"]))
            qk = m[p + "idx_qk"].rb
            add(b + "indexer.q_proj.weight", BF16, [E, IDX_H * IDX_D], b"".join(qk[:IDX_H * IDX_D]))
            add(b + "indexer.k_proj.weight", BF16, [E, IDX_D], b"".join(qk[IDX_H * IDX_D:]))
            add(b + "indexer.q_norm.weight", F32, [IDX_D], norm(m[p + "idx_qn"]))
            add(b + "indexer.k_norm.weight", F32, [IDX_D], norm(m[p + "idx_kn"]))
        add(b + "ffn_gate_inp.weight", F32, [E, NE], m[p + "router"].blob())
        gu = m[p + "egate"][0].t
        add(b + "ffn_gate_exps.weight", gu, [E, FF, NE], b"".join(w.blob() for w in m[p + "egate"]))
        add(b + "ffn_up_exps.weight", gu, [E, FF, NE], b"".join(w.blob() for w in m[p + "eup"]))
        add(b + "ffn_down_exps.weight", m[p + "edown"][0].t, [FF, E, NE], b"".join(w.blob() for w in m[p + "edown"]))
        add(b + "ffn_gate_shexp.weight", Q8_0, [E, FFS], m[p + "sgate"].blob())
        add(b + "ffn_up_shexp.weight", Q8_0, [E, FFS], m[p + "sup"].blob())
        add(b + "ffn_down_shexp.weight", Q8_0, [FFS, E], m[p + "sdown"].blob())
        add(b + "ffn_gate_inp_shexp.weight", F32, [E], m[p + "sgw"].blob())
        if il == PLE_LAYER:
            add(b + "ple_key.weight", Q8_0, [PLE_E, HC * E], m[p + "ple_key"].blob())
            add(b + "ple_value.weight", Q8_0, [PLE_E, E], m[p + "ple_val"].blob())
            for n, gn in (("nkey", "ple_norm_key"), ("nquery", "ple_norm_query"), ("nconv", "ple_norm_conv")):
                add(b + gn + ".weight", F32, [HC * E], norm(m[p + "ple_" + n]))
            add(b + "ple_conv1d.weight", F32, [PLE_K, HC * E], m[p + "ple_conv"].blob())
    add("per_layer_token_embd.weight", IQ4_NL, [PLE_D, prow], m["ple_table"].blob())
    return T


# ---- GGUF writer ----
def gstr(s): b = s.encode(); return struct.pack("<Q", len(b)) + b


def kv(key, t, v):
    out = gstr(key) + struct.pack("<I", t)
    fmt = {4: "I", 5: "i", 6: "f", 10: "Q"}
    if t == 8: return out + gstr(v)
    if t == 9:
        at, vals = v
        return out + struct.pack("<IQ", at, len(vals)) + b"".join(struct.pack("<" + fmt[at], x) for x in vals)
    return out + struct.pack("<" + fmt[t], v)


def write_shard(path, kvs, tensors):
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    off, data = 0, b""
    infos = b""
    for name, t, dims, blob in tensors:
        infos += gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims)
        infos += struct.pack("<IQ", t, off)
        pad = (len(blob) + 31) // 32 * 32 - len(blob)
        data += blob + b"\0" * pad; off += len(blob) + pad
    hdr += infos
    if tensors:
        hdr += b"\0" * ((len(hdr) + 31) // 32 * 32 - len(hdr))
    with open(path, "wb") as f: f.write(hdr + data)
    return len(hdr + data)


def write_model(tensors, d):
    mult, offs, sizes, prow = ple_consts()
    A = "qwen4exp."
    kvs = [kv("general.architecture", 8, "qwen4exp"), kv(A + "block_count", 4, NL), kv(A + "embedding_length", 4, E),
           kv(A + "attention.head_count", 4, NH), kv(A + "attention.head_count_kv", 4, NKV),
           kv(A + "rope.dimension_sections", 9, (5, [ROPE // 2 // 3 + 1, ROPE // 2 // 3 + 1, ROPE // 2 - 2 * (ROPE // 2 // 3 + 1), 0])),
           kv(A + "rope.freq_base", 6, BASE_THETA), kv(A + "attention.layer_norm_rms_epsilon", 6, EPS),
           kv(A + "expert_count", 4, NE), kv(A + "expert_used_count", 4, NUSED),
           kv(A + "attention.key_length", 4, D), kv(A + "attention.value_length", 4, D),
           kv(A + "expert_feed_forward_length", 4, FF), kv(A + "expert_shared_feed_forward_length", 4, FFS),
           kv(A + "ssm.conv_kernel", 4, KCONV), kv(A + "ssm.state_size", 4, S), kv(A + "ssm.group_count", 4, NK),
           kv(A + "ssm.time_step_rank", 4, NV), kv(A + "ssm.inner_size", 4, VD), kv(A + "full_attention_interval", 4, FAI),
           kv(A + "rope.dimension_count", 4, ROPE), kv(A + "hyper_connection.count", 4, HC),
           kv(A + "hyper_connection.low_rank", 4, LR), kv(A + "attention.indexer.head_count", 4, IDX_H),
           kv(A + "attention.indexer.key_length", 4, IDX_D), kv(A + "attention.indexer.top_k", 4, IDX_BUDGET),
           kv(A + "attention.compress_ratios", 9, (5, [0 if REC[i] else IDX_RATIO for i in range(NL)])),
           kv(A + "ple.layers", 9, (5, [PLE_LAYER])), kv(A + "ple.ngram_size", 4, NG), kv(A + "ple.heads_per_ngram", 4, HPN),
           kv(A + "ple.conv_kernel", 4, PLE_K), kv(A + "ple.eos_token_id", 4, EOS),
           kv(A + "embedding_length_per_layer_input", 4, PLE_D),
           kv(A + "ple.layer_multipliers", 9, (10, mult)), kv(A + "ple.head_offsets", 9, (10, offs)),
           kv(A + "ple.head_vocab_sizes", 9, (10, sizes)), kv("split.no", 4, 0), kv("split.count", 4, 3),
           kv("split.tensors.count", 5, len(tensors))]
    os.makedirs(d, exist_ok=True)
    half = len(tensors) // 2
    sz = [write_shard(os.path.join(d, "shard1.header"), kvs, []),
          write_shard(os.path.join(d, "shard2.header"), [kv("split.no", 4, 1)], tensors[:half]),
          write_shard(os.path.join(d, "shard3.header"), [kv("split.no", 4, 2)], tensors[half:])]
    return sz


def write_image(d, sizes, path, base):
    with open(path, "wb") as f:
        f.write(bytes(rng.getrandbits(8) for _ in range(base)))
        for i, s in enumerate(sizes):
            b = open(os.path.join(d, "shard%d.header" % (i + 1)), "rb").read()
            assert len(b) == s
            f.write(b + b"\0" * ((s + 4095) // 4096 * 4096 - s))


# ---- HF-literal float64 forward ----
def mv(w, x): return [sum(a * b for a, b in zip(r, x)) for r in w]
def sig(x): return 1 / (1 + math.exp(-x))
def silu(x): return x / (1 + math.exp(-x))
def softplus(x): return x if x > 20 else math.log1p(math.exp(x))


def rms_hf(x, w, g=None, plus1=True):
    g = g or len(x); out = []
    for o in range(0, len(x), g):
        seg = x[o:o + g]; r = 1 / math.sqrt(sum(v * v for v in seg) / g + EPS)
        out += [v * r * ((1 + w[o + i]) if plus1 else w[o + i]) for i, v in enumerate(seg)]
    return out


def gated_residual(m, pre, x, combine=True):
    xn = rms_hf(x, m[pre + ".norm"].v[0], E)
    lw = [silu(v / HC) for v in mv(m[pre + ".down"].v, xn)]
    lw = [sig(v) for v in mv(m[pre + ".up"].v, lw)]
    mixed = [sum(lw[s * E + i] * xn[s * E + i] for s in range(HC)) / HC for i in range(E)]
    if not combine: return mixed
    inj = [2 * sig(v / HC) for v in mv(m[pre + ".inject"].v, xn)]
    return mixed, x, inj


def causal_conv(seq, w, dil):
    """HF causal_conv1d_fn: F.conv1d(padding=(K-1)*dil)[:, :, :T], then silu.  seq[t][c], w[c][k]."""
    K, T = len(w[0]), len(seq); pad = (K - 1) * dil
    out = []
    for t in range(T):
        row = []
        for c in range(len(w)):
            a = 0.0
            for k in range(K):
                src = t + k * dil - pad
                if src >= 0: a += w[c][k] * seq[src][c]
            row.append(silu(a))
        out.append(row)
    return out


def shift_ignore_eos(hist, shift):
    out = []
    for p in range(len(hist)):
        prev = max([q for q in range(p) if hist[q] == EOS], default=-1)
        pos_in_seg = p - (prev + 1); src = p - shift
        out.append(hist[src] if pos_in_seg >= shift and src >= 0 else EOS)
    return out


def qsa_selection(i):
    """HF select_compression_indices for one unpadded query at position i: the token set it keeps."""
    qc = i + 1; complete = qc // IDX_RATIO
    k = min(IDX_BUDGET // IDX_RATIO, (IDX_BUDGET and complete) if True else 0)
    groups = list(range(complete))[:IDX_BUDGET // IDX_RATIO]  # all scores finite, any order
    sel = {g * IDX_RATIO + o for g in groups for o in range(IDX_RATIO)}
    sel |= {complete * IDX_RATIO + o for o in range(IDX_RATIO - 1) if complete * IDX_RATIO + o < qc}
    return sel


def f16r(v): return struct.unpack('<e', struct.pack('<e', f32r(v)))[0]


def hf_forward(m, toks, half_kv=False):
    L = len(toks)
    x = [list(m["embed"].v[t]) * HC for t in toks]
    mult, offs, sizes, prow = ple_consts()
    cos_sin = []
    for p in range(L):
        inv = [1.0 / (BASE_THETA ** (j / ROPE)) for j in range(0, ROPE, 2)]
        fr = [p * f for f in inv]; fr = fr + fr
        cos_sin.append(([math.cos(f) for f in fr], [math.sin(f) for f in fr]))
    def rope(v, cs):
        c, s = cs; r = ROPE // 2
        rot = [-v[i + r] for i in range(r)] + [v[i] for i in range(r)]
        return [v[i] * c[i] + rot[i] * s[i] for i in range(ROPE)] + v[ROPE:]
    routes = [[None] * NL for _ in range(L)]
    for il in range(NL):
        p = "L%d." % il
        if il == PLE_LAYER:
            hist = [EOS] * (NG - 1) + toks
            sh = [shift_ignore_eos(hist, s) for s in range(NG)]
            ids = [[] for _ in range(L)]
            for n in range(2, NG + 1):
                for t in range(L):
                    q = t + NG - 1
                    mixed = sh[0][q] * mult[0]
                    for j in range(1, n): mixed ^= sh[j][q] * mult[j]
                    for g in range(HPN):
                        h = (n - 2) * HPN + g
                        ids[t].append(mixed % sizes[h] + offs[h])
            gvs, gvn = [], []
            for t in range(L):
                emb = sum((m["ple_table"].v[r] for r in ids[t]), [])
                key = rms_hf(mv(m[p + "ple_key"].v, emb), m[p + "ple_nkey"].v[0], E)
                val = mv(m[p + "ple_val"].v, emb)
                qn = rms_hf(x[t], m[p + "ple_nquery"].v[0], E)
                gv = []
                for s in range(HC):
                    g = sum(key[s * E + i] * qn[s * E + i] for i in range(E)) / math.sqrt(E)
                    g = math.sqrt(max(abs(g), 1e-6)) * ((g > 0) - (g < 0))
                    gv += [sig(g) * v for v in val]
                gvs.append(gv); gvn.append(rms_hf(gv, m[p + "ple_nconv"].v[0], E))
            conv = causal_conv(gvn, m[p + "ple_conv"].v, NG)
            x = [[x[t][c] + gvs[t][c] + conv[t][c] for c in range(HC * E)] for t in range(L)]
        mixes = [gated_residual(m, p + "ahc", x[t]) for t in range(L)]
        h = [mx[0] for mx in mixes]
        if REC[il]:
            qkv = [mv(m[p + "qkv"].v, h[t]) for t in range(L)]
            cv = causal_conv(qkv, m[p + "conv"].v, 1)
            st = [[[0.0] * S for _ in range(S)] for _ in range(NV)]
            outs = []
            for t in range(L):
                z = mv(m[p + "z"].v, h[t]); bb = mv(m[p + "b"].v, h[t]); aa = mv(m[p + "a"].v, h[t])
                q = [cv[t][i * S:(i + 1) * S] for i in range(NK)]
                k = [cv[t][KD + i * S:KD + (i + 1) * S] for i in range(NK)]
                v = [cv[t][2 * KD + i * S:2 * KD + (i + 1) * S] for i in range(NV)]
                R = NV // NK
                q = [q[hh // R] for hh in range(NV)]; k = [k[hh // R] for hh in range(NV)]   # repeat_interleave
                l2 = lambda u: [e / math.sqrt(sum(f * f for f in u) + 1e-6) for e in u]
                o = []
                for hh in range(NV):
                    qh = [e / math.sqrt(S) for e in l2(q[hh])]; kh = l2(k[hh])
                    g = -math.exp(m[p + "A_log"].v[0][hh]) * softplus(aa[hh] + m[p + "dt_bias"].v[0][hh])
                    beta = sig(bb[hh]); dec = math.exp(g); M = st[hh]
                    for kd in range(S):
                        for vd in range(S): M[kd][vd] *= dec
                    kvm = [sum(M[kd][vd] * kh[kd] for kd in range(S)) for vd in range(S)]
                    dl = [(v[hh][vd] - kvm[vd]) * beta for vd in range(S)]
                    for kd in range(S):
                        for vd in range(S): M[kd][vd] += kh[kd] * dl[vd]
                    core = [sum(M[kd][vd] * qh[kd] for kd in range(S)) for vd in range(S)]
                    r = 1 / math.sqrt(sum(e * e for e in core) / S + EPS)
                    o += [core[vd] * r * m[p + "lnorm"].v[0][vd] * sig(z[hh * S + vd]) for vd in range(S)]
                outs.append(mv(m[p + "out"].v, o))
        else:
            Ks, Vs, outs = [], [], []
            for t in range(L):
                qf = mv(m[p + "q"].v, h[t]); kf = mv(m[p + "k"].v, h[t]); vf = mv(m[p + "v"].v, h[t])
                qs = [rope(rms_hf(qf[i * 2 * D:i * 2 * D + D], m[p + "qn"].v[0]), cos_sin[t]) for i in range(NH)]
                gate = sum((qf[i * 2 * D + D:(i + 1) * 2 * D] for i in range(NH)), [])
                Ks.append([rope(rms_hf(kf[i * D:(i + 1) * D], m[p + "kn"].v[0]), cos_sin[t]) for i in range(NKV)])
                Vs.append([vf[i * D:(i + 1) * D] for i in range(NKV)])
                if half_kv:                                              # firmware KV cache rounding
                    Ks[-1] = [[f16r(e) for e in kk] for kk in Ks[-1]]; Vs[-1] = [[f16r(e) for e in vv] for vv in Vs[-1]]
                sel = sorted(qsa_selection(t))
                assert sel == list(range(t + 1)), "QSA selection is not dense causal"
                o = []
                for hh in range(NH):
                    kvh = hh // (NH // NKV)                                  # repeat_kv
                    sc = [sum(a * b for a, b in zip(qs[hh], Ks[j][kvh])) * D ** -0.5 for j in sel]
                    mx = max(sc); e = [math.exp(s - mx) for s in sc]; z = sum(e)
                    o += [sum(e[n] / z * Vs[j][kvh][i] for n, j in enumerate(sel)) for i in range(D)]
                o = [o[i] * sig(gate[i]) for i in range(NH * D)]
                outs.append(mv(m[p + "o"].v, o))
        x = [[mixes[t][1][s * E + i] + outs[t][i] * mixes[t][2][s] for s in range(HC) for i in range(E)] for t in range(L)]
        for t in range(L):
            hm, hyp, inj = gated_residual(m, p + "mhc", x[t])
            lg = mv(m[p + "router"].v, hm); mx = max(lg); pr = [math.exp(v - mx) for v in lg]; z = sum(pr)
            pr = [v / z for v in pr]
            top = sorted(range(NE), key=lambda e: (-pr[e], e))[:NUSED]
            ws = sum(pr[e] for e in top); tw = [pr[e] / ws for e in top]
            routes[t][il] = (top, tw)
            acc = [0.0] * E
            for e, wgt in zip(top, tw):
                g = mv(m[p + "egate"][e].v, hm); u = mv(m[p + "eup"][e].v, hm)
                dd = mv(m[p + "edown"][e].v, [silu(a) * b for a, b in zip(g, u)])
                acc = [a + wgt * b for a, b in zip(acc, dd)]
            sd = mv(m[p + "sdown"].v, [silu(a) * b for a, b in zip(mv(m[p + "sgate"].v, hm), mv(m[p + "sup"].v, hm))])
            sg = sig(mv(m[p + "sgw"].v, hm)[0])
            y = [a + sg * b for a, b in zip(acc, sd)]
            x[t] = [hyp[s * E + i] + y[i] * inj[s] for s in range(HC) for i in range(E)]
    res = []
    for t in range(L):
        hf = gated_residual(m, "mix", x[t], combine=False)
        res.append((routes[t], hf, mv(m["lm_head"].v, hf)))
    return res


# ---- run C ----
def run_c(binary, image, base, toks, by_fd=True):
    if by_fd:
        fd = os.open(image, os.O_RDONLY)
        try:
            p = subprocess.run([binary, str(fd), str(base)] + [str(t) for t in toks], pass_fds=(fd,),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        finally:
            os.close(fd)
    else:
        p = subprocess.run([binary, image, str(base)] + [str(t) for t in toks], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.returncode, p.stdout, p.stderr.decode()


def parse_c(b):
    recs, o = [], 0
    while o < len(b):
        assert b[o:o + 7] == b"NXREFv1" and b[o + 7] in (0, 104), "bad magic"; o += 8
        pos, tok, nl, nu, nv, hd = struct.unpack_from("<6I", b, o); o += 24
        routes = []
        for _ in range(nl):
            ids = list(struct.unpack_from("<%di" % nu, b, o)); o += 4 * nu
            w = list(struct.unpack_from("<%df" % nu, b, o)); o += 4 * nu
            routes.append((ids, w))
        h = list(struct.unpack_from("<%df" % hd, b, o)); o += 4 * hd
        lg = list(struct.unpack_from("<%df" % nv, b, o)); o += 4 * nv
        recs.append((pos, tok, routes, h, lg))
    return recs


def compare(c, ref, toks, tol=2e-4):
    worst = 0.0
    if len(c) != len(ref): return False, "record count %d != %d" % (len(c), len(ref))
    for t, (cr, rr) in enumerate(zip(c, ref)):
        pos, tok, routes, h, lg = cr
        if pos != t or tok != toks[t]: return False, "pos/token header"
        for il in range(NL):
            if routes[il][0] != rr[0][il][0]:
                return False, "pos %d layer %d experts %s != %s" % (t, il, routes[il][0], rr[0][il][0])
            for a, b in zip(routes[il][1], rr[0][il][1]):
                if abs(a - b) > 1e-5: return False, "pos %d layer %d weight %g vs %g" % (t, il, a, b)
        for name, cv, rv in (("hidden", h, rr[1]), ("logits", lg, rr[2])):
            scale = max(abs(v) for v in rv)
            err = max(abs(a - b) for a, b in zip(cv, rv)) / scale
            worst = max(worst, err)
            if err > tol: return False, "pos %d %s rel err %.3g" % (t, name, err)
        ca = max(range(len(lg)), key=lambda i: lg[i]); ra = max(range(len(rr[2])), key=lambda i: rr[2][i])
        if ca != ra: return False, "pos %d argmax %d != %d" % (t, ca, ra)
    return True, "max rel err %.3g" % worst


def main():
    os.makedirs(SCR, exist_ok=True)
    m = build()
    _, _, _, prow = ple_consts()
    m["ple_table"] = W(prow, PLE_D, IQ4_NL, 1.0)
    fails = 0
    def check(ok, what):
        nonlocal fails
        print(("PASS " if ok else "FAIL ") + what); fails += 0 if ok else 1
    sizes = write_model(convert(m), SCR)
    tab = os.path.join(SCR, "next_reference_table.h")
    with open(tab, "w") as f:
        subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tests", "next_reference_table.py"), SCR,
                        "--sizes", ",".join(map(str, sizes))], stdout=f, check=True)
    binary = os.path.join(SCR, "next_reference")
    subprocess.run(["gcc", "-O3", "-ffp-contract=off", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + SCR,
                    "-o", binary, os.path.join(ROOT, "tests", "next_reference.c"), "-lm"], check=True)
    binary_h = binary + "_halfkv"
    subprocess.run(["gcc", "-O3", "-ffp-contract=off", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DNX_HALF_KV", "-I" + SCR,
                    "-o", binary_h, os.path.join(ROOT, "tests", "next_reference.c"), "-lm"], check=True)
    base = 3 * 4096 + 123
    image = os.path.join(SCR, "image.bin")
    write_image(SCR, sizes, image, base)
    ref = hf_forward(m, TOKENS)
    rc, out, err = run_c(binary, image, base, TOKENS)
    check(rc == 0, "C reference ran via borrowed fd (rc %d) %s" % (rc, err.strip().splitlines()[-1:] if rc else ""))
    if rc == 0:
        ok, msg = compare(parse_c(out), ref, TOKENS); check(ok, "C matches HF-literal forward, %d positions: %s" % (len(TOKENS), msg))
        check(out[7] == 0 and "kv=fp32" in err, "default build reports fp32 KV (magic[7]=0)")
    ref_h = hf_forward(m, TOKENS, half_kv=True)
    rch, outh, errh = run_c(binary_h, image, base, TOKENS)
    check(rch == 0 and outh[7] == 104 and "kv=fp16" in errh, "-DNX_HALF_KV build reports fp16 KV (magic[7]='h')")
    if rch == 0 and rc == 0:
        ok, msg = compare(parse_c(outh), ref_h, TOKENS, tol=1e-5); check(ok, "-DNX_HALF_KV matches fp16-KV forward: " + msg)
        ok, msg = compare(parse_c(out), ref, TOKENS, tol=1e-5); check(ok, "default matches fp32-KV forward at 1e-5: " + msg)
        _, m1 = compare(parse_c(out), ref_h, TOKENS, tol=1e-5); _, m2 = compare(parse_c(outh), ref, TOKENS, tol=1e-5)
        check(outh[8:] != out[8:], "fp16 KV changes the output bits (cross: default vs fp16-ref %s; fp16 vs fp32-ref %s)" % (m1, m2))
    rc2, out2, _ = run_c(binary, image, base, TOKENS[:2], by_fd=False)
    check(rc2 == 0 and out2 == out[:len(out2)], "path open + prefix run bit-identical to first 2 positions")
    rc3, _, err3 = run_c(binary, image, base + 4096, TOKENS[:1])
    check(rc3 != 0 and "header mismatch" in err3, "wrong BASE rejected")
    rc4, _, err4 = run_c(binary, image, base, [VOCAB])
    check(rc4 != 0, "out-of-vocab token rejected")
    if all(os.path.exists(os.path.join(GGML_SRC, f)) for f in ("ggml-quants.c", "ggml-common.h")):
        extract_oracle(GGML_SRC, os.path.join(SCR, "oracle_ggml.c"))
        ub = os.path.join(SCR, "next_reference_unit")
        subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-std=c11", "-Wall", "-Wno-unused-function", "-I" + SCR,
                        "-I" + os.path.join(ROOT, "tests"), "-I" + GGML_SRC, "-o", ub,
                        os.path.join(ROOT, "tests", "next_reference_unit.c"), "-lm"], check=True)
        u = subprocess.run([ub], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        sys.stdout.write(u.stdout.decode())
        check(u.returncode == 0, "unit harness (decoders vs ggml, fp16 vs _Float16)")
    else:
        print("SKIP unit harness: no ggml-quants.c/ggml-common.h in " + GGML_SRC)
    for label, kw in (("without V-head reorder", dict(reorder=False)), ("without +1 norm folding", dict(plus1=False))):
        d2 = os.path.join(SCR, "neg")
        s2 = write_model(convert(m, **kw), d2)
        assert s2 == sizes
        im2 = os.path.join(d2, "image.bin"); write_image(d2, s2, im2, base)
        rc5, out5, err5 = run_c(binary, im2, base, TOKENS)
        ok, msg = compare(parse_c(out5), ref, TOKENS) if rc5 == 0 else (False, "rc %d" % rc5)
        check(rc5 == 0 and not ok, "negative control %s detected (%s)" % (label, msg))
    print("RESULT", "PASS" if not fails else "FAIL (%d)" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
