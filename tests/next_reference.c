/* next_reference.c -- independent scalar CPU reference for Qwen3.8-Flash-Next
 * (GGUF arch qwen4exp, Unsloth UD-Q4_K_XL) bounded text forward.
 * Math follows HF modeling_qwen4_exp.py; tensor conventions follow the llama.cpp
 * converter (qwen.py/qwen4exp.py).  No frameworks, no threads, libm only.
 *
 * BUILD (target, no frameworks):
 *   python3 tests/next_reference_table.py build/next-input > build/ref-test/next_reference_table.h
 *   gcc -O3 -ffp-contract=off -std=c11 -Ibuild/ref-test -o build/ref-test/next_reference \
 *       tests/next_reference.c -lm
 *
 * INVOCATION:
 *   next_reference FD BASE TOK0 [TOK1 ...] > out.bin
 *     FD    decimal number of an already-open, read-only fd (borrowed; never closed,
 *           only pread() is used).  May also be a path (opened O_RDONLY) for tests.
 *     BASE  uint64 byte offset of the start of shard1 on that fd.  The image is the
 *           4 shards concatenated in order, each padded with zeros to a 4096 multiple;
 *           every tensor offset in the generated table is relative to BASE.
 *           At start every shard header is re-read and checked (FNV-1a 64) against
 *           the table, so a wrong BASE or image fails before any math.
 *     TOK*  1..NX_MAXPOS token ids, processed as positions 0,1,... with no BOS
 *           inserted.  Tokenizer note: 248045='<|im_start|>', 846='user',
 *           872='nder' (so "<|im_start|>user" is 248045 846).
 *   Single thread, deterministic.  RSS ~ 0.3 GiB (64 MiB read buffer, 113 MiB
 *   delta-net state).  Exit 0 on success; nonzero + message on stderr otherwise.
 *
 * BUILD OPTION -DNX_HALF_KV: K (after k_norm and RoPE) and V of the full-attention
 *   layers are rounded to IEEE binary16 (round to nearest, ties to even) when
 *   written to the KV cache, and read back as float -- the firmware KV rounding.
 *   Default (no flag) keeps them float32.  The mode is visible in magic[7] and on
 *   stderr ("kv=fp16"/"kv=fp32").  Nothing else changes.
 *
 * OUTPUT (stdout, little-endian binary; one record per position p, in order):
 *   char    magic[8]  = "NXREFv1" then magic[7] = 0 (fp32 KV) or 'h' (-DNX_HALF_KV)
 *   uint32  pos, token, n_layer(48), n_used(10), n_vocab(248320), hidden(2560)
 *   per layer l = 0..n_layer-1:
 *     int32   expert_id[n_used]      descending softmax prob (ties: lower id first)
 *     float32 expert_weight[n_used]  renormalised top-k weight actually applied
 *   float32 hidden_final[hidden]     output of the final hyper-connection mixer
 *                                    (the vector fed to output.weight)
 *   float32 logits[n_vocab]
 *   A text summary (per-position top-5 logits, layer 0/last experts) goes to stderr.
 *
 * NUMERICS: weights are dequantised exactly (ggml block formats re-implemented
 * here from the format layout), activations stay float32, every dot product and
 * reduction accumulates in double, sequential index order.  No activation
 * quantisation.  Positions are processed one at a time with recurrent state,
 * mathematically equal to the HF full-prompt forward.
 *
 * CONVENTIONS (verified against the staged converter sources):
 *   - every RMSNorm gamma in the GGUF already has HF's (1+w) folded in, except
 *     ssm_norm (RMSNormGated, raw); so all gammas are multiplied as stored.
 *   - ssm_a = -exp(A_log); g = ssm_a * softplus(alpha + ssm_dt.bias).
 *   - delta-net V heads are stored tiled: GGUF v-head h uses k-head h % n_k
 *     (the converter permuted qkv V rows, z rows, alpha/beta, A, dt, conv V
 *     channels and ssm_out columns consistently).
 *   - attn_q rows are [q(256) | gate(256)] per head; GQA head h uses kv h/(nh/nkv).
 *   - QSA indexer: with <= indexer_top_k (2048) tokens every causal token is
 *     selected, so attention is dense causal; indexer tensors are not read.
 *   - PLE (layer NX_PLE_LAYER, HF ple_layer_ids is 1-based) runs before that
 *     layer's attention hyper-connection mix; n-gram hash uses the GGUF
 *     multipliers/offsets/sizes, missing or post-EOS predecessors read as EOS.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { const char *name; int type; int64_t ne[3]; uint64_t off; uint64_t nbytes; } nx_tensor;
#include "next_reference_table.h"

#ifndef NX_MAXPOS
#define NX_MAXPOS 64
#endif
#define E NX_N_EMBD
#define HCD (NX_HC * NX_N_EMBD)
#define KD (NX_SSM_STATE * NX_SSM_GROUP)          /* q (and k) width of delta net */
#define VD (NX_SSM_STATE * NX_SSM_DT_RANK)        /* v width */
#define CONV_CH (2 * KD + VD)
#define QFULL (NX_N_HEAD * NX_HEAD_DIM * 2)
#define KVD (NX_N_HEAD_KV * NX_HEAD_DIM)
#define PLE_NH ((NX_PLE_NGRAM > 1 ? NX_PLE_NGRAM - 1 : 0) * NX_PLE_HEADS_PER_NGRAM)
#define CHUNK (64u << 20)

enum { T_F32 = 0, T_F16 = 1, T_Q5_1 = 7, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_IQ4_NL = 20, T_BF16 = 30 };

static int g_fd = -1;
static uint64_t g_base;
static unsigned char *g_buf;
static float *g_row;

static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fputs("next_reference: ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr);
    va_end(ap); exit(2);
}

static void rd(void *dst, uint64_t n, uint64_t off) {
    unsigned char *p = dst;
    while (n) {
        ssize_t r = pread(g_fd, p, n > (1u << 30) ? (1u << 30) : n, (off_t)(g_base + off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die("pread %llu bytes at %llu: %s", (unsigned long long)n,
                        (unsigned long long)(g_base + off), r < 0 ? strerror(errno) : "short read");
        p += r; n -= (uint64_t)r; off += (uint64_t)r;
    }
}

/* ---- ggml block formats ---- */
static void type_block(int t, int *be, int *bb) {
    switch (t) {
    case T_F32: *be = 1; *bb = 4; return;
    case T_F16: case T_BF16: *be = 1; *bb = 2; return;
    case T_Q5_1: *be = 32; *bb = 24; return;
    case T_Q8_0: *be = 32; *bb = 34; return;
    case T_Q4_K: *be = 256; *bb = 144; return;
    case T_Q5_K: *be = 256; *bb = 176; return;
    case T_IQ4_NL: *be = 32; *bb = 18; return;
    }
    die("unsupported ggml type %d", t);
}
static uint64_t row_bytes(const nx_tensor *t) {
    int be, bb; type_block(t->type, &be, &bb);
    if (t->ne[0] % be) die("%s: row %lld not a block multiple", t->name, (long long)t->ne[0]);
    return (uint64_t)(t->ne[0] / be) * (uint64_t)bb;
}

static float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { /* subnormal: value = m * 2^-24 */
            float f = (float)m * (1.0f / 16777216.0f);
            return s ? -f : f;
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
/* float -> binary16, round to nearest even; overflow -> inf, NaN kept quiet */
static inline uint16_t f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, ef = (x >> 23) & 0xff, m = x & 0x7fffff;
    int32_t e = (int32_t)ef - 127 + 15;
    if (ef == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 | (m >> 13) : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {                                    /* half subnormal (or zero) */
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t sh = (uint32_t)(14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff, h = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) h++;   /* carry may reach exponent/inf: correct */
    return (uint16_t)h;
}
static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static void scale_min_k4(int j, const unsigned char *q, int *d, int *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static const int8_t IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static void dequant(int t, const unsigned char *s, float *y, int64_t n) {
    int64_t i; int j, l;
    switch (t) {
    case T_F32: memcpy(y, s, (size_t)n * 4); return;
    case T_F16: for (i = 0; i < n; i++) y[i] = h2f(le16(s + 2 * i)); return;
    case T_BF16:
        for (i = 0; i < n; i++) { uint32_t u = (uint32_t)le16(s + 2 * i) << 16; memcpy(&y[i], &u, 4); }
        return;
    case T_Q8_0:
        for (i = 0; i < n; i += 32, s += 34) {
            float d = h2f(le16(s));
            for (j = 0; j < 32; j++) y[i + j] = d * (float)(int8_t)s[2 + j];
        }
        return;
    case T_Q5_1:
        for (i = 0; i < n; i += 32, s += 24) {
            float d = h2f(le16(s)), m = h2f(le16(s + 2));
            uint32_t qh = (uint32_t)s[4] | ((uint32_t)s[5] << 8) | ((uint32_t)s[6] << 16) | ((uint32_t)s[7] << 24);
            const unsigned char *qs = s + 8;
            for (j = 0; j < 16; j++) {
                int x0 = (qs[j] & 0xF) | (int)(((qh >> j) & 1) << 4);
                int x1 = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1) << 4);
                y[i + j] = (float)x0 * d + m;
                y[i + j + 16] = (float)x1 * d + m;
            }
        }
        return;
    case T_IQ4_NL:
        for (i = 0; i < n; i += 32, s += 18) {
            float d = h2f(le16(s));
            for (j = 0; j < 16; j++) {
                y[i + j] = d * (float)IQ4NL[s[2 + j] & 0xF];
                y[i + j + 16] = d * (float)IQ4NL[s[2 + j] >> 4];
            }
        }
        return;
    case T_Q4_K:
    case T_Q5_K:
        for (i = 0; i < n; i += 256) {
            float d = h2f(le16(s)), dmin = h2f(le16(s + 2));
            const unsigned char *sc = s + 4, *qh = s + 16;
            const unsigned char *ql = t == T_Q4_K ? s + 16 : s + 48;
            for (j = 0; j < 4; j++) {
                int a, b, c, e2;
                scale_min_k4(2 * j, sc, &a, &b);
                scale_min_k4(2 * j + 1, sc, &c, &e2);
                float d1 = d * (float)a, m1 = dmin * (float)b, d2 = d * (float)c, m2 = dmin * (float)e2;
                for (l = 0; l < 32; l++) {
                    int lo = ql[32 * j + l] & 0xF, hi = ql[32 * j + l] >> 4;
                    if (t == T_Q5_K) {
                        lo += (qh[l] >> (2 * j)) & 1 ? 16 : 0;
                        hi += (qh[l] >> (2 * j + 1)) & 1 ? 16 : 0;
                    }
                    y[i + 64 * j + l] = d1 * (float)lo - m1;
                    y[i + 64 * j + 32 + l] = d2 * (float)hi - m2;
                }
            }
            s += t == T_Q4_K ? 144 : 176;
        }
        return;
    }
    die("unsupported ggml type %d", t);
}

/* ---- tensors ---- */
static const nx_tensor *T(const char *fmt, ...) {
    char name[128]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
    for (int i = 0; i < NX_N_TENSOR; i++) if (!strcmp(NX_T[i].name, name)) return &NX_T[i];
    die("tensor %s missing", name); return NULL;
}
static const nx_tensor *TD(int64_t n0, int64_t n1, int64_t n2, const char *fmt, int il) {
    const nx_tensor *t = T(fmt, il);
    if (t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2)
        die("%s dims %lld,%lld,%lld expected %lld,%lld,%lld", t->name, (long long)t->ne[0], (long long)t->ne[1],
            (long long)t->ne[2], (long long)n0, (long long)n1, (long long)n2);
    return t;
}

/* y[ne1] = W(expert e) x[ne0] */
static void mv(const nx_tensor *t, int64_t e, const float *x, float *y) {
    uint64_t rb = row_bytes(t), off = t->off + (uint64_t)e * (uint64_t)t->ne[1] * rb;
    int64_t rows = t->ne[1], per = (int64_t)(CHUNK / rb);
    if (e < 0 || e >= t->ne[2]) die("%s: expert %lld out of range", t->name, (long long)e);
    if (per < 1) die("%s: row too large", t->name);
    for (int64_t r0 = 0; r0 < rows; r0 += per) {
        int64_t nr = rows - r0 < per ? rows - r0 : per;
        rd(g_buf, (uint64_t)nr * rb, off + (uint64_t)r0 * rb);
        for (int64_t r = 0; r < nr; r++) {
            dequant(t->type, g_buf + (uint64_t)r * rb, g_row, t->ne[0]);
            double acc = 0;
            for (int64_t i = 0; i < t->ne[0]; i++) acc += (double)g_row[i] * (double)x[i];
            y[r0 + r] = (float)acc;
        }
    }
}
/* one dequantised row (row index over ne1*ne2) */
static void row(const nx_tensor *t, int64_t r, float *y) {
    uint64_t rb = row_bytes(t);
    if (r < 0 || r >= t->ne[1] * t->ne[2]) die("%s: row %lld out of range", t->name, (long long)r);
    rd(g_buf, rb, t->off + (uint64_t)r * rb);
    dequant(t->type, g_buf, y, t->ne[0]);
}
/* whole small F32 tensor */
static void vec(const nx_tensor *t, float *y, int64_t n) {
    if (t->type != T_F32 || t->ne[0] * t->ne[1] * t->ne[2] != n) die("%s: expected F32[%lld]", t->name, (long long)n);
    rd(y, (uint64_t)n * 4, t->off);
}

static float sigm(double x) { return (float)(1.0 / (1.0 + exp(-x))); }
static float silu(double x) { return (float)(x / (1.0 + exp(-x))); }
static double softplus(double x) { return x > 20.0 ? x : log1p(exp(x)); }

/* RMSNorm over groups of g, times stored (already 1+w folded) gamma */
static void rmsn(const float *x, int64_t n, int64_t g, const float *w, float *y) {
    for (int64_t o = 0; o < n; o += g) {
        double ss = 0;
        for (int64_t i = 0; i < g; i++) ss += (double)x[o + i] * x[o + i];
        double sc = 1.0 / sqrt(ss / (double)g + (double)NX_RMS_EPS);
        for (int64_t i = 0; i < g; i++) y[o + i] = (float)((double)x[o + i] * sc) * w[o + i];
    }
}

/* ---- state ---- */
static float *kc[NX_N_LAYER], *vc[NX_N_LAYER];      /* [MAXPOS][KVD] */
static float *gs[NX_N_LAYER], *gconv[NX_N_LAYER];   /* [DT][S][S], [CONV-1][CONV_CH] */
static float *ple_hist;                              /* [MAXPOS][HCD] normalised gated value */
static int toks[NX_MAXPOS];

/* hyper-connection mix: mixed[E] and (if inj) inj[HC] = 2*sigmoid(W x/hc) */
static void hc_mix(const float *x, const char *pre, int il, float *mixed, float *inj) {
    static float w[HCD], xn[HCD], gate[HCD], lo[NX_HC_LR];
    char nm[96];
    snprintf(nm, sizeof nm, "%s_norm.weight", pre); vec(TD(HCD, 1, 1, nm, il), w, HCD);
    rmsn(x, HCD, E, w, xn);
    snprintf(nm, sizeof nm, "%s_down.weight", pre); mv(TD(HCD, NX_HC_LR, 1, nm, il), 0, xn, lo);
    for (int i = 0; i < NX_HC_LR; i++) lo[i] = silu((double)lo[i] / NX_HC);
    snprintf(nm, sizeof nm, "%s_up.weight", pre); mv(TD(NX_HC_LR, HCD, 1, nm, il), 0, lo, gate);
    for (int i = 0; i < E; i++) {
        double a = 0;
        for (int s = 0; s < NX_HC; s++) a += (double)(sigm(gate[s * E + i]) * xn[s * E + i]);
        mixed[i] = (float)(a / NX_HC);
    }
    if (inj) {
        snprintf(nm, sizeof nm, "%s_inject.weight", pre); mv(TD(HCD, NX_HC, 1, nm, il), 0, xn, inj);
        for (int s = 0; s < NX_HC; s++) inj[s] = 2.0f * sigm((double)inj[s] / NX_HC);
    }
}
static void hc_add(float *x, const float *y, const float *inj) {
    for (int s = 0; s < NX_HC; s++)
        for (int i = 0; i < E; i++) x[s * E + i] += y[i] * inj[s];
}

static void attn_full(int il, int pos, const float *x, float *out) {
    static float q[QFULL], k[KVD], v[KVD], o[NX_N_HEAD * NX_HEAD_DIM], qn[NX_HEAD_DIM], kw[NX_HEAD_DIM], qw[NX_HEAD_DIM];
    static double sc[NX_MAXPOS];
    const int D = NX_HEAD_DIM, half = NX_ROPE_DIM / 2;
    mv(TD(E, QFULL, 1, "blk.%d.attn_q.weight", il), 0, x, q);
    mv(TD(E, KVD, 1, "blk.%d.attn_k.weight", il), 0, x, k);
    mv(TD(E, KVD, 1, "blk.%d.attn_v.weight", il), 0, x, v);
    vec(TD(D, 1, 1, "blk.%d.attn_q_norm.weight", il), qw, D);
    vec(TD(D, 1, 1, "blk.%d.attn_k_norm.weight", il), kw, D);
    double cs[NX_ROPE_DIM / 2], sn[NX_ROPE_DIM / 2];
    for (int i = 0; i < half; i++) {
        double th = (double)pos * pow((double)NX_ROPE_BASE, -2.0 * i / NX_ROPE_DIM);
        cs[i] = cos(th); sn[i] = sin(th);
    }
#define ROPE(p) for (int i = 0; i < half; i++) { double a = (p)[i], b = (p)[i + half]; \
        (p)[i] = (float)(a * cs[i] - b * sn[i]); (p)[i + half] = (float)(b * cs[i] + a * sn[i]); }
    for (int h = 0; h < NX_N_HEAD_KV; h++) { rmsn(k + h * D, D, D, kw, k + h * D); ROPE(k + h * D); }
#ifdef NX_HALF_KV
    for (int i = 0; i < KVD; i++) { k[i] = h2f(f2h(k[i])); v[i] = h2f(f2h(v[i])); }
#endif
    memcpy(kc[il] + (size_t)pos * KVD, k, sizeof k);
    memcpy(vc[il] + (size_t)pos * KVD, v, sizeof v);
    for (int h = 0; h < NX_N_HEAD; h++) {
        const float *gate = q + h * 2 * D + D;
        int kh = h / (NX_N_HEAD / NX_N_HEAD_KV);
        rmsn(q + h * 2 * D, D, D, qw, qn); ROPE(qn);
        double mx = -INFINITY, z = 0;
        for (int t = 0; t <= pos; t++) {
            const float *kt = kc[il] + (size_t)t * KVD + kh * D;
            double a = 0;
            for (int i = 0; i < D; i++) a += (double)qn[i] * kt[i];
            sc[t] = a / sqrt((double)D);
            if (sc[t] > mx) mx = sc[t];
        }
        for (int t = 0; t <= pos; t++) { sc[t] = exp(sc[t] - mx); z += sc[t]; }
        for (int i = 0; i < D; i++) {
            double a = 0;
            for (int t = 0; t <= pos; t++) a += sc[t] / z * vc[il][(size_t)t * KVD + kh * D + i];
            o[h * D + i] = (float)a * sigm(gate[i]);
        }
    }
#undef ROPE
    mv(TD(NX_N_HEAD * D, E, 1, "blk.%d.attn_output.weight", il), 0, o, out);
}

static void attn_linear(int il, const float *x, float *out) {
    static float qkv[CONV_CH], z[VD], b[NX_SSM_DT_RANK], a[NX_SSM_DT_RANK], cw[CONV_CH * NX_SSM_CONV], cv[CONV_CH];
    static float A[NX_SSM_DT_RANK], dtb[NX_SSM_DT_RANK], nw[NX_SSM_STATE], o[VD];
    const int S = NX_SSM_STATE, K = NX_SSM_CONV;
    mv(TD(E, CONV_CH, 1, "blk.%d.attn_qkv.weight", il), 0, x, qkv);
    mv(TD(E, VD, 1, "blk.%d.attn_gate.weight", il), 0, x, z);
    mv(TD(E, NX_SSM_DT_RANK, 1, "blk.%d.ssm_beta.weight", il), 0, x, b);
    mv(TD(E, NX_SSM_DT_RANK, 1, "blk.%d.ssm_alpha.weight", il), 0, x, a);
    vec(TD(K, CONV_CH, 1, "blk.%d.ssm_conv1d.weight", il), cw, (int64_t)CONV_CH * K);
    vec(TD(NX_SSM_DT_RANK, 1, 1, "blk.%d.ssm_a", il), A, NX_SSM_DT_RANK);
    vec(TD(NX_SSM_DT_RANK, 1, 1, "blk.%d.ssm_dt.bias", il), dtb, NX_SSM_DT_RANK);
    vec(TD(S, 1, 1, "blk.%d.ssm_norm.weight", il), nw, S);
    float *hist = gconv[il];                           /* hist[j][c], j=0 oldest */
    for (int c = 0; c < CONV_CH; c++) {
        double acc = 0;
        for (int j = 0; j < K - 1; j++) acc += (double)cw[c * K + j] * hist[(size_t)j * CONV_CH + c];
        acc += (double)cw[c * K + K - 1] * qkv[c];
        cv[c] = silu(acc);
    }
    for (int j = 0; j + 1 < K - 1; j++) memcpy(hist + (size_t)j * CONV_CH, hist + (size_t)(j + 1) * CONV_CH, CONV_CH * 4);
    memcpy(hist + (size_t)(K - 2) * CONV_CH, qkv, CONV_CH * 4);
    float *q = cv, *k = cv + KD, *v = cv + 2 * KD;
    for (int h = 0; h < NX_SSM_GROUP; h++) {
        double sq = 0, sk = 0;
        for (int i = 0; i < S; i++) { sq += (double)q[h * S + i] * q[h * S + i]; sk += (double)k[h * S + i] * k[h * S + i]; }
        double iq = 1.0 / sqrt(sq + 1e-6) / sqrt((double)S), ik = 1.0 / sqrt(sk + 1e-6);
        for (int i = 0; i < S; i++) { q[h * S + i] = (float)(q[h * S + i] * iq); k[h * S + i] = (float)(k[h * S + i] * ik); }
    }
    static double kv[NX_SSM_STATE], dl[NX_SSM_STATE];
    for (int h = 0; h < NX_SSM_DT_RANK; h++) {
        int kh = h % NX_SSM_GROUP;                     /* tiled V-head order */
        const float *qh = q + kh * S, *kk = k + kh * S, *vv = v + h * S;
        float *st = gs[il] + (size_t)h * S * S;        /* st[kd*S + vd] */
        float decay = (float)exp((double)A[h] * softplus((double)a[h] + dtb[h]));
        float beta = sigm(b[h]);
        for (int i = 0; i < S * S; i++) st[i] *= decay;
        for (int vd = 0; vd < S; vd++) kv[vd] = 0;
        for (int kd = 0; kd < S; kd++) for (int vd = 0; vd < S; vd++) kv[vd] += (double)st[kd * S + vd] * kk[kd];
        for (int vd = 0; vd < S; vd++) dl[vd] = (float)(((double)vv[vd] - kv[vd]) * beta);
        for (int kd = 0; kd < S; kd++) for (int vd = 0; vd < S; vd++) st[kd * S + vd] += (float)((double)kk[kd] * dl[vd]);
        double ss = 0;
        for (int vd = 0; vd < S; vd++) {
            double acc = 0;
            for (int kd = 0; kd < S; kd++) acc += (double)st[kd * S + vd] * qh[kd];
            o[h * S + vd] = (float)acc; ss += acc * acc;
        }
        double sc = 1.0 / sqrt(ss / S + (double)NX_RMS_EPS);
        for (int vd = 0; vd < S; vd++)
            o[h * S + vd] = (float)(o[h * S + vd] * sc) * nw[vd] * sigm(z[h * S + vd]);
    }
    mv(TD(VD, E, 1, "blk.%d.ssm_out.weight", il), 0, o, out);
}

static void moe(int il, const float *x, float *out, int32_t *ids, float *wts) {
    static float lg[NX_N_EXPERT], g[NX_N_FF_EXP], u[NX_N_FF_EXP], d[E], sw[E];
    static double p[NX_N_EXPERT], acc[E];
    static unsigned char used[NX_N_EXPERT];
    mv(TD(E, NX_N_EXPERT, 1, "blk.%d.ffn_gate_inp.weight", il), 0, x, lg);
    double mx = -INFINITY, zs = 0, ws = 0;
    for (int e = 0; e < NX_N_EXPERT; e++) if (lg[e] > mx) mx = lg[e];
    for (int e = 0; e < NX_N_EXPERT; e++) { p[e] = exp((double)lg[e] - mx); zs += p[e]; used[e] = 0; }
    for (int e = 0; e < NX_N_EXPERT; e++) p[e] /= zs;
    for (int j = 0; j < NX_N_EXPERT_USED; j++) {
        int best = -1;
        for (int e = 0; e < NX_N_EXPERT; e++) if (!used[e] && (best < 0 || p[e] > p[best])) best = e;
        used[best] = 1; ids[j] = best; ws += p[best];
    }
    for (int i = 0; i < E; i++) acc[i] = 0;
    const nx_tensor *tg = TD(E, NX_N_FF_EXP, NX_N_EXPERT, "blk.%d.ffn_gate_exps.weight", il);
    const nx_tensor *tu = TD(E, NX_N_FF_EXP, NX_N_EXPERT, "blk.%d.ffn_up_exps.weight", il);
    const nx_tensor *td = TD(NX_N_FF_EXP, E, NX_N_EXPERT, "blk.%d.ffn_down_exps.weight", il);
    for (int j = 0; j < NX_N_EXPERT_USED; j++) {
        wts[j] = (float)(p[ids[j]] / ws);
        mv(tg, ids[j], x, g); mv(tu, ids[j], x, u);
        for (int i = 0; i < NX_N_FF_EXP; i++) g[i] = silu(g[i]) * u[i];
        mv(td, ids[j], g, d);
        for (int i = 0; i < E; i++) acc[i] += (double)wts[j] * d[i];
    }
    mv(TD(E, NX_N_FF_SHEXP, 1, "blk.%d.ffn_gate_shexp.weight", il), 0, x, g);
    mv(TD(E, NX_N_FF_SHEXP, 1, "blk.%d.ffn_up_shexp.weight", il), 0, x, u);
    for (int i = 0; i < NX_N_FF_SHEXP; i++) g[i] = silu(g[i]) * u[i];
    mv(TD(NX_N_FF_SHEXP, E, 1, "blk.%d.ffn_down_shexp.weight", il), 0, g, d);
    vec(TD(E, 1, 1, "blk.%d.ffn_gate_inp_shexp.weight", il), sw, E);
    double sg = 0;
    for (int i = 0; i < E; i++) sg += (double)sw[i] * x[i];
    float sgs = sigm(sg);
    for (int i = 0; i < E; i++) out[i] = (float)(acc[i] + (double)(sgs * d[i]));
}

#if NX_PLE_LAYER >= 0
static void ple(int il, int pos, float *x) {
    static float emb[PLE_NH * NX_PLE_HEAD_DIM], key[HCD], val[E], qn[HCD], gv[HCD], w[HCD], cw[HCD * NX_PLE_CONV];
    const int D = NX_PLE_HEAD_DIM, NG = NX_PLE_NGRAM, KC = NX_PLE_CONV;
    const nx_tensor *te = T("per_layer_token_embd.weight");
    if (te->ne[0] != D) die("PLE row dim");
    for (int h = 0; h < PLE_NH; h++)
        if (NX_PLE_OFF[h] + NX_PLE_SIZE[h] > (uint64_t)te->ne[1]) die("PLE head %d past table", h);
    uint64_t ctx[16];
    int cut = 0;
    ctx[0] = (uint64_t)toks[pos];
    for (int s = 1; s < NG; s++) {
        int t = pos - s >= 0 ? toks[pos - s] : -1;
        cut = cut || t < 0 || t == NX_PLE_EOS;
        ctx[s] = cut ? (uint64_t)NX_PLE_EOS : (uint64_t)t;
    }
    for (int n = 2; n <= NG; n++) {
        uint64_t mixed = ctx[0] * NX_PLE_MULT[0];
        for (int j = 1; j < n; j++) mixed ^= ctx[j] * NX_PLE_MULT[j];
        for (int g = 0; g < NX_PLE_HEADS_PER_NGRAM; g++) {
            int h = (n - 2) * NX_PLE_HEADS_PER_NGRAM + g;
            row(te, (int64_t)(mixed % NX_PLE_SIZE[h] + NX_PLE_OFF[h]), emb + h * D);
        }
    }
    mv(TD(PLE_NH * D, HCD, 1, "blk.%d.ple_key.weight", il), 0, emb, key);
    vec(TD(HCD, 1, 1, "blk.%d.ple_norm_key.weight", il), w, HCD); rmsn(key, HCD, E, w, key);
    mv(TD(PLE_NH * D, E, 1, "blk.%d.ple_value.weight", il), 0, emb, val);
    vec(TD(HCD, 1, 1, "blk.%d.ple_norm_query.weight", il), w, HCD); rmsn(x, HCD, E, w, qn);
    for (int s = 0; s < NX_HC; s++) {
        double a = 0;
        for (int i = 0; i < E; i++) a += (double)key[s * E + i] * qn[s * E + i];
        a /= sqrt((double)E);
        double m = sqrt(fabs(a) > 1e-6 ? fabs(a) : 1e-6);
        float sg = sigm(a > 0 ? m : a < 0 ? -m : 0.0);
        for (int i = 0; i < E; i++) gv[s * E + i] = sg * val[i];
    }
    float *hn = ple_hist + (size_t)pos * HCD;
    vec(TD(HCD, 1, 1, "blk.%d.ple_norm_conv.weight", il), w, HCD); rmsn(gv, HCD, E, w, hn);
    vec(TD(KC, HCD, 1, "blk.%d.ple_conv1d.weight", il), cw, (int64_t)HCD * KC);
    for (int c = 0; c < HCD; c++) {
        double acc = 0;
        for (int j = 0; j < KC; j++) {
            int t = pos - NG * (KC - 1 - j);           /* dilation = ngram size */
            if (t >= 0) acc += (double)cw[c * KC + j] * ple_hist[(size_t)t * HCD + c];
        }
        x[c] += gv[c] + silu(acc);
    }
}
#endif

static uint64_t fnv(const unsigned char *p, uint64_t n, uint64_t h) {
    for (uint64_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: next_reference FD|PATH BASE TOK0 [TOK1 ...] > out.bin");
    char *end;
    long fdn = strtol(argv[1], &end, 10);
    if (*argv[1] && !*end && fdn >= 0) g_fd = (int)fdn;
    else if ((g_fd = open(argv[1], O_RDONLY)) < 0) die("open %s: %s", argv[1], strerror(errno));
    g_base = strtoull(argv[2], &end, 10);
    if (!*argv[2] || *end) die("bad BASE %s", argv[2]);
    int npos = argc - 3;
    if (npos > NX_MAXPOS || (NX_INDEXER_TOP_K > 0 && npos > NX_INDEXER_TOP_K)) die("too many tokens (max %d)", NX_MAXPOS);
    for (int i = 0; i < npos; i++) {
        long t = strtol(argv[3 + i], &end, 10);
        if (*end || t < 0) die("bad token %s", argv[3 + i]);
        toks[i] = (int)t;
    }
    const nx_tensor *temb = T("token_embd.weight"), *tout = T("output.weight");
    const int64_t NV = temb->ne[1];
    if (temb->ne[0] != E || tout->ne[0] != E || tout->ne[1] != NV) die("embedding/output dims");
    for (int i = 0; i < npos; i++) if (toks[i] >= NV) die("token %d >= vocab %lld", toks[i], (long long)NV);
    g_buf = malloc(CHUNK);
    int64_t maxrow = 0;
    for (int i = 0; i < NX_N_TENSOR; i++) {
        const nx_tensor *t = &NX_T[i];
        if (row_bytes(t) * (uint64_t)(t->ne[1] * t->ne[2]) != t->nbytes) die("%s: byte size mismatch", t->name);
        if (t->ne[0] > maxrow) maxrow = t->ne[0];
    }
    g_row = malloc((size_t)maxrow * 4);
    if (!g_buf || !g_row) die("oom");
    for (int s = 0; s < NX_N_SHARD; s++) {         /* bind image + BASE to the table */
        uint64_t h = 0xcbf29ce484222325ull, n = NX_SHARD_HDR_LEN[s], o = 0;
        while (o < n) {
            uint64_t c = n - o < CHUNK ? n - o : CHUNK;
            rd(g_buf, c, NX_SHARD_BASE[s] + o); h = fnv(g_buf, c, h); o += c;
        }
        if (h != NX_SHARD_HDR_FNV[s]) die("shard %d header mismatch at BASE+%llu", s + 1, (unsigned long long)NX_SHARD_BASE[s]);
    }
    for (int il = 0; il < NX_N_LAYER; il++) {
        if (NX_RECURRENT[il]) {
            gs[il] = calloc((size_t)NX_SSM_DT_RANK * NX_SSM_STATE * NX_SSM_STATE, 4);
            gconv[il] = calloc((size_t)(NX_SSM_CONV - 1) * CONV_CH, 4);
            if (!gs[il] || !gconv[il]) die("oom");
        } else {
            kc[il] = calloc((size_t)NX_MAXPOS * KVD, 4); vc[il] = calloc((size_t)NX_MAXPOS * KVD, 4);
            if (!kc[il] || !vc[il]) die("oom");
        }
    }
    ple_hist = calloc((size_t)NX_MAXPOS * HCD, 4);
    float *x = malloc(HCD * 4), *xm = malloc(E * 4), *y = malloc(E * 4), *lg = malloc((size_t)NV * 4);
    if (!ple_hist || !x || !xm || !y || !lg) die("oom");
    static int32_t ids[NX_N_LAYER][NX_N_EXPERT_USED];
    static float wts[NX_N_LAYER][NX_N_EXPERT_USED];
    float inj[NX_HC];
    for (int pos = 0; pos < npos; pos++) {
        row(temb, toks[pos], xm);
        for (int s = 0; s < NX_HC; s++) memcpy(x + s * E, xm, E * 4);
        for (int il = 0; il < NX_N_LAYER; il++) {
#if NX_PLE_LAYER >= 0
            if (il == NX_PLE_LAYER) ple(il, pos, x);
#endif
            hc_mix(x, "blk.%d.hc_attn", il, xm, inj);
            if (NX_RECURRENT[il]) attn_linear(il, xm, y); else attn_full(il, pos, xm, y);
            hc_add(x, y, inj);
            hc_mix(x, "blk.%d.hc_ffn", il, xm, inj);
            moe(il, xm, y, ids[il], wts[il]);
            hc_add(x, y, inj);
        }
        hc_mix(x, "output_hc", -1, xm, NULL);
        mv(tout, 0, xm, lg);
        uint32_t hd[6] = {(uint32_t)pos, (uint32_t)toks[pos], NX_N_LAYER, NX_N_EXPERT_USED, (uint32_t)NV, E};
#ifdef NX_HALF_KV
        fwrite("NXREFv1h", 1, 8, stdout);
#else
        fwrite("NXREFv1", 1, 8, stdout);
#endif
        fwrite(hd, 4, 6, stdout);
        for (int il = 0; il < NX_N_LAYER; il++) { fwrite(ids[il], 4, NX_N_EXPERT_USED, stdout); fwrite(wts[il], 4, NX_N_EXPERT_USED, stdout); }
        fwrite(xm, 4, E, stdout);
        fwrite(lg, 4, (size_t)NV, stdout);
        if (fflush(stdout)) die("write stdout: %s", strerror(errno));
        int top[5] = {-1, -1, -1, -1, -1};
        for (int k = 0; k < 5; k++)
            for (int64_t v = 0; v < NV; v++) {
                int dup = 0;
                for (int j = 0; j < k; j++) dup |= top[j] == v;
                if (!dup && (top[k] < 0 || lg[v] > lg[top[k]])) top[k] = (int)v;
            }
        fprintf(stderr, "pos %d tok %d kv=%s top5:", pos, toks[pos],
#ifdef NX_HALF_KV
                "fp16"
#else
                "fp32"
#endif
        );
        for (int k = 0; k < 5; k++) fprintf(stderr, " %d(%.4f)", top[k], lg[top[k]]);
        fprintf(stderr, "\n  L0 experts:");
        for (int j = 0; j < NX_N_EXPERT_USED; j++) fprintf(stderr, " %d", ids[0][j]);
        fprintf(stderr, "\n  L%d experts:", NX_N_LAYER - 1);
        for (int j = 0; j < NX_N_EXPERT_USED; j++) fprintf(stderr, " %d", ids[NX_N_LAYER - 1][j]);
        fputc('\n', stderr);
    }
    return 0;
}
