/* SPDX-License-Identifier: Apache-2.0 -- original Metalwork owner. */
#include <stddef.h>
#include <stdint.h>
#include "text_owner.h"
#include "numeric.h"
#include "dense_math.h"
#include "hybrid_math.h"
#include "gguf_math.h"
#include "text_math.h"
#include "bulk_memory.h"

#ifdef MW_FLASH_NEXT
enum { HIDDEN = 2560, STREAMS = 4, WIDTH = STREAMS * HIDDEN, RANK = 320, PLE_EOS = 248044 };
/* The QSA budget covers all complete four-token groups and includes the tail. */
_Static_assert(MW_CONTEXT_MAX <= 2048, "longer contexts require sparse attention selection");
static const uint16_t BN[] = {[0] = 1, [7] = 32, [8] = 32, [12] = 256, [13] = 256, [14] = 256};
static const uint16_t BB[] = {[0] = 4, [7] = 24, [8] = 34, [12] = 144, [13] = 176, [14] = 210};
#else
static const uint16_t BN[15] = {[0] = 1, [8] = 32, [12] = 256, [13] = 256, [14] = 256};
static const uint16_t BB[15] = {[0] = 4, [8] = 34, [12] = 144, [13] = 176, [14] = 210};
#endif
static uint64_t stride(const MwRole *r)
{
    return (uint64_t)r->columns / BN[r->type] * BB[r->type];
}
static void zero(void *p, uint64_t n)
{
    mw_bulk_zero(p, n);
}
static int linear_layer(const MwTextModel *m, uint32_t i)
{
    return (i + 1) % m->interval != 0;
}

#ifdef MW_TEXT_FREESTANDING /* reused C may emit these; build with -fno-tree-loop-distribute-patterns */
void *MW_ABI memset(void *d, int c, size_t n)
{
    mw_bulk_fill(d, (uint8_t)c, n);
    return d;
}
void *MW_ABI memcpy(void *d, const void *s, size_t n)
{
    mw_bulk_copy(d, s, n);
    return d;
}
#endif

/* ---------- pure operations: ONLY inside t->scope ---------- */
typedef struct { struct mw_gguf_matrix m; const float *x; float *out, *scratch; } MvArg;
typedef struct { float *out; const float *x, *w; uint32_t n; float eps; } RmsArg;
typedef struct { float *a; const float *b; uint32_t n; float gate; } VecArg;

static int MW_ABI op_matvec(void *p)
{
    MvArg *a = p;
    return mw_gguf_matvec(&a->m, a->x, a->out, a->scratch, 256);
}
static int MW_ABI op_rms(void *p)
{
    RmsArg *a = p;
#ifdef MW_FLASH_NEXT
    for (unsigned j = 0; j < WIDTH; j += a->n) {
        int rc = mw_rmsnorm(a->out + j, a->x + j, a->w + j, a->n, a->eps);
        if (rc)
            return rc;
    }
    return 0;
#else
    return mw_rmsnorm(a->out, a->x, a->w, a->n, a->eps);
#endif
}
static int MW_ABI op_silu(void *p)
{
    VecArg *v = p;
    return mw_silu_mul(v->a, v->b, v->n);
}
static int MW_ABI op_acc(void *p)
{
    VecArg *v = p;
    return mw_moe_accumulate(v->a, v->b, v->n, v->gate);
}
static int MW_ABI op_init(void *p) /* secondary check; adapter checked CPU first */
{
    MwText *t = p;
    if (!mw_numeric_supported())
        return MW_TEXT_ARITH;
    return mw_rope_init(t->freq, t->m->rot, t->m->theta);
}
static int MW_ABI op_rope(void *p)
{
    MwText *t = p;
    return mw_rope_cs(t->cos, t->sin, t->freq, t->m->rot / 2, t->pos);
}
static int MW_ABI op_embed(void *p)
{
    MwText *t = p;
    const MwRole *e = &t->m->embd;
    if (!e->type) {
        const float *f = (const float *)t->packed;
        for (uint32_t i = 0; i < e->columns; i++) {
            union { float f; uint32_t u; } v = {f[i]};
            if ((v.u & 0x7f800000u) == 0x7f800000u)
                return MW_TEXT_ARITH;
            t->x[i] = f[i];
        }
        return 0;
    }
    uint32_t bn = BN[e->type], bb = BB[e->type];
    for (uint32_t i = 0; i < e->columns / bn; i++) {
        int rc = mw_decode_block(e->type, t->packed + (uint64_t)i * bb, bb,
                                 t->x + (uint64_t)i * bn, bn);
        if (rc)
            return rc;
    }
    return 0;
}
static int MW_ABI op_residual(void *p)
{
    MwText *t = p;
#ifdef MW_FLASH_NEXT
    for (unsigned c = 0; c < STREAMS; c++) {
        int rc = mw_moe_accumulate(t->streams + c * HIDDEN, t->mo, HIDDEN, mw_hc_injection(t->inject[c]));
        if (rc)
            return rc;
    }
    return 0;
#else
    for (uint32_t i = 0; i < t->m->h; i++)
        t->r[i] = t->x[i];
    return mw_moe_accumulate(t->r, t->mo, t->m->h, 1.0f);
#endif
}
static int MW_ABI op_select(void *p)
{
    MwText *t = p;
    const MwTextModel *m = t->m;
    int rc = mw_moe_select(t->sc, t->pr, t->ids, t->gt, m->experts, m->used, m->expert_scale);
    for (uint32_t i = 0; i < m->h; i++)
        t->mix[i] = 0.0f;
    return rc;
}
static int MW_ABI op_finish(void *p)
{
    MwText *t = p;
#ifdef MW_FLASH_NEXT
    /* r remains zero. The FFN result is injected into each residual separately. */
    int rc = mw_moe_finish(t->r, t->mix, t->sv, t->mo, t->m->h, t->one[0]);
    return rc ? rc : op_residual(t);
#else
    return mw_moe_finish(t->r, t->mix, t->sv, t->x, t->m->h, t->one[0]);
#endif
}
/* Keep the released 3.5 loop separate so its tested firmware rebuilds exactly. */
#ifdef MW_FLASH_NEXT
static int conv_silu(MwText *t, float *x, float *state, uint32_t channels)
{
    for (uint32_t i = 0; i < channels; i++)
        for (uint32_t tap = 0; tap < 4; tap++)
            t->cw[tap * channels + i] = t->craw[i * 4 + tap];
    int rc = mw_conv4_step(x, state, t->cw, channels);
    return rc ? rc : mw_silu_mul(x, t->ones, channels);
}
#endif
static int MW_ABI op_linear(void *p)
{
    MwText *t = p;
    const MwTextModel *m = t->m;
    uint32_t C = (2 * m->hk + m->hv) * 128, kd = m->hk * 128, h;
    float *S = t->rec + (uint64_t)t->cur * m->hv * 16384;
    float *st = t->conv + (uint64_t)t->cur * 3 * C;
    int rc;
    if ((rc = mw_gdn_parameters(t->al, t->be, t->sa, t->sd, m->hv)))
        return rc;
#ifdef MW_FLASH_NEXT
    if ((rc = conv_silu(t, t->qkv, st, C)))
        return rc;
#else
    for (uint32_t i = 0; i < C; i++) {
        for (uint32_t tap = 0; tap < 4; tap++)
            t->cw[(uint64_t)tap * C + i] = t->craw[(uint64_t)i * 4 + tap];
    }
    if ((rc = mw_conv4_step(t->qkv, st, t->cw, C)))
        return rc;
    if ((rc = mw_silu_mul(t->qkv, t->ones, C))) /* SiLU AFTER raw conv */
        return rc;
#endif
    if ((rc = mw_gdn_normalize(t->qkv, m->hk, m->eps)))
        return rc;
    for (h = 0; h < m->hv; h++) {
        uint32_t j = h % m->hk; /* GGUF tiled value-head order */
        rc = mw_deltanet_head(S + (uint64_t)h * 16384, t->qkv + j * 128,
                              t->qkv + kd + j * 128, t->qkv + 2 * kd + h * 128,
                              t->y + h * 128, t->dsc, t->al[h], t->be[h]);
        if (rc)
            return rc;
    }
    for (h = 0; h < m->hv; h++) {
        if ((rc = mw_rmsnorm(t->y + h * 128, t->y + h * 128, t->sn, 128, m->eps)))
            return rc;
    }
#ifdef MW_FLASH_NEXT
    return mw_sigmoid_mul(t->y, t->z, m->hv * 128);
#else
    return mw_silu_mul(t->z, t->y, m->hv * 128);
#endif
}
static int MW_ABI op_full(void *p)
{
    MwText *t = p;
    const MwTextModel *m = t->m;
    uint32_t D = m->dim, h, j;
    uint64_t plane = (uint64_t)m->nkv * t->context * D;
    uint16_t *K = t->kv + (uint64_t)t->cur * 2 * plane, *V = K + plane;
    int rc;
    for (h = 0; h < m->nq; h++) {
        for (j = 0; j < D; j++) {
            t->q[h * D + j] = t->qg[2 * h * D + j];
            t->g[h * D + j] = t->qg[(2 * h + 1) * D + j];
        }
    }
    for (h = 0; h < m->nq; h++) {
        if ((rc = mw_rmsnorm(t->q + h * D, t->q + h * D, t->qn, D, m->eps)))
            return rc;
        if ((rc = mw_rope_apply(t->q + h * D, t->cos, t->sin, 1, m->rot)))
            return rc;
    }
    for (h = 0; h < m->nkv; h++) {
        uint64_t at = ((uint64_t)h * t->context + t->pos) * D;
        if ((rc = mw_rmsnorm(t->k + h * D, t->k + h * D, t->kn, D, m->eps)))
            return rc;
        if ((rc = mw_rope_apply(t->k + h * D, t->cos, t->sin, 1, m->rot)))
            return rc;
        if ((rc = mw_cache_half(t->k + h * D, K + at, D)))
            return rc;
        if ((rc = mw_cache_half(t->v + h * D, V + at, D)))
            return rc;
    }
    MwAttention a = {m->nq, m->nkv, D, t->pos + 1, t->context, t->q, K, V,
                     t->ao, t->as, t->context + D, m->attn_scale};
    if ((rc = mw_gqa_attention(&a)))
        return rc;
    return mw_sigmoid_mul(t->ao, t->g, (uint64_t)m->nq * D);
}

/* ---------- ordering: reads outside, arithmetic inside the scope ---------- */
static int get(MwText *t, uint64_t off, void *dst, uint64_t n)
{
    return t->read(t->read_ctx, off, dst, n) ? MW_TEXT_READ : 0;
}
static int vec(MwText *t, const MwRole *r, float *dst)
{
    return get(t, r->offset, dst, r->bytes);
}
/* Every nonzero pure status after entry is ARITH; only scope failure stays SCOPE. */
static int run(MwText *t, MwPure fn, void *arg)
{
    int rc = t->scope(t->scope_ctx, fn, arg);
    if (!rc)
        return 0;
    return rc == MW_TEXT_SCOPE ? MW_TEXT_SCOPE : MW_TEXT_ARITH;
}
static int project(MwText *t, const MwRole *r, uint32_t e, const float *x, float *out)
{
    uint64_t s = stride(r), tile = t->packed_bytes / s;
    uint64_t base = r->offset + (uint64_t)e * r->bytes;
    for (uint32_t row = 0; row < r->rows;) {
        uint32_t n = r->rows - row;
        if (n > tile)
            n = (uint32_t)tile;
        int rc;
        MvArg a = {{r->type, r->columns, n, n * s, t->packed}, x, out + row, t->mvs};
        int direct = t->borrow && t->rows && r->type && n >= 256;
        if (direct) {
            a.m.data = t->borrow(t->read_ctx, base + row * s, n * s);
            if (!a.m.data)
                return MW_TEXT_READ;
        } else
        if ((rc = get(t, base + row * s, t->packed, n * s)))
            return rc;
        if (t->rows && r->type && n >= 256) {
            rc = t->rows(t->rows_ctx, &a.m, x, out + row, t->mvs);
            if (rc)
                return rc == MW_TEXT_SCOPE ? MW_TEXT_SCOPE : MW_TEXT_ARITH;
        } else
        if ((rc = run(t, op_matvec, &a)))
            return rc;
        row += n;
    }
    return 0;
}
static int linear(MwText *t, const MwLayerRoles *L)
{
    int rc;
    if ((rc = project(t, &L->qkv, 0, t->nx, t->qkv)) ||
        (rc = project(t, &L->gate, 0, t->nx, t->z)) ||
        (rc = project(t, &L->alpha, 0, t->nx, t->al)) ||
        (rc = project(t, &L->beta, 0, t->nx, t->be)) ||
        (rc = vec(t, &L->ssm_a, t->sa)) || (rc = vec(t, &L->ssm_dt, t->sd)) ||
        (rc = vec(t, &L->ssm_norm, t->sn)) || (rc = vec(t, &L->conv, t->craw)) ||
        (rc = run(t, op_linear, t)))
        return rc;
#ifdef MW_FLASH_NEXT
    return project(t, &L->ssm_out, 0, t->y, t->mo);
#else
    return project(t, &L->ssm_out, 0, t->z, t->mo);
#endif
}
static int full(MwText *t, const MwLayerRoles *L)
{
    int rc;
    if ((rc = project(t, &L->q, 0, t->nx, t->qg)) ||
        (rc = project(t, &L->k, 0, t->nx, t->k)) ||
        (rc = project(t, &L->v, 0, t->nx, t->v)) ||
        (rc = vec(t, &L->q_norm, t->qn)) || (rc = vec(t, &L->k_norm, t->kn)) ||
        (rc = run(t, op_full, t)))
        return rc;
    return project(t, &L->o, 0, t->ao, t->mo);
}
static int expert(MwText *t, const MwRole *g, const MwRole *u, const MwRole *d,
                  uint32_t e, uint32_t n, float *out)
{
    VecArg s = {t->eg, t->eu, n, 0};
    int rc;
    /* Only one-tile resident gate/up pairs with eight whole SIMD ranges.
     * Admission/read failures are terminal, never a second attempt. */
    if (t->group && t->rows && t->borrow && g->type && u->type && n >= 256 && !(n % 64) &&
        g->rows == n && u->rows == n && g->bytes <= t->packed_bytes && u->bytes <= t->packed_bytes) {
        struct mw_gguf_matrix gate = {g->type, g->columns, n, g->bytes, NULL};
        struct mw_gguf_matrix up = {u->type, u->columns, n, u->bytes, NULL};
        gate.data = t->borrow(t->read_ctx, g->offset + e * g->bytes, g->bytes);
        if (!gate.data)
            return MW_TEXT_READ;
        up.data = t->borrow(t->read_ctx, u->offset + e * u->bytes, u->bytes);
        if (!up.data)
            return MW_TEXT_READ;
        rc = t->group(t->rows_ctx, &gate, &up, t->nx, t->eg, t->eu, t->mvs);
        if (rc)
            return rc == MW_TEXT_SCOPE ? MW_TEXT_SCOPE : MW_TEXT_ARITH;
        t->groups++;
        return project(t, d, e, t->eg, out);
    }
    if ((rc = project(t, g, e, t->nx, t->eg)) || (rc = project(t, u, e, t->nx, t->eu)) ||
        (rc = run(t, op_silu, &s)))
        return rc;
    return project(t, d, e, t->eg, out);
}
#ifdef MW_FLASH_NEXT
/* GGUF stores folded gammas. Each stream has its own RMS denominator. */
static int group_norm(MwText *t, const MwRole *w, const float *x, float *out)
{
    RmsArg a = {out, x, t->w, HIDDEN, t->m->eps};
    int rc = vec(t, w, t->w);
    return rc ? rc : run(t, op_rms, &a);
}
static int MW_ABI op_low(void *p)
{
    MwText *t = p;
    for (unsigned i = 0; i < RANK; i++)
        t->low[i] *= 0.25f;
    return mw_silu_mul(t->low, t->ones, RANK);
}
static int MW_ABI op_mix(void *p)
{
    MwText *t = p;
    int rc = mw_sigmoid_mul(t->normed, t->weights, WIDTH);
    if (rc)
        return rc;
    for (unsigned i = 0; i < HIDDEN; i++) {
        float *v = t->normed + i;
        t->nx[i] = (v[0] + v[HIDDEN] + v[2*HIDDEN] + v[3*HIDDEN]) * 0.25f;
    }
    return 0;
}
static int mixer(MwText *t, const MwMixer *a)
{
    int rc;
    if ((rc = group_norm(t, &a->norm, t->streams, t->normed)) ||
        (rc = project(t, &a->down, 0, t->normed, t->low)) ||
        (rc = run(t, op_low, t)) ||
        (rc = project(t, &a->up, 0, t->low, t->weights)) ||
        (a->inject.bytes && (rc = project(t, &a->inject, 0, t->normed, t->inject))))
        return rc;
    return run(t, op_mix, t);
}
static int MW_ABI op_ple_decode(void *p)
{
    MwText *t = p;
    for (unsigned i = 0; i < 16; i++)
        if (mw_ple_decode(t->packed + 90*i, t->x + 160*i))
            return MW_TEXT_ARITH;
    return 0;
}
static int MW_ABI op_ple_gate(void *p)
{
    MwText *t = p;
    for (unsigned j = 0; j < WIDTH; j += HIDDEN) {
        float s = mw_dot_avx2(t->weights + j, t->normed + j, HIDDEN);
        float g = mw_ple_gate(s * 0.01976423537605237f); /* 1/sqrt(2560) */
        for (unsigned i = 0; i < HIDDEN; i++)
            t->weights[j+i] = t->mo[i] * g;
    }
    return 0;
}
static int MW_ABI op_ple_conv(void *p)
{
    MwText *t = p;
    /* Dilation three: each phase keeps its last three normalized values. */
    float *state = t->ple_state + (t->pos % 3) * 3 * WIDTH;
    int rc = conv_silu(t, t->normed, state, WIDTH);
    if (rc)
        return rc;
    for (unsigned i = 0; i < WIDTH; i++)
        t->weights[i] += t->normed[i];
    return mw_moe_accumulate(t->streams, t->weights, WIDTH, 1.0f);
}
static int ple(MwText *t, uint32_t token)
{
    const MwTextModel *m = t->m;
    uint32_t last = t->pos ? t->history[0] : PLE_EOS;
    uint32_t older = t->pos >= 2 && last != PLE_EOS ? t->history[1] : PLE_EOS;
    uint64_t hash = token * m->multiplier[0] ^ last * m->multiplier[1];
    int rc;
    for (unsigned i = 0; i < 16; i++) {
        if (i == 8)
            hash ^= older * m->multiplier[2];
        uint64_t row = m->offset[i] + hash % m->modulus[i];
        if ((rc = get(t, m->ple_embd.offset + row * 90, t->packed + i * 90, 90)))
            return rc;
    }
    t->history[0] = token;
    t->history[1] = last;
    if ((rc = run(t, op_ple_decode, t)) ||
        (rc = project(t, &m->ple_key, 0, t->x, t->weights)) ||
        (rc = project(t, &m->ple_value, 0, t->x, t->mo)) ||
        (rc = group_norm(t, &m->ple_key_norm, t->weights, t->weights)) ||
        (rc = group_norm(t, &m->ple_query_norm, t->streams, t->normed)) ||
        (rc = run(t, op_ple_gate, t)) ||
        (rc = group_norm(t, &m->ple_conv_norm, t->weights, t->normed)) ||
        (rc = vec(t, &m->ple_conv, t->craw)))
        return rc;
    return run(t, op_ple_conv, t);
}
#endif
static int ffn(MwText *t, const MwLayerRoles *L, uint32_t layer)
{
    const MwTextModel *m = t->m;
    int rc;
#ifdef MW_FLASH_NEXT
    if ((rc = mixer(t, &L->ffn)))
        return rc;
#else
    RmsArg n = {t->nx, t->r, t->w, m->h, m->eps};
    if ((rc = vec(t, &L->post_norm, t->w)) || (rc = run(t, op_rms, &n)))
        return rc;
#endif
    if ((rc = project(t, &L->gate_inp, 0, t->nx, t->sc)) || (rc = run(t, op_select, t)))
        return rc;
    for (uint32_t j = 0; j < m->used; j++) {
        uint32_t e = t->ids[j];
        VecArg a = {t->mix, t->ev, m->h, t->gt[j]};
        if (e >= m->experts)
            return MW_TEXT_ARITH;
        t->route[(uint64_t)layer * m->used + j] = e;
        if ((rc = expert(t, &L->gate_exps, &L->up_exps, &L->down_exps, e, m->inter, t->ev)))
            return rc;
        if ((rc = run(t, op_acc, &a)))
            return rc;
    }
    if ((rc = expert(t, &L->gate_shexp, &L->up_shexp, &L->down_shexp, 0, m->shared, t->sv)))
        return rc;
    if ((rc = project(t, &L->gate_inp_shexp, 0, t->nx, t->one)))
        return rc;
    return run(t, op_finish, t);
}
static int step(MwText *t, uint32_t token, int scores)
{
    const MwTextModel *m = t->m;
    uint64_t s = stride(&m->embd);
    int rc;
    if ((rc = get(t, m->embd.offset + (uint64_t)token * s, t->packed, s)) ||
        (rc = run(t, op_embed, t)) || (rc = run(t, op_rope, t)))
        return rc;
#ifdef MW_FLASH_NEXT
    for (unsigned j = 0; j < WIDTH; j += HIDDEN)
        mw_bulk_copy(t->streams + j, t->x, HIDDEN * sizeof(float));
#endif
    for (uint32_t i = 0; i < m->layers; i++) {
        const MwLayerRoles *L = m->layer + i;
#ifdef MW_FLASH_NEXT
        t->cur = t->slot[i];
        if ((i == 1 && (rc = ple(t, token))) || (rc = mixer(t, &L->attn)))
            return rc;
#else
        RmsArg n = {t->nx, t->x, t->w, m->h, m->eps};
        t->cur = t->slot[i];
        if ((rc = vec(t, &L->attn_norm, t->w)) || (rc = run(t, op_rms, &n)))
            return rc;
#endif
        rc = linear_layer(m, i) ? linear(t, L) : full(t, L);
        if (rc)
            return rc;
        if ((rc = run(t, op_residual, t)) || (rc = ffn(t, L, i)))
            return rc;
    }
    if (!scores)
        return 0; /* The complete trunk/state/routes were consumed above. */
#ifdef MW_FLASH_NEXT
    if ((rc = mixer(t, &m->output)))
        return rc;
#else
    RmsArg f = {t->nx, t->x, t->w, m->h, m->eps};
    if ((rc = vec(t, &m->out_norm, t->w)) || (rc = run(t, op_rms, &f)))
        return rc;
#endif
    return project(t, &m->head, 0, t->nx, t->logits); /* untied head: row tiles */
}

/* ---------- admission and workspace ---------- */
static int role_ok(const MwTextModel *m, uint64_t P, const MwRole *r, int f32,
                   uint32_t c, uint32_t n, uint32_t e)
{
    if (r->type > 14 || !BN[r->type] || (f32 && r->type))
        return 0;
#ifdef MW_FLASH_NEXT
    if (r->type == 7 && !e)
        return 0;
#endif
    if (r->columns != c || r->rows != n || r->experts != e || c % BN[r->type])
        return 0;
    uint64_t s = stride(r), k = e ? e : 1;
    if (r->bytes != s * n || (!f32 && s > P))
        return 0;
    return r->offset <= m->file_bytes && r->bytes * k <= m->file_bytes - r->offset;
}
#define R(r, f, c, n, e) role_ok(m, P, r, f, c, n, e)
#ifdef MW_FLASH_NEXT
static int mixer_ok(const MwTextModel *m, uint64_t P, const MwMixer *a, int output)
{
    return R(&a->norm, 1, WIDTH, 1, 0) && R(&a->down, 0, WIDTH, RANK, 0) &&
           R(&a->up, 0, RANK, WIDTH, 0) &&
           (output ? !a->inject.bytes : R(&a->inject, 0, WIDTH, STREAMS, 0));
}
static int next_ok(const MwTextModel *m, uint64_t P)
{
    const MwRole *e = &m->ple_embd;
    if (m->h != HIDDEN || m->layers != 48 || m->vocab != 248320 || m->hk != 16 || m->hv != 48 ||
        m->interval != 4 || m->dim != 256 || m->nq != 24 || m->nkv != 2 || m->rot != 64 ||
        m->experts != 512 || m->used != 10 || m->inter != 640 || m->shared != 640 ||
        P < 16*90 || e->type != 20 || e->columns != 160 || e->rows != 320001536 ||
        e->experts || e->bytes != 90ull * e->rows || e->offset > m->file_bytes ||
        e->bytes > m->file_bytes - e->offset)
        return 0;
    for (unsigned i = 0; i < 16; i++)
        if (!m->modulus[i] || m->offset[i] >= e->rows || m->modulus[i] > e->rows - m->offset[i] ||
            (i && m->offset[i] < m->offset[i-1] + m->modulus[i-1]))
            return 0;
    return mixer_ok(m, P, &m->output, 1) && R(&m->ple_key, 0, HIDDEN, WIDTH, 0) &&
           R(&m->ple_value, 0, HIDDEN, HIDDEN, 0) && R(&m->ple_conv, 1, 4, WIDTH, 0) &&
           R(&m->ple_key_norm, 1, WIDTH, 1, 0) && R(&m->ple_query_norm, 1, WIDTH, 1, 0) &&
           R(&m->ple_conv_norm, 1, WIDTH, 1, 0);
}
#endif
static int model_ok(const MwTextModel *m, uint32_t ctx, uint64_t P)
{
    if (!m || !m->layer || !ctx || ctx > MW_CONTEXT_MAX || !P || P > MW_TEXT_PACKED_MAX)
        return 0;
    if (m->h < 32 || m->h > 16384 || m->h % 32 || !m->layers || m->layers > MW_TEXT_MAX_LAYERS ||
        !m->vocab || m->vocab > 248320 || !m->nq || m->nq > 32 || !m->nkv ||
        m->nq % m->nkv || !m->dim || m->dim > 256 || m->dim % 32 || !m->rot ||
        m->rot > m->dim || m->rot % 16 || !m->interval || !m->hk || m->hk > m->hv ||
        m->hv > 64 || m->hv % m->hk || !m->experts || m->experts > MW_MOE_MAX || !m->used ||
        m->used > m->experts || m->used > 64 || !m->inter || m->inter % 8 ||
        m->inter > 16384 || !m->shared || m->shared % 8 || m->shared > 16384)
        return 0;
    if (!(m->eps > 0.0f && m->eps <= 3.4e38f) || !(m->theta >= 1.0f && m->theta <= 3.4e38f) ||
        !(m->expert_scale > 0.0f && m->expert_scale <= 3.4e38f) ||
        !(m->attn_scale > 0.0f && m->attn_scale <= 3.4e38f))
        return 0;
    uint32_t H = m->h, C = (2 * m->hk + m->hv) * 128, I = 128 * m->hv, E = m->experts;
    uint32_t QD = m->nq * m->dim, KD = m->nkv * m->dim;
    if (!R(&m->embd, 0, H, m->vocab, 0) || !R(&m->head, 0, H, m->vocab, 0))
        return 0;
#ifdef MW_FLASH_NEXT
    if (!next_ok(m, P))
#else
    if (!R(&m->out_norm, 1, H, 1, 0))
#endif
        return 0;
    for (uint32_t i = 0; i < m->layers; i++) {
        const MwLayerRoles *L = m->layer + i;
#ifdef MW_FLASH_NEXT
        if (!mixer_ok(m, P, &L->attn, 0) || !mixer_ok(m, P, &L->ffn, 0))
#else
        if (!R(&L->attn_norm, 1, H, 1, 0) || !R(&L->post_norm, 1, H, 1, 0))
#endif
            return 0;
        if (!R(&L->gate_inp, 0, H, E, 0) || !R(&L->gate_exps, 0, H, m->inter, E) ||
            !R(&L->up_exps, 0, H, m->inter, E) || !R(&L->down_exps, 0, m->inter, H, E) ||
            !R(&L->gate_shexp, 0, H, m->shared, 0) || !R(&L->up_shexp, 0, H, m->shared, 0) ||
            !R(&L->down_shexp, 0, m->shared, H, 0) || !R(&L->gate_inp_shexp, 0, H, 1, 0))
            return 0;
        if (linear_layer(m, i)) {
            if (!R(&L->qkv, 0, H, C, 0) || !R(&L->gate, 0, H, I, 0) ||
                !R(&L->alpha, 0, H, m->hv, 0) || !R(&L->beta, 0, H, m->hv, 0) ||
                !R(&L->ssm_out, 0, I, H, 0) || !R(&L->ssm_a, 1, m->hv, 1, 0) ||
                !R(&L->ssm_dt, 1, m->hv, 1, 0) || !R(&L->ssm_norm, 1, 128, 1, 0) ||
                !R(&L->conv, 1, 4, C, 0))
                return 0;
        } else {
            if (!R(&L->q, 0, H, 2 * QD, 0) || !R(&L->k, 0, H, KD, 0) ||
                !R(&L->v, 0, H, KD, 0) || !R(&L->o, 0, QD, H, 0) ||
                !R(&L->q_norm, 1, m->dim, 1, 0) || !R(&L->k_norm, 1, m->dim, 1, 0))
                return 0;
        }
    }
    return 1;
}
#undef R
/* Called only after model_ok: P<=4MiB and bounded geometry keep at < 2^40. */
static uint64_t carve(MwText *t, const MwTextModel *m, uint32_t ctx, uint64_t P, uint8_t *b)
{
    uint64_t at = 0, H = m->h, C = (2ull * m->hk + m->hv) * 128, I = 128ull * m->hv;
    uint64_t QD = (uint64_t)m->nq * m->dim, KD = (uint64_t)m->nkv * m->dim;
    uint64_t F = m->inter > m->shared ? m->inter : m->shared, lin = 0, fl = 0;
    for (uint32_t i = 0; i < m->layers; i++) {
        if (linear_layer(m, i))
            lin++;
        else
            fl++;
    }
#define TAKE(f, T, n)                       \
    do {                                    \
        at = (at + 63) & ~63ull;            \
        if (b)                              \
            t->f = (T *)(b + at);           \
        at += (uint64_t)(n) * sizeof(T);    \
    } while (0)
    TAKE(rec, float, lin * m->hv * 16384);
    TAKE(conv, float, lin * 3 * C);
#ifdef MW_FLASH_NEXT
    TAKE(ple_state, float, 9 * WIDTH);
    TAKE(history, uint32_t, 2);
#endif
    TAKE(kv, uint16_t, fl * 2 * KD * ctx);
    if (b)
        t->state_bytes = at; /* state is the prefix [0,at) */
    TAKE(packed, uint8_t, P);
    TAKE(x, float, H); TAKE(nx, float, H); TAKE(mo, float, H); TAKE(r, float, H);
    TAKE(mix, float, H); TAKE(ev, float, H); TAKE(sv, float, H);
#ifdef MW_FLASH_NEXT
    TAKE(w, float, WIDTH); TAKE(streams, float, WIDTH); TAKE(normed, float, WIDTH);
    TAKE(weights, float, WIDTH); TAKE(low, float, RANK); TAKE(inject, float, STREAMS);
#else
    TAKE(w, float, H);
#endif
    TAKE(qkv, float, C); TAKE(ones, float, C); TAKE(cw, float, 4 * C); TAKE(craw, float, 4 * C);
    TAKE(z, float, I); TAKE(y, float, I);
    TAKE(al, float, m->hv); TAKE(be, float, m->hv); TAKE(sa, float, m->hv); TAKE(sd, float, m->hv);
    TAKE(sn, float, 128); TAKE(dsc, float, 128);
    TAKE(qg, float, 2 * QD); TAKE(q, float, QD); TAKE(g, float, QD); TAKE(ao, float, QD);
    TAKE(k, float, KD); TAKE(v, float, KD); TAKE(qn, float, m->dim); TAKE(kn, float, m->dim);
    TAKE(as, float, ctx + m->dim);
    TAKE(sc, float, m->experts); TAKE(pr, float, m->experts);
    TAKE(gt, float, m->used); TAKE(ids, uint32_t, m->used);
    TAKE(route, uint32_t, (uint64_t)m->layers * m->used);
    TAKE(eg, float, F); TAKE(eu, float, F); TAKE(one, float, 8); TAKE(mvs, float, 256);
    TAKE(freq, double, m->rot / 2); TAKE(cos, float, m->rot / 2); TAKE(sin, float, m->rot / 2);
    TAKE(logits, float, m->vocab);
#undef TAKE
    return at;
}

/* ---------- public seam ---------- */
uint64_t MW_ABI mw_text_bytes(const MwTextModel *m, uint32_t ctx, uint64_t P)
{
    MwText t;
    if (!model_ok(m, ctx, P))
        return 0;
    return carve(&t, m, ctx, P, 0);
}
int MW_ABI mw_text_init(MwText *t, const MwTextModel *m, uint32_t ctx, void *mem,
                        uint64_t mem_bytes, uint64_t P, MwRead rd, void *rctx,
                        MwScope sc, void *sctx)
{
    if (!t || !mem || ((uintptr_t)mem & 63) || !rd || !sc || !model_ok(m, ctx, P))
        return MW_TEXT_REFUSED;
    uint64_t need = carve(t, m, ctx, P, 0);
    if (mem_bytes < need)
        return MW_TEXT_REFUSED;
    zero(t, sizeof *t);
    t->m = m;
    t->context = ctx;
    t->packed_bytes = P;
    t->read = rd;
    t->read_ctx = rctx;
    t->scope = sc;
    t->scope_ctx = sctx;
    carve(t, m, ctx, P, mem);
    zero(mem, need);
    uint32_t lin = 0, fl = 0, C = (2 * m->hk + m->hv) * 128;
    for (uint32_t i = 0; i < m->layers; i++)
        t->slot[i] = (uint8_t)(linear_layer(m, i) ? lin++ : fl++);
    for (uint32_t i = 0; i < C; i++)
        t->ones[i] = 1.0f;
    t->failed = 1;
    int rc = run(t, op_init, t);
    if (rc)
        return rc; /* -2/-4; stays failed and not ready */
    t->failed = 0;
    t->ready = 1;
    return 0;
}
static int consume(MwText *t, uint32_t token, int scores)
{
    if (!t || !t->ready || t->failed || token >= t->m->vocab || t->pos >= t->context)
        return MW_TEXT_REFUSED;
    int rc = step(t, token, scores);
    if (rc) {
        t->failed = 1;
        return rc;
    }
    t->pos++;
    return 0;
}
int MW_ABI mw_text_step(MwText *t, uint32_t token, const float **logits, const uint32_t **route)
{
    if (!logits)
        return MW_TEXT_REFUSED;
    int rc = consume(t, token, 1);
    if (rc)
        return rc;
    *logits = t->logits;
    if (route)
        *route = t->route;
    return 0;
}
int MW_ABI mw_text_advance(MwText *t, uint32_t token, const uint32_t **route)
{
    int rc = consume(t, token, 0);
    if (!rc && route)
        *route = t->route;
    return rc;
}
int MW_ABI mw_text_clear(MwText *t)
{
    if (!t || !t->ready)
        return MW_TEXT_REFUSED;
    zero(t->rec, t->state_bytes);
    t->pos = 0;
    t->failed = 0;
    return 0;
}
