/* next_reference_unit.c -- decoder / fp16 unit checks for next_reference.c.
 * Built by tests/next_reference_test.py with -I<scratch> (table + oracle_ggml.c,
 * the dequantize_row_* functions extracted verbatim from upstream ggml-quants.c)
 * and -I<dir of ggml-common.h>.  Oracle fp16 conversion is the compiler's _Float16.
 *   - h2f: all 65536 halves bit-identical to _Float16 -> float
 *   - f2h: every 7th float32 bit pattern plus all round-to-even tie patterns
 *          bit-identical to (_Float16) float conversion
 *   - dequant Q8_0 Q5_1 Q4_K Q5_K IQ4_NL BF16: random blocks bit-identical to ggml
 */
#define main nx_reference_main
#include "next_reference.c"
#undef main
#undef E
#undef HCD
#undef KD
#undef VD
#undef CONV_CH
#undef QFULL
#undef KVD
#undef PLE_NH
#undef CHUNK
#include "oracle_ggml.c"

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int same(float a, float b) { return (isnan(a) && isnan(b)) || fbits(a) == fbits(b); }
static uint64_t xs = 0x9E3779B97F4A7C15ull;
static uint8_t rnd8(void) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return (uint8_t)(xs >> 29); }

static int check_f2h(uint32_t u) {
    float f; memcpy(&f, &u, 4);
    _Float16 o = (_Float16)f; uint16_t ob; memcpy(&ob, &o, 2);
    uint16_t mine = f2h(f);
    int on = (ob & 0x7c00) == 0x7c00 && (ob & 0x3ff), mn = (mine & 0x7c00) == 0x7c00 && (mine & 0x3ff);
    if (on && mn) return 0;
    if (ob != mine) { fprintf(stderr, "f2h(0x%08x) = 0x%04x, oracle 0x%04x\n", u, mine, ob); return 1; }
    return 0;
}

int main(void) {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        _Float16 o; uint16_t hb = (uint16_t)h; memcpy(&o, &hb, 2);
        if (!same(h2f(hb), (float)o)) { if (bad++ < 5) fprintf(stderr, "h2f(0x%04x)\n", h); }
    }
    printf("%s h2f exhaustive (65536)\n", bad ? "FAIL" : "PASS");
    int b2 = 0; uint64_t n = 0;
    for (uint64_t u = 0; u < (1ull << 32); u += 7, n++) b2 += check_f2h((uint32_t)u);
    for (uint32_t hi = 0; hi < (1u << 19); hi++)          /* exponent+mantissa-top x tie patterns */
        for (int s = 0; s < 2; s++) {
            uint32_t base = ((uint32_t)s << 31) | (hi << 12);
            const uint32_t lows[] = {0x000, 0x001, 0x7ff, 0x800, 0x801, 0xfff};
            for (int j = 0; j < 6; j++) { b2 += check_f2h(base | lows[j]); n++; }
        }
    printf("%s f2h vs (_Float16) on %llu float32 patterns\n", b2 ? "FAIL" : "PASS", (unsigned long long)n);
    bad += b2;
    struct { int t, be, bb; const char *nm; } ty[] = {
        {T_Q8_0, 32, 34, "Q8_0"}, {T_Q5_1, 32, 24, "Q5_1"}, {T_Q4_K, 256, 144, "Q4_K"},
        {T_Q5_K, 256, 176, "Q5_K"}, {T_IQ4_NL, 32, 18, "IQ4_NL"}, {T_BF16, 1, 2, "BF16"}};
    static unsigned char blk[8 * 176];
    static float a[8 * 256], o[8 * 256];
    for (unsigned k = 0; k < sizeof ty / sizeof ty[0]; k++) {
        int b3 = 0;
        for (int it = 0; it < 20000; it++) {
            int nb = 1 + it % 8, ne = nb * ty[k].be;
            for (int i = 0; i < nb * ty[k].bb; i++) blk[i] = rnd8();
            dequant(ty[k].t, blk, a, ne);
            switch (ty[k].t) {
            case T_Q8_0: dequantize_row_q8_0((const block_q8_0 *)blk, o, ne); break;
            case T_Q5_1: dequantize_row_q5_1((const block_q5_1 *)blk, o, ne); break;
            case T_Q4_K: dequantize_row_q4_K((const block_q4_K *)blk, o, ne); break;
            case T_Q5_K: dequantize_row_q5_K((const block_q5_K *)blk, o, ne); break;
            case T_IQ4_NL: dequantize_row_iq4_nl((const block_iq4_nl *)blk, o, ne); break;
            case T_BF16:
                for (int i = 0; i < ne; i++) { uint32_t u = (uint32_t)(blk[2 * i] | (blk[2 * i + 1] << 8)) << 16; memcpy(&o[i], &u, 4); }
                break;
            }
            for (int i = 0; i < ne; i++) if (!same(a[i], o[i])) { if (b3++ < 3) fprintf(stderr, "%s elem %d: %g vs %g\n", ty[k].nm, i, a[i], o[i]); }
        }
        printf("%s dequant %s vs ggml (20000 random rows)\n", b3 ? "FAIL" : "PASS", ty[k].nm);
        bad += b3;
    }
    printf("UNIT %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
