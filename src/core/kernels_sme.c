/* SME2 int8 kernels for Apple M4 and later. Each 32x32 output block uses the four 16x16 int32 ZA tiles: every
 * k-step of 4 issues four SMOPA outer products. Results leave ZA as raw int32, because vector arithmetic in
 * streaming mode is slow on M4; NEON applies the scales afterwards. */
#pragma clang fp contract(off)
#include "kernels.h"

#ifdef FSTT_NO_SME
#include <stdlib.h>
void gemm_q8_sme(const mat *W, const int8_t *ap, int M, int u0, int u1, int32_t *acc, int ldo) { abort(); }
void gemv_q8_sme(const mat *W, const int8_t *x, int32_t *acc) { abort(); }
#else
#include "sme_intrin.h"

/* SME2 is enabled per function so the rest of the library runs on any Apple Silicon chip. */
#define SME2_FN __attribute__((target("sme2"))) __arm_locally_streaming __arm_new("za")

SME2_FN void gemm_q8_sme(const mat *W, const int8_t *ap, int M, int u0, int u1, int32_t *acc, int ldo) {
    const int K = W->K, K4 = K / 4, MB = (M + 31) / 32;
    const svbool_t pb = svptrue_b8(), pw = svptrue_b32();
    for (int u = u0; u < u1; u++) {
        const int p = u / MB, mb = u % MB;
        const int8_t *bp = W->q + (long)p * K * 32, *a = ap + (long)mb * K * 32;
        svzero_za();
        for (int k = 0; k < K4; k++) {
            const svint8_t a0 = svld1_s8(pb, a + (long)k * 128), a1 = svld1_s8(pb, a + (long)k * 128 + 64);
            const svint8_t b0 = svld1_s8(pb, bp + (long)k * 128), b1 = svld1_s8(pb, bp + (long)k * 128 + 64);
            svmopa_za32_s8_m(0, pb, pb, a0, b0);
            svmopa_za32_s8_m(1, pb, pb, a0, b1);
            svmopa_za32_s8_m(2, pb, pb, a1, b0);
            svmopa_za32_s8_m(3, pb, pb, a1, b1);
        }
        const int m0 = mb * 32, rows = M - m0 < 32 ? M - m0 : 32;
        int32_t *o = acc + (long)m0 * ldo + p * 32;
        for (int i = 0; i < 16 && i < rows; i++) {
            svst1_hor_za32(0, i, pw, o + (long)i * ldo);
            svst1_hor_za32(1, i, pw, o + (long)i * ldo + 16);
        }
        for (int i = 0; i < 16 && i + 16 < rows; i++) {
            svst1_hor_za32(2, i, pw, o + (long)(i + 16) * ldo);
            svst1_hor_za32(3, i, pw, o + (long)(i + 16) * ldo + 16);
        }
    }
}

/* Each four input bytes multiply one 128-byte weight line (32 output rows).
 * Replicate 16 input bytes across streaming lanes to select one group per dot. */
SME2_FN void gemv_q8_sme(const mat *W, const int8_t *x, int32_t *acc) {
    const svcount_t pn = svptrue_c8();
    for (int p = 0; p < W->N / 32; p++) {
        const int8_t *bp = W->q + (long)p * W->K * 32;
        svzero_za();
        for (int k = 0; k < W->K; k += 16) {
            svint8_t a = svld1rq_s8(svptrue_b8(), x + k);
            const int8_t *b = bp + (long)k * 32;
            svdot_lane_za32_s8_vg1x2(0, svld1_s8_x2(pn, b), a, 0);
            svdot_lane_za32_s8_vg1x2(0, svld1_s8_x2(pn, b + 128), a, 1);
            svdot_lane_za32_s8_vg1x2(0, svld1_s8_x2(pn, b + 256), a, 2);
            svdot_lane_za32_s8_vg1x2(0, svld1_s8_x2(pn, b + 384), a, 3);
        }
        svst1_s32_x2(svptrue_c32(), acc + p * 32, svread_za32_s32_vg1x2(0));
    }
}
#endif
