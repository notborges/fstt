/* NEON int8 GEMM kernels over 32-row weight panels. Products accumulate exactly in int32. */
#pragma clang fp contract(off)
#include "kernels.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>
#include <sys/sysctl.h>

void mat_row(const mat *W, int n, float *out) {
    if (W->f) {
        memcpy(out, W->f + (long)n * W->K, sizeof(float) * W->K);
        return;
    }
    const int K = W->K, r = n & 31;
    const int8_t *p = W->q + (long)(n >> 5) * K * 32 + r * 4;
    const float s = W->s[n];
    for (int k4 = 0; k4 < K / 4; k4++)
        for (int i = 0; i < 4; i++) out[k4 * 4 + i] = p[(long)k4 * 128 + i] * s;
}

void quant_rows(const float *x, int M, int K, int8_t *xq, float *xs) {
    for (int m = 0; m < M; m++) {
        const float *r = x + (long)m * K;
        int8_t *q = xq + (long)m * K;
        float32x4_t mx = vdupq_n_f32(0.f);
        float32x4_t m1 = mx, m2 = mx, m3 = mx;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(r + k)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(r + k + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(r + k + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(r + k + 12)));
        }
        mx = vmaxq_f32(vmaxq_f32(mx, m1), vmaxq_f32(m2, m3));
        for (; k + 4 <= K; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(r + k)));
        float amax = vmaxvq_f32(mx);
        for (; k < K; k++) amax = fmaxf(amax, fabsf(r[k]));
        const float s = amax > 0.f ? amax / 127.f : 1.f;
        xs[m] = s;
        const float32x4_t inv = vdupq_n_f32(1.f / s);
        k = 0;
        for (; k + 16 <= K; k += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k), inv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k + 4), inv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k + 8), inv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(r + k + 12), inv));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(q + k, vmaxq_s8(vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)), vdupq_n_s8(-127)));
        }
        for (; k < K; k++) {
            float v = rintf(r[k] / s);
            q[k] = (int8_t)(v > 127.f ? 127 : v < -127.f ? -127 : v);
        }
    }
}

int sme2_available(void) {
#ifdef FSTT_NO_SME
    return 0;
#endif
    int v = 0;
    size_t n = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &n, NULL, 0)) return 0;
    return v;
}

static inline void emit4(float *y, int acc, int32x4_t v, float32x4_t ws, float sx, const float *bias) {
    float32x4_t f = vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(v), sx), ws);
    if (bias) f = vaddq_f32(f, vld1q_f32(bias));
    if (acc) f = vaddq_f32(f, vld1q_f32(y));
    vst1q_f32(y, f);
}

#define DOT4(g)                                                        \
    do {                                                               \
        const int8_t *bk = bp + ((long)(k >> 2) + (g)) * 128 + half * 64; \
        const int8x16_t b0 = vld1q_s8(bk), b1 = vld1q_s8(bk + 16);       \
        const int8x16_t b2 = vld1q_s8(bk + 32), b3 = vld1q_s8(bk + 48);  \
        ROWS(g)                                                        \
    } while (0)

/* 4 rows x 16 columns (half a panel) */
static void tile4x16(const int8_t *A, long lda, const int8_t *bp, int half, int K, int32x4_t c[4][4]) {
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) c[i][j] = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        const int8x16_t a0 = vld1q_s8(A + k), a1 = vld1q_s8(A + lda + k), a2 = vld1q_s8(A + 2 * lda + k),
                        a3 = vld1q_s8(A + 3 * lda + k);
#define ROW(i, ai, g)                                  \
    c[i][0] = vdotq_laneq_s32(c[i][0], b0, ai, g);     \
    c[i][1] = vdotq_laneq_s32(c[i][1], b1, ai, g);     \
    c[i][2] = vdotq_laneq_s32(c[i][2], b2, ai, g);     \
    c[i][3] = vdotq_laneq_s32(c[i][3], b3, ai, g);
#define ROWS(g) ROW(0, a0, g) ROW(1, a1, g) ROW(2, a2, g) ROW(3, a3, g)
        DOT4(0); DOT4(1); DOT4(2); DOT4(3);
#undef ROWS
    }
}

/* 1 row x 32 columns (a full panel) */
static void tile1x32(const int8_t *A, const int8_t *bp, int K, int32x4_t c[8]) {
    for (int j = 0; j < 8; j++) c[j] = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        const int8x16_t a0 = vld1q_s8(A + k);
#define G1(g)                                                                       \
    do {                                                                            \
        const int8_t *bk = bp + ((long)(k >> 2) + (g)) * 128;                       \
        for (int j = 0; j < 8; j++) c[j] = vdotq_laneq_s32(c[j], vld1q_s8(bk + 16 * j), a0, g); \
    } while (0)
        G1(0); G1(1); G1(2); G1(3);
#undef G1
    }
}

/* 2 rows x 32 columns: reads each panel once, which wins for small M */
static void tile2x32(const int8_t *A, long lda, const int8_t *bp, int K, int32x4_t c[2][8]) {
    for (int j = 0; j < 8; j++) c[0][j] = c[1][j] = vdupq_n_s32(0);
    for (int k = 0; k < K; k += 16) {
        const int8x16_t a0 = vld1q_s8(A + k), a1 = vld1q_s8(A + lda + k);
#define G2(g)                                                                       \
    do {                                                                            \
        const int8_t *bk = bp + ((long)(k >> 2) + (g)) * 128;                       \
        for (int j = 0; j < 8; j++) {                                               \
            const int8x16_t b = vld1q_s8(bk + 16 * j);                              \
            c[0][j] = vdotq_laneq_s32(c[0][j], b, a0, g);                           \
            c[1][j] = vdotq_laneq_s32(c[1][j], b, a1, g);                           \
        }                                                                           \
    } while (0)
        G2(0); G2(1); G2(2); G2(3);
#undef G2
    }
}

#define SMALL_M 16
void gemm_q8_neon(const mat *W, const int8_t *xq, const float *xs, int M, int p0, int p1, const float *bias, float *y,
                  int ldy, int accumulate) {
    const int K = W->K;
    for (int p = p0; p < p1; p++) {
        const int8_t *bp = W->q + (long)p * K * 32;
        const int n0 = p * 32;
        int m = 0;
        if (M < SMALL_M)
            for (; m + 2 <= M; m += 2) {
                int32x4_t c[2][8];
                tile2x32(xq + (long)m * K, K, bp, K, c);
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 8; j++)
                        emit4(y + (long)(m + i) * ldy + n0 + 4 * j, accumulate, c[i][j], vld1q_f32(W->s + n0 + 4 * j),
                              xs[m + i], bias ? bias + n0 + 4 * j : NULL);
            }
        for (; m + 4 <= M; m += 4)
            for (int half = 0; half < 2; half++) {
                int32x4_t c[4][4];
                tile4x16(xq + (long)m * K, K, bp, half, K, c);
                const int nn = n0 + half * 16;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        emit4(y + (long)(m + i) * ldy + nn + 4 * j, accumulate, c[i][j], vld1q_f32(W->s + nn + 4 * j),
                              xs[m + i], bias ? bias + nn + 4 * j : NULL);
            }
        for (; m < M; m++) {
            int32x4_t c[8];
            tile1x32(xq + (long)m * K, bp, K, c);
            for (int j = 0; j < 8; j++)
                emit4(y + (long)m * ldy + n0 + 4 * j, accumulate, c[j], vld1q_f32(W->s + n0 + 4 * j), xs[m],
                      bias ? bias + n0 + 4 * j : NULL);
        }
    }
}

void gemm_epilogue(const mat *W, const int32_t *acc, const float *xs, int m0, int m1, const float *bias, float *y,
                   int ldy, int accumulate) {
    const int N = W->N;
    for (int m = m0; m < m1; m++)
        for (int n = 0; n < N; n += 4)
            emit4(y + (long)m * ldy + n, accumulate, vld1q_s32(acc + (long)m * N + n), vld1q_f32(W->s + n), xs[m],
                  bias ? bias + n : NULL);
}

void gemm_epilogue_cols(const mat *W, const int32_t *acc, int ldacc, const float *xs, int M, int n0, int n1,
                        const float *bias, float *y, int ldy, int accumulate) {
    for (int m = 0; m < M; m++)
        for (int n = n0; n < n1; n += 4)
            emit4(y + (long)m * ldy + n, accumulate, vld1q_s32(acc + (long)m * ldacc + n), vld1q_f32(W->s + n), xs[m],
                  bias ? bias + n : NULL);
}

