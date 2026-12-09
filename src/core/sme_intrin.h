/* The few SVE/SME2 intrinsics the SME kernels use, declared directly as clang builtin aliases (as in clang's
 * arm_sve.h / arm_sme.h). clang's own headers cannot be included in builds with -fmodules (Swift Package Manager,
 * Xcode) unless the whole target enables SVE, and the SME code here is enabled per function instead. */
#ifndef FSTT_SME_INTRIN_H
#define FSTT_SME_INTRIN_H
#include <stdint.h>

typedef __SVInt8_t svint8_t;
typedef __SVInt32_t svint32_t;
typedef __SVBool_t svbool_t;
typedef __SVCount_t svcount_t;
typedef __clang_svint8x2_t svint8x2_t;
typedef __clang_svint32x2_t svint32x2_t;

#define SME_AI static __inline__ __attribute__((__always_inline__, __nodebug__))
#define SME_ALIAS(b) __attribute__((__clang_arm_builtin_alias(b)))

SME_AI SME_ALIAS(__builtin_sve_svptrue_b8) svbool_t svptrue_b8(void);
SME_AI SME_ALIAS(__builtin_sve_svptrue_b32) svbool_t svptrue_b32(void);
SME_AI SME_ALIAS(__builtin_sve_svptrue_c8) svcount_t svptrue_c8(void);
SME_AI SME_ALIAS(__builtin_sve_svptrue_c32) svcount_t svptrue_c32(void);
SME_AI SME_ALIAS(__builtin_sve_svld1_s8) svint8_t svld1_s8(svbool_t, int8_t const *);
SME_AI SME_ALIAS(__builtin_sve_svld1rq_s8) svint8_t svld1rq_s8(svbool_t, int8_t const *);
SME_AI SME_ALIAS(__builtin_sve_svld1_s8_x2) svint8x2_t svld1_s8_x2(svcount_t, int8_t const *);
SME_AI SME_ALIAS(__builtin_sve_svst1_s32_x2) void svst1_s32_x2(svcount_t, int32_t *, svint32x2_t);
SME_AI SME_ALIAS(__builtin_sme_svzero_za) void svzero_za(void);
SME_AI SME_ALIAS(__builtin_sme_svmopa_za32_s8_m) void svmopa_za32_s8_m(uint64_t, svbool_t, svbool_t, svint8_t, svint8_t);
SME_AI SME_ALIAS(__builtin_sme_svst1_hor_za32) void svst1_hor_za32(uint64_t, uint32_t, svbool_t, void *);
SME_AI SME_ALIAS(__builtin_sme_svdot_lane_za32_s8_vg1x2) void svdot_lane_za32_s8_vg1x2(uint32_t, svint8x2_t, svint8_t, uint64_t);
SME_AI SME_ALIAS(__builtin_sme_svread_za32_s32_vg1x2) svint32x2_t svread_za32_s32_vg1x2(uint32_t);

#endif
