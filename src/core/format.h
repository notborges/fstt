/* .fstt model file format (little endian), shared by the converter and the engine.
 *
 *   [fstt_hdr_t][fstt_ent_t x n_tensors] ... 64-byte aligned blobs ...
 *
 * Every tensor is at most 2-D [rows][cols]. dtype:
 *   FSTT_F32 : float32 data
 *   FSTT_Q8  : int8 [rows][cols] in 32-row panels + float32 per-row scales at scale_off (symmetric, |q| <= 127).
 *             Panel layout [rows/32][cols/4][32][4]: for each group of 32 rows (output channels) and each group
 *             of 4 columns (k), 32 x 4 contiguous bytes. One SME2 vector (64 B) = 16 rows x 4 k; one NEON
 *             vector (16 B) = 4 rows x 4 k (sdot lane form). rows % 32 == 0, cols % 16 == 0.
 *   FSTT_BYTES: opaque bytes (vocab, token metadata)
 * The whole file is memory-mapped read-only; weights are used in place. */
#ifndef FSTT_FORMAT_H
#define FSTT_FORMAT_H
#include <stdint.h>

#define FSTT_MAGIC 0x31545346u /* "FST1" */
#define FSTT_FORMAT_VERSION 1
#define FSTT_ALIGN 64

enum { FSTT_F32 = 0, FSTT_Q8 = 1, FSTT_BYTES = 2 };

typedef struct {
    /* encoder */
    int32_t L_enc, d_enc, H_enc, dk_enc, dff_enc, ksz, C, n_mel;
    /* decoder */
    int32_t L_dec, d_dec, H_dec, H_kv_dec, dk_dec, dff_dec, V, max_len;
    /* special tokens */
    int32_t eos, bos, pad, start, ctx, pnc, verbatim, clean, unklang;
    int32_t n_langs;
    char lang_code[16][4];
    int32_t lang_tok[16];
    float eps_enc, eps_dec, theta_enc, theta_dec;
} fstt_cfg_t;

typedef struct {
    uint32_t magic, version, n_tensors, reserved;
    fstt_cfg_t cfg;
} fstt_hdr_t;

typedef struct {
    char name[48];
    uint32_t dtype, rows, cols, reserved;
    uint64_t off, nbytes, scale_off;
} fstt_ent_t;

/* Parakeet TDT files (magic "FPK1"): FastConformer encoder with relative-position attention, LSTM prediction network
 * and a joint network whose n_out rows (zero padded to a multiple of 32) hold V + 1 token logits, blank last, then
 * n_dur duration logits. Same entry table, vocab and tok.meta as Cohere files. */
#define FSTT_PK_MAGIC 0x314b5046u /* "FPK1" */
typedef struct {
    int32_t n_mel, C, L, d, H, dk, dff, ksz;
    int32_t V, L_pred, d_pred, d_joint, n_out, n_dur, max_symbols;
    int32_t dur[8];
    float eps;
} fstt_pk_cfg_t;

typedef struct {
    uint32_t magic, version, n_tensors, reserved;
    fstt_pk_cfg_t cfg;
} fstt_pk_hdr_t;

/* Language model files (.fstt with magic "FLM1"): Qwen3-style decoder-only LM, same entry table and blob rules.
 * Tokenizer: tok.off uint32 [V+1] offsets into tok.bytes (raw bytes per token, byte-level BPE decoded),
 * tok.special uint8 [V], merges {uint64 left << 32 | right; int32 rank, merged} [n_merges] sorted by key
 * (binary-searched in place from the mapping). */
#define FSTT_LLM_MAGIC 0x314d4c46u /* "FLM1" */
typedef struct {
    int32_t L, d, H, Hkv, dk, dff, V, n_merges;
    int32_t im_start, im_end, endoftext, think, think_end, reserved[3];
    float eps, theta;
} fstt_llm_cfg_t;

typedef struct {
    uint32_t magic, version, n_tensors, reserved;
    fstt_llm_cfg_t cfg;
} fstt_llm_hdr_t;

#endif
