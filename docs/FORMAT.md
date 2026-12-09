# The .fstt model format

One little-endian file, memory-mapped read-only and used in place. `fstt-convert` (`tools/convert/`) writes it from a
Hugging Face checkpoint (`model.safetensors`, `config.json`, `tokenizer.json`, `processor_config.json`) or, for
Parakeet, straight from NVIDIA's `.nemo` file. `src/core/format.h` holds the C definitions. Files start with a
magic number:

| Magic | Model |
|---|---|
| `FST1` | Cohere Transcribe 2 |
| `FPK1` | Parakeet TDT |
| `FLM1` | language model (S1-mini) |

```
fstt_hdr_t                  magic "FST1" (0x31545346), format version (1), tensor count, model config
fstt_ent_t x n_tensors      name, dtype, shape, offsets
zero padding to 16 KB         the blob region starts on a page boundary
blobs                         each 64-byte aligned
```

## Header

`fstt_hdr_t` = `{ uint32 magic, version, n_tensors, reserved; fstt_cfg_t cfg }`.

`fstt_cfg_t` holds:
- **encoder shape:** layers, width, heads, head dim, FFN width, conv kernel, subsampling channels, mel bands
- **decoder shape:** layers, width, heads, KV heads, head dim, FFN width, vocabulary, max length
- **special token ids:** end, begin, pad, start, context, punctuation, verbatim, clean, unknown language
- **language table:** up to 16 two-letter codes with their token ids
- **constants:** the two RMSNorm epsilons and the two RoPE thetas

## Tensor entries

`fstt_ent_t` = `{ char name[48]; uint32 dtype, rows, cols, reserved; uint64 off, nbytes, scale_off }`.
Offsets are absolute file offsets. Every tensor is at most 2-D.

| dtype | Payload |
|---|---|
| `F32` (0) | float32 `[rows][cols]`, row-major |
| `Q8` (1) | int8 in 32-row panels `[rows/32][cols/4][32][4]`, plus float32 per-row scales `[rows]` at `scale_off`. Symmetric, \|q\| <= 127. Requires rows % 32 == 0 and cols % 16 == 0. |
| `BYTES` (2) | opaque bytes |

**Q8 panels.** For each block of 32 output rows and each group of 4 input columns, the file stores 32 x 4
contiguous bytes. Element (row r, column k) of panel p sits at byte `p*cols*32 + (k/4)*128 + (r%32)*4 + k%4`.
Each 128-byte line serves both kernels:
- as two 64-byte SME2 vectors (16 rows x 4 columns each), read directly by `SMOPA`
- as eight 16-byte NEON vectors (4 rows x 4 columns), the operand form of `sdot` by lane

## Cohere Transcribe tensors

| Prefix | Contents |
|---|---|
| `fe.window`, `fe.fb` | Hann window (400) and Slaney mel filterbank (128 x 257) |
| `sub.*` | subsampling convolutions and the output projection to width 768 |
| `e<L>.ff{0,1}.{ln,gu.w,gu.b,dn.w,dn.b}` | macaron FFNs (gate and up concatenated; 0.5 folded into `dn`) |
| `e<L>.at.{ln,qkv.w,o.w,o.b,qn,kn}` | self-attention (Q, K, V concatenated; 1/sqrt(d) folded into `qn`) |
| `e<L>.cv.{ln,pw1.w,pw1.b,dw.w,dw.b,pw2.w,pw2.b}` | conv module (BatchNorm folded into `dw`) |
| `e.fln` | encoder final norm |
| `d<L>.s.*`, `d<L>.x.*`, `d<L>.m.*` | decoder self-attention, cross-attention, MLP. `x.kv.w` is the encoder bridge folded into the cross K/V projections. |
| `d.fln`, `d.emb` | decoder final norm, tied embedding / output projection (16384 x 1024) |
| `vocab` | 16,384 NUL-terminated token strings |
| `tok.meta` | uint16 per token: `0xFFFF` = special (not printed), `0x1xx` = byte-fallback token for byte `xx`, `0` = normal |

## Parakeet files

Same entry table and blob rules. The header is `fstt_pk_hdr_t` = `{ uint32 magic, version, n_tensors, reserved;
fstt_pk_cfg_t cfg }`. `fstt_pk_cfg_t` holds:
- **encoder shape:** mel bands, subsampling channels, layers, width, heads, head dim, FFN width, conv kernel
- **decoder shape:** vocabulary size `V` (blank is token `V`), prediction network layers and width, joint width
- **joint output:** `n_out` rows: `V + 1` token logits, then one logit per duration, then zero padding to a
  multiple of 32
- **decoding:** the duration values (up to 8, in frames) and `max_symbols`, the most tokens emitted on one frame
- **constants:** the LayerNorm epsilon

| Name | Contents |
|---|---|
| `fe.*`, `sub.*` | as in Cohere files; the subsampling uses ReLU |
| `e<L>.ff{1,2}.{ln,lnb,up.w,up.b,dn.w,dn.b}` | macaron FFNs (0.5 folded into `dn`) |
| `e<L>.at.{ln,lnb,qkv.w,qkv.b,pos.w,u,v,o.w,o.b}` | relative-position self-attention: Q, K, V concatenated, the position projection, the two position biases. 1/sqrt(d) is folded into Q, `u` and `v`. |
| `e<L>.cv.{ln,lnb,pw1.w,pw1.b,dw.w,dw.b,pw2.w,pw2.b}` | conv module (BatchNorm folded into `dw`) |
| `e<L>.out.{ln,lnb}` | the LayerNorm closing each block |
| `p.emb` | prediction network embedding `[V + 1][d_pred]`, float32 |
| `p.lstm<L>.{w,b}` | LSTM layer: input and hidden weights side by side `[4 d_pred][2 d_pred]`, gates i, f, g, o; biases summed |
| `j.{pred,enc,out}.{w,b}` | joint network: prediction and encoder projections, output layer |
| `vocab`, `tok.meta` | as in Cohere files, from the SentencePiece vocabulary in the `.nemo` file |

Models without biases get zero biases, so every model has the same tensors.

## Language model files

Same entry table and blob rules. The header is `fstt_llm_hdr_t` = `{ uint32 magic, version, n_tensors, reserved;
fstt_llm_cfg_t cfg }`, where `fstt_llm_cfg_t` holds the shape (layers, width, heads, KV heads, head dim, FFN width,
vocabulary, merge count), the chat token ids, the RMSNorm epsilon and the RoPE theta.

| Name | Contents |
|---|---|
| `l<L>.{ln1,ln2,qn,kn}` | norms (1/sqrt(d) folded into `qn`) |
| `l<L>.{qkv.w,o.w,gu.w,dn.w}` | attention and MLP matrices (Q, K, V and gate, up concatenated) |
| `fln`, `emb` | final norm, tied embedding / output projection |
| `tok.off`, `tok.bytes` | uint32 offsets `[V+1]` into the raw bytes of every token |
| `tok.special` | uint8 per token: 1 for special tokens |
| `merges` | `{ uint64 left << 32 \| right; int32 rank, merged }` per BPE merge, sorted by key and binary-searched in place |

The loaders check magic, version, shapes and bounds, and refuse anything else.
