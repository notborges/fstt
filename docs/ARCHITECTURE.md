# How fstt works

fstt runs two speech model families on one engine. Both share the mel front end, the convolutional subsampling,
the int8 GEMM kernels, the worker pool and the working arena. `src/stt/` holds the shared parts, `src/stt/cohere/`
and `src/stt/parakeet/` the encoders and decoders.

## Cohere Transcribe 2 Nano

Cohere Transcribe 2 Nano is an encoder-decoder transformer with 456M parameters:

- **Front end.** Pre-emphasis, 512-point STFT (hop 160, Hann 400), 128 Slaney mel bands, log, per-feature
  normalization. That gives 100 frames per second.
- **Subsampling.** Five convolutions (depthwise-separable, stride 2 three times) reduce that 8x to 12.5 frames
  per second. A 10 s clip becomes 125 frames.
- **Encoder.** 24 FastConformer blocks, width 768, 8 heads, with RoPE and QK-RMSNorm. Each block has two macaron
  SwiGLU feed-forward modules (2304 wide), full bidirectional self-attention, and a convolution module
  (pointwise, GLU, depthwise k=9, SiLU, pointwise).
- **Decoder.** 4 layers, width 1024, grouped-query self-attention (8 query / 4 KV heads), cross-attention to the
  encoder output, SwiGLU 3072, and a tied 16,384-token vocabulary.
- **Prompt.** The decoder is prompted with `<start> <ctx> <bos> <pnc> <clean|verbatim> <language>` and decodes
  greedily until end-of-text.

### Decoding with a draft

A live dictation transcribes the growing recording several times, and each transcript is mostly a prefix of the
next. Each stream transcription passes the previous transcript to the decoder as a draft. After each emitted token,
the decoder looks up where it is in the draft and runs the next 16 draft tokens through all four layers in one
pass, as a batch of rows. The model's own greedy pick at each row decides how many to keep: the matching prefix
is accepted, and the first mismatch becomes the next token. The rows are computed exactly as one-at-a-time steps
would compute them, so the output is identical; only the number of passes changes. The decoder streams its 72 MB
of weights once per pass instead of once per token, so a 65-token transcript takes 5 passes and decoding drops
from about 31 to 12 ms (25 s clip, 8 threads).

### Where the time goes

Encoder and decoder hit opposite hardware limits:

- **Encoder: compute-bound.** It sees all frames at once. Each weight matrix is loaded once and applied to all
  125 frames, so a 10 s clip costs about 46 billion multiply-adds against only 353 MB of weights. The limit is
  arithmetic throughput.
- **Decoder: bandwidth-bound.** It emits one token at a time, and each token depends on the previous one. Every
  token runs all four layers on a single row, so all 72 MB of decoder weights (including the 16 MB vocabulary
  projection) stream from DRAM for about 75 million multiply-adds. The limit is memory bandwidth. The caches
  (16 MB L2 per performance cluster) cannot hold 72 MB between tokens.

On an M4 Pro at 8 threads a 10 s clip takes about 38 ms:

| Stage | Time |
|---|---:|
| Front end | 0.7 ms |
| Subsampling | 2.2 ms |
| Encoder | 19-20 ms |
| Cross-attention K/V | 0.4 ms |
| Decoder (35 tokens) | 14-15 ms |

## Parakeet TDT

NVIDIA's Parakeet TDT models are transducers: a FastConformer encoder, then a small LSTM decoder that walks the
encoder frames.

| | 110M | 0.6B v3 |
|---|---|---|
| Languages | English | 25 European languages, detected automatically |
| Mel bands | 80 | 128 |
| Encoder | 17 blocks, width 512 | 24 blocks, width 1024 |
| Prediction network | 1 LSTM layer, 640 | 2 LSTM layers, 640 |
| Vocabulary | 1,024 | 8,192 |

- **Front end and subsampling.** The same as Cohere's, with ReLU instead of SiLU in the subsampling.
- **Encoder.** Each block runs a macaron FFN (SiLU), self-attention, the convolution module and a second FFN,
  then a LayerNorm. Attention uses Transformer-XL relative positions: the score of query i against key j adds
  `(q_i + v) . P[i - j]` to `(q_i + u) . k_j`, where P projects sinusoidal position encodings. Each task takes 32
  query rows of one head. Those rows only reach T + 31 of the 2T - 1 relative positions, so the position scores
  cost about half of a full product, and the scratch per thread stays at a few hundred KB.
- **Token-and-duration decoding.** At encoder frame t, the joint network adds the projected frame to the projected
  LSTM output, applies ReLU, and scores every token (blank included) and every duration (0-4 frames). A token
  other than blank is emitted and fed to the LSTM; then t advances by the predicted duration, at least 1 after a
  blank. The encoder projection runs once for all frames as one GEMM; each step is one single-row GEMM, plus the
  LSTM and its projection after a token.
- **No Python.** `fstt-convert` reads the `.nemo` file directly: a tar archive holding a PyTorch zip, whose pickle
  is interpreted by a small stack machine that understands only what `torch.save` writes for a state dict.

## Long audio

The models take at most 35 s per call. Longer audio is cut into pieces: the cut goes at the quietest 300 ms between
20 and 33 s into the piece, measured as the energy of 10 ms frames. Each piece is transcribed on its own and the
texts are joined with a space, or without one around Chinese and Japanese. A cut depends only on the audio up to
33.15 s into the piece, and a stream decides it only once more than 35 s is waiting, which is also when a single
call would cut. So a stream cuts at the same places as `fstt_transcribe` and gives the same text, while finishing
each piece during the dictation. Callers with their own pause detection pass pieces of 35 s or less, which are never
cut.

## Silence and loops

Cohere Transcribe normalizes each mel band over the clip, so digital silence (all zeros, as from a muted microphone)
becomes a flat input the model reads as average speech: it invents a sentence and repeats it until the token limit,
"I'm gonna go ahead and do this." over and over. Faint noise, even one bit of it, does not do this. So a piece whose
peak is below -60 dBFS gives no text without running the model, for every model.

Cohere's decoder can still loop on unusual audio. A loop is the same block of tokens, up to 64 long, repeated at the
end of the transcript for 24 tokens or more and at least 4 times; 8 spoken "thank you"s are below that. The decoder
then stops and keeps one copy of the block, and the piece is transcribed again as two halves cut at the quietest
300 ms of its middle half, up to twice. A shorter piece rarely loops in the same place, and speech that really
repeats comes out the same from the halves. Stopping early also saves the time a loop spends running to the token
limit. A loop that starts inside a vocabulary speculation undoes the speculation instead.

## Custom vocabulary

Neither model takes a vocabulary as input (Cohere Transcribe's prompt has no slot for free text), so phrases are
applied while decoding, with the same code for both decoders. A phrase is stored with a space in front, as it appears
after another word, and matched byte by byte against token texts, the SentencePiece word marker reading as that
space. So it is found whichever tokens the model spells it with, from whole words to single letters. When the
vocabulary changes, the tokens that appear at each byte offset of each phrase are looked up once in the token texts
sorted, about 4 ms for 1,300 phrases.

At each step, every token that starts a phrase or continues one matched so far gets the phrase's boost added to its
logit; up to 32 partial matches are followed at once. Boosting one token at a time is not enough on its own: " I"
starts "Iasmin", so with a boost large enough to matter "invoice" turns into "Invoice". So a token that wins only
because of its boost starts a speculation. The decoder saves its state and goes on; once a phrase completes, the
speculation is kept, and when the matches run out first, or the transcript ends, the decoder restores the state and
takes the token the model wanted. Restoring is cheap: Cohere's decoder resets its position, since later steps
overwrite the self-attention cache from there, and Parakeet's restores the frame and its LSTM state. In draft decoding,
draft tokens are accepted under the same rule, row by row, so a stream gives the same text as one call.

The default boost, 5, was chosen on spoken sentences full of rare names: higher values find a few more names but
start changing unrelated clips, and at 8 one clip falls into a loop. See [BENCHMARKS.md](BENCHMARKS.md#custom-vocabulary).

## Numerics

- **W8A8.** Weights are symmetric int8 with one float scale per output row. At run time each activation row is
  quantized to int8 with its own scale (absmax / 127). Dot products accumulate exactly in int32, then the
  epilogue computes `(acc * x_scale) * w_scale + bias`.
- **Exceptions.** Attention scores, softmax, norms and activations stay in float32.
- **No fused multiply-add.** The whole library builds with FMA contraction off (`#pragma clang fp contract(off)`),
  so every kernel path produces bit-identical results.
- **Offline folding.** The converter folds what it can into the weights ahead of time:
  - BatchNorm into the depthwise convolution
  - the 0.5 macaron residual scale into the feed-forward down projections
  - 1/sqrt(d) into the query norms
  - the decoder's encoder bridge into the cross-attention K/V projections, computed in double
  - for Parakeet, 1/sqrt(d) into the query projection and both position biases, and the two LSTM biases into one

  It also concatenates Q/K/V, gate/up and the LSTM input and hidden weights into single matrices.

## Kernels

- **Weight layout.** Int8 weights are stored in 32-row panels, `[N/32][K/4][32][4]`. Each 128-byte line holds 32
  output rows x 4 inputs. That line serves both kernels without repacking:
  - one 64-byte SME2 vector is 16 rows x 4 inputs
  - one 16-byte NEON vector is 4 rows x 4 inputs, the form `sdot` (by-lane) expects
- **NEON (every Apple Silicon chip).**
  - `sdot` tiles: 4 activation rows x 16 output columns for matrices, 1 x 32 for single rows.
  - About 0.25 trillion int8 multiply-adds per second per performance core. `smmla` (i8mm) measured no faster on
    M4.
- **SME2 (M4 and later).**
  - `SMOPA` outer products into four ZA tiles give a 32x32 int32 block per pass, about 1.8-2.0 trillion
    multiply-adds per second per SME unit.
  - Streaming-mode vector arithmetic is slow, so results leave ZA as raw int32 and a NEON pass applies the scales.
  - The SME code is enabled per function (`target("sme2")`) and called only when `hw.optional.arm.FEAT_SME2`
    is set.
- **SME scheduling.** An M4 Pro has one SME unit per performance cluster:
  - Two threads in the same cluster share one unit, so placing them blindly loses half the throughput.
  - Each worker reads its cluster from `TPIDR_EL0`; macOS keeps `cluster << 12 | cpu` there (observed, used only
    as a hint).
  - The first worker in each cluster drives that cluster's SME unit, claiming 32x32 tiles from the front of the
    work list.
  - Every other worker computes tiles with NEON from the back.
  - A parallel pass afterwards scales the SME tiles, so the units never wait on the epilogue.
  - This took the encoder from 34 to 20 ms.
- **Decoder at one thread.** Single-row products use an SME2 indexed dot-product GEMV.

## Threads and memory

- **Worker pool.** The pool has no barriers. Each job is a generation number. Workers claim task indices with
  compare-and-swap on one word and only tasks must finish, so a descheduled worker never stalls a job. Workers
  spin 0.3 ms after a job, then sleep on a condition variable. Per-row work is grouped into a few chunks per
  thread.
- **Weights.** The model file is mapped read-only and used in place. Those pages are clean and evictable and do
  not count toward the process's dirty memory.
- **Working memory.** One arena, sized for the clip and reused across calls. Buffers are shared between phases:
  - **Self-attention** uses the FFN's buffers.
  - **SME results** go straight into the GEMM output when it is overwritten.
  - **The subsampling front end** and the cross-attention K/V projection work in strips.

  Peak process footprint is about 14 MB for 10 s and 22 MB for 25 s. Every buffer change keeps transcripts
  bit-identical.
- **Clock ramp.** After about 1 s of idle, Apple Silicon needs ~40 ms of sustained load to ramp its clocks. Light
  periodic work does not keep them up. `fstt_warm()` pre-ramps them when the caller knows a transcription is
  coming.

## Limits, and what was tried

`docs/BENCHMARKS.md` compares the measured times with the hardware floors:

- **Encoder.** About 13 ms at peak SME2 throughput for 46 GMAC.
- **Decoder.** About 9 ms at peak DRAM bandwidth for 2.5 GB of weight reads.
- **NEON only.** About 75-80% of what the cores can physically do.

Further speedups need less work, not faster kernels. Experiments so far:

| Experiment | Result |
|---|---|
| Fusing quantization, epilogues and elementwise passes | <1% gain |
| int4 decoder | 3x the character error rate |
| int4 copy of the decoder as a speculative draft | exact but slower (37 MB, not cache-resident) |
| Cohere's CTC timestamp head as a draft | it is an aligner, not a recognizer |
| Lookahead decoding, weight compression | little or no gain at this size |

The most promising remaining idea is application-side: use a partial transcript made while the user is still
speaking as a draft for exact speculative verification.
