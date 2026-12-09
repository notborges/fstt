# Transcript cleanup LLM (experimental)

fstt can also run **S1-mini by Superwhisper**, a small open-weights model that turns a raw transcript into clean
text: it drops fillers and false starts, fixes capitalization and punctuation, and writes numbers as digits.

```
in:  so um i need to like send the the report by uh friday no wait make that thursday
out: So I need to send the report by Thursday.
```

S1-mini is a fine-tune of Qwen3-0.6B: 28 layers, width 1024, 16 query / 8 KV heads of 128, SwiGLU 3072, a
151,936-token vocabulary, 596 M parameters. It is English only. Its license is Apache-2.0 plus one term: any use must
keep calling it "S1-mini" by "Superwhisper". The download includes `LICENSE` and `NOTICE`.

```sh
make s1-mini       # download (pinned revision, SHA-256 checked) and convert to models/s1-mini.q8.fstt (602 MB)
make test-s1-mini  # tokenizer and output regression
build/fstt-llm "hey john um just wanted to check if we're still on for three thirty tomorrow"
```

```c
#include "fstt_llm.h"
fstt_llm *l = fstt_llm_load("models/s1-mini.q8.fstt", err, sizeof err);
fstt_llm_set_threads(l, 8);
fstt_llm_prepare(l, NULL);   /* optional: cache the system prompt now (~35 ms) instead of on the first call */
fstt_llm_clean(l, transcript, NULL, out, sizeof out);
```

The control line selects the style: `[Styling: casual|semi-casual|semi-formal|formal] [Structure: prose|lists]
[Context: general|email]`. `NULL` means `semi-formal`, `prose`, `general`.

## Speed

Apple M4 Pro, int8. Each call is one new transcript; the system prompt and control line are already cached. The
inputs are 15-30 words with 11-33 output tokens (`bench/llm_inputs.txt`). Times are median ms per call, measured
with `build/fstt-llm -t 8 --bench 15 < bench/llm_inputs.txt`.

| threads | plain greedy decoding | fstt (draft + verify) |
|---:|---:|---:|
| 1 | 102-297 | 95-186 |
| 4 | | 36-67 |
| 8 | 43-123 | **27-52** |

Working memory is about 26-27 MB at peak:
- **KV cache:** float16, with a position's heads stored together so few pages are touched.
- **Logits:** the vocabulary projection runs in 3 blocks with a running argmax.
- **Tokenizer merges:** a sorted table read in place from the file.

The weights are used in place from the 602 MB file mapping.

## How

**Same engine.** The model runs on the speech model's W8A8 int8 GEMMs (`src/core/gemm.c`): SME2 + NEON for many rows,
NEON for few. Converting to per-row int8 changes nothing measurable here: all six reference outputs are identical to
a float32 forward pass of the original bf16 weights.

**A pass costs memory bandwidth, not math.** Every decoder pass reads all 596 MB of weights, 155 MB of which is the
output projection over the vocabulary. At about 200 GB/s that is 2.9 ms whether the pass handles one token or
several. Each extra row adds about 0.35 ms of NEON compute. One-token-at-a-time decoding therefore costs about
3 ms per output token, and the way to go faster is fewer passes.

**Draft from the transcript, verify in one pass.** The cleaned text is mostly the transcript itself, so the engine
guesses the next several output tokens from it and checks all of them in one pass. The guesser:
- tracks which transcript word the output has reached;
- proposes the following words with likely edits: fillers ("um", "uh") and doubled words dropped, a capital after a
  sentence end, "i" -> "I", contractions restored ("im" -> "I'm", "gonna" -> "going to"), spoken numbers written as
  digits ("two thousand five" -> "2005", "three thirty" -> "3:30"), and a final period and end token.

The model's greedy choice at every drafted position decides what is kept. A wrong guess costs one row of compute,
never a different output. A typical transcript finishes in 4-8 passes instead of 11-33. The draft length adapts:
it shrinks to 2 after a miss and doubles while guesses keep being accepted, up to 8.

**Bit-exact batching.** A token's result is the same whether it is computed in a 30-row prefill, a 9-row
verification or a 1-row pass.

The int8 GEMMs are exact integer arithmetic. The attention kernel computes every score and every output element
with one fixed sequence of operations, whatever the tile shape, and masked weights are exactly zero.

The KV cache is float16, which halves it. On 27 real dictations it changed 4 outputs by a word or a comma compared
with a float32 cache, with no clear winner. `make test-s1-mini` checks that 1 and 8 threads, with and without drafting, give identical text.

**Prefix cache.** The KV cache stays alive between calls, and any token prefix shared with the previous call is
reused. The system prompt and control line (69 tokens) are computed once, so a call only prefills its transcript:
about 3 ms plus 0.27 ms per token.

**Tokenizer.** A byte-level BPE with the Qwen2 pre-tokenizer, written in C. Merges are a sorted table,
binary-searched in place in the file mapping.
Character classes are exact for ASCII and Latin-1 and use coarse ranges elsewhere. `tests/llm_tokenizer.json` has
English, accented, CJK, emoji and digit cases checked against the Hugging Face tokenizer. Input is assumed to be NFC.

## Where the time goes (8 threads, 25-word transcript, about 40 ms)

| | ms |
|---|---:|
| prefill of about 30 transcript tokens (one 30-row pass, SME2) | 10-14 |
| 4-8 verification passes of 1-9 rows | 20-40 |

Things that did not help:
- **Software prefetch** of the next weight panel made one-row passes slower.
- **SME2 for 2-15 rows** is slower than NEON. The 32-row tile is mostly padding.

What helped:
- **A 2-row x 32-column NEON tile.** It reads each weight panel in one pass and made 4-row passes 25% faster. The
  speech decoder uses it too; its transcripts are unchanged.

## Further gains

- **Prefill while the user is still talking.** Calling `fstt_llm_clean` (or `fstt_llm_prepare`) on partial
  transcripts during dictation leaves their KV in the cache. When the final transcript arrives, only the changed
  tail needs prefilling. This is the largest remaining gain, and it belongs to the app.
- **An int4 copy of the weights** would halve the bytes per pass (about 1.5 ms). It changes outputs, so it needs a
  quality evaluation first.
- **Fusing the argmax into the output projection** would avoid writing 150k logits per row. That is a small gain.
