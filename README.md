# fstt

Fast, small, on-device speech-to-text for Apple Silicon Macs, in plain C11 with no dependencies beyond macOS. It runs
memory-mapped int8 models on the CPU alone:

- [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano): 14 languages, clean
  and verbatim transcripts
- [NVIDIA Parakeet TDT 110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m): English, about 13 ms for 10 s of
  audio
- [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3): 25 European languages, detected
  automatically

- **Fast.** With Cohere Transcribe, a 10 s clip transcribes in about 38 ms on an M4 Pro (8 threads, its fastest setting), about 107 ms
  on one thread. On M4 and later the big matrix multiplications run on the SME2 matrix units; every Apple Silicon
  chip gets a tuned NEON path.
- **Small.** The 444 MB model is used in place from a read-only file mapping, so it does not count as app memory.
  A 10 s transcription needs about 14 MB of working memory (25 s: about 24 MB), and 80 s of live dictation with a
  preview every half second stays under 50 MB.
  Idle handles use no CPU.
- **Faithful.** Outputs match Cohere's reference transcripts on its 28 bundled test clips (23/28 exact, 0.2%
  character difference, all from int8 rounding). The float32 path matches all 56 exactly. For Parakeet, the
  float32 path matches the Hugging Face transformers reference exactly on every test clip.
- **CPU only.** No Metal, GPU or Neural Engine: nothing to compile on first launch, a model loads in milliseconds,
  the GPU stays free for everything else on the Mac, and the output is the same on every chip and thread count.
  SME2 and NEON are instructions of the CPU cores themselves.
- **Embeddable.** A C library (`libfstt.a`, one header), a Swift Package, and a command-line tool.
- **Transcript cleanup (experimental).** Also runs S1-mini by Superwhisper, an open-weights transcript cleanup model
  (fillers, punctuation, capitals, numbers), in 27-52 ms per transcript on 8 threads, with output identical to plain
  greedy decoding. See [docs/LLM.md](docs/LLM.md).

Audio of any length: anything over 35 s is cut at pauses and transcribed piece by piece. Requires an Apple
Silicon Mac (M1 or later) and macOS 14+.

## Supported models

The repository contains no model weights. The `make` targets below download them from Hugging Face at a pinned
revision, check their SHA-256 and convert them. The engine is tuned and tested for exactly these:

| Model | Job | `make` | File | Source | License |
|---|---|---|---|---|---|
| Cohere Transcribe 2 Nano | speech to text, 14 languages | `cohere-nano` | 444 MB | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | Apache-2.0 |
| Parakeet TDT 110M | speech to text, English | `parakeet-110m` | 118 MB | [nvidia/parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | CC-BY-4.0 |
| Parakeet TDT 0.6B v3 | speech to text, 25 languages | `parakeet-v3` | 648 MB | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC-BY-4.0 |
| S1-mini by Superwhisper | transcript cleanup, English | `s1-mini` | | [superwhisper/s1-mini](https://huggingface.co/superwhisper/s1-mini) | Apache-2.0 + attribution term |

Languages:
- **Cohere Transcribe:** English, Portuguese, Spanish, French, German, Italian, Dutch, Polish, Greek, Arabic,
  Japanese, Korean, Chinese, Vietnamese.
- **Parakeet v3:** Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek,
  Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian,
  Spanish, Swedish, Ukrainian.

Cohere Transcribe takes a language and a clean or verbatim mode. Parakeet takes neither: it detects the language,
and its transcripts come punctuated and capitalized.

Other models are not supported. The converter checks the architecture and refuses anything else. Fine-tunes with
the same architecture and tokenizer format should convert, but they are untested.

## Quick start

```sh
git clone https://github.com/notborges/fstt.git && cd fstt
make                 # build/libfstt.a, build/fstt, build/fstt-llm, build/fstt-convert
make cohere-nano     # download the model from Hugging Face (about 0.9 GB, checksum-verified) and convert it
build/fstt -m models/cohere-nano.q8.fstt --lang en clip.wav

make parakeet-110m   # or make parakeet-v3
build/fstt -m models/parakeet-110m.q8.fstt clip.wav
```

`fstt` reads 16 kHz WAV files (mono or stereo, PCM16 or float32). Convert other audio with
`afconvert -f WAVE -d LEI16@16000 -c 1 input.m4a clip.wav`. Run `build/fstt --help` for all options.

## Use it in an app

**Swift Package.** Add this repository as a package dependency and import `Fstt`:

```swift
import Fstt

let stt = try Fstt(modelPath: modelURL.path, threads: 8)
let text = try stt.transcribe(samples, language: "en")   // samples: [Float], 16 kHz mono
```

`examples/swift/main.swift` shows how to load and resample any audio file with AVFoundation
(`swift run -c release fstt-swift-example models/cohere-nano.q8.fstt clip.m4a en`).

**C.** Link `build/libfstt.a` with `-framework Accelerate` and include `src/include/fstt.h`:

```c
#include "fstt.h"

char err[256], text[4096];
fstt *m = fstt_load("cohere-nano.q8.fstt", err, sizeof err);
fstt_set_threads(m, 8);
fstt_transcribe(m, pcm, n_samples, "pt", /*clean=*/1, text, sizeof text);
fstt_free(m);
```

See `examples/minimal.c` and the comments in [`fstt.h`](src/include/fstt.h) (threading, memory, limits).

The model file is not bundled. Ship the `.fstt` file with your app or download it on first run
(`scripts/download-cohere.sh` or `scripts/download-parakeet.sh`, then `fstt-convert`). Cohere's weights are
Apache-2.0; NVIDIA's Parakeet weights are CC-BY-4.0, which requires crediting NVIDIA.

**Live dictation.** Feed audio while it is recorded and ask for text at any time: a preview while the user speaks,
then the final text on release. The final text is exactly what `transcribe` returns. Long dictations are cut at
pauses while the user speaks and each finished piece is transcribed for good, so on release only the last piece is
left: after 97 s of speech, Parakeet 110M needs 13 ms and Cohere Transcribe 27 ms (8 threads), against 128 ms and
376 ms for the whole recording in one call. Each preview also serves as a
draft for the next pass, which halves Cohere Transcribe's decoding time on release (25 s clip, 8 threads: 88 →
68 ms), and running previews keeps the CPU clocks up.

Previews run on half of the engine's threads by default, which uses about a third less CPU for previews about 30%
slower; set `previewThreads` to trade one for the other. The final text always uses every thread. A preview with no
new audio since the last one returns the same text without running the model.

```swift
let stream = try stt.startStream(language: "en")
try stream.feed(chunk)                 // as audio arrives
let preview = try stream.preview()     // any time
let text = try stream.transcribe()     // after the last chunk
```

In C: `fstt_stream_start`, `fstt_stream_feed`, `fstt_stream_preview`, `fstt_stream_transcribe`,
`fstt_stream_set_preview_threads`, `fstt_stream_free`. `build/fstt --live 1000 clip.wav` replays a file as a
dictation.

**Custom vocabulary.** List the names and terms of the domain, written as they should appear, and close calls go to
them: on Cohere Transcribe "Neve" becomes "Niamh", "Superbase" becomes "Supabase", "Zotchital" becomes "Xochitl". A
phrase only replaces what the model heard when the whole phrase fits, so speech that sounds nothing like it stays
as it was. Each phrase can carry its own boost; the default suits most lists. Thousands of phrases cost no
measurable time.

```swift
try stt.setVocabulary(["Siobhan", "Kubernetes", "Supabase"])
try stt.addVocabulary("Xochitl", boost: 8)   // a name the model keeps missing
```

In C: `fstt_vocab_add(m, "Supabase", 0)` (0 for the default boost) and `fstt_vocab_clear(m)`. On the command line:
`--vocab words.txt`, one phrase per line, optionally followed by a tab and its boost.

**Latency after idle.** After about a second of idle, Apple Silicon needs about 40 ms of load to ramp up its clocks,
so the first transcription runs about 15 ms slower. When one is about to start, for example when a dictation key
is pressed, call `fstt_warm(m, 40)`.

## Performance

Apple M4 Pro, median warm latency. Each cell is **NEON / SME2**: NEON (`--no-sme`) is what M1-M3 chips run, SME2
is used on M4 and later.

| clip | threads | Cohere Transcribe Nano | Parakeet 110M | Parakeet v3 |
|---|---:|---:|---:|---:|
| 5 s | 1 | 143 / 54 ms | 43 / 19 ms | 199 / 58 ms |
| 5 s | 8 | 30 / 22 ms | 9 / 7 ms | 35 / 22 ms |
| 10 s | 1 | 277 / 107 ms | 83 / 37 ms | 387 / 109 ms |
| 10 s | 8 | 52 / 40 ms | 16 / 13 ms | 63 / 38 ms |
| 25 s | 1 | 676 / 265 ms | 217 / 102 ms | 980 / 302 ms |
| 25 s | 8 | 129 / 91 ms | 39 / 32 ms | 155 / 108 ms |

M1-M3 chips have fewer and slower cores than an M4 Pro, so expect their NEON times to be higher than this column.

Methodology, more numbers and how close this is to the hardware limits: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
How it works: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Build options

| | |
|---|---|
| `make` | library, command-line tools, converter |
| `make cohere-nano`, `make parakeet-110m`, `make parakeet-v3`, `make s1-mini` | download a model (pinned revision, SHA-256 checked) and convert it |
| `make test` | kernel tests, then the checks of every converted model |
| `make test-cohere` | all 28 reference clips in both modes at 1 and 8 threads |
| `make test-parakeet` | Parakeet transcripts against the transformers reference (fetches the 28 clips if needed) |
| `make test-s1-mini` | cleanup tokenizer and output checks ([docs/LLM.md](docs/LLM.md)) |
| `make test-kernels` | kernel tests only (no model needed) |
| `make bench` | latency / CPU / memory matrix (`BENCH_ARGS="--quick --save"`) |
| `make examples` | `build/minimal` |
| `make SME=0` | build without SME2 code (older toolchains; `make clean` first) |
| `swift build` | Swift Package (`Fstt`, `CFstt`) |

`fstt-convert <hf-dir or .nemo> <out.fstt> [--f32]` converts a downloaded checkpoint. `--f32` keeps float32
weights (Cohere: 1.8 GB; exact reference numerics, about 4x slower).

## Layout

```
src/include/     public C API: fstt.h (speech), fstt_llm.h (cleanup)
src/core/        file format, W8A8 GEMM driver, NEON and SME2 kernels, worker pool, row operations
src/stt/         speech models: loading, mel front end, subsampling, conv module, long audio, streams, vocabulary
src/stt/cohere/    Cohere Transcribe encoder and decoder
src/stt/parakeet/  Parakeet TDT encoder and transducer decoder
src/llm/         S1-mini: loading, BPE tokenizer, attention, forward pass, drafter, generation
cli/             fstt and fstt-llm command-line tools
tools/convert/   converter from Hugging Face safetensors and NeMo .nemo files to .fstt
swift/           Swift wrapper (Swift Package product Fstt)
examples/        minimal C and Swift programs
tests/           kernel tests; transcript, long audio, vocabulary and cleanup regression
bench/           latency, CPU and memory benchmarks
docs/            architecture, file format, benchmarks, cleanup model
```

## License

MIT, see [LICENSE](LICENSE). The Cohere Transcribe 2 Nano weights are distributed by Cohere under Apache-2.0. The
Parakeet TDT weights are distributed by NVIDIA under CC-BY-4.0.
S1-mini by Superwhisper is distributed by Superwhisper under Apache-2.0 with an attribution term (its LICENSE and NOTICE
are downloaded with it).
