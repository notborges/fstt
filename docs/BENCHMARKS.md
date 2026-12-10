# Benchmarks

All numbers are from an Apple M4 Pro (10 performance + 4 efficiency cores, 48 GB) running int8 models. Sections
without a model name are Cohere Transcribe 2 Nano.
Latency is wall time for one `fstt_transcribe` call. Model loading is excluded; it is a few milliseconds of
mmap. Results vary by a few percent from run to run.

## Reproduce

```sh
make bench                                   # bench/bench.py: 2-25 s clips x 1,2,4,8 threads
make bench BENCH_ARGS="--quick --save"       # shorter, saved to bench/results/
```

`bench/bench.py` reports one row per clip and thread count:

| Column | Meaning |
|---|---|
| best / median / p90 | warm latency over back-to-back runs |
| idle | median latency when each run follows 1 s of idle: closest to a dictation key press |
| cpu | CPU time per run summed over threads; a battery proxy, since spinning counts |
| enc / dec | encoder and decoder stage minimums |
| first | first call in a fresh process (page faults on the mapped weights) |
| peak | peak memory footprint of the process |

## Thread count

8 threads is the fastest setting on the M4 Pro, which is why the tables stop there. Beyond 8 the threads spend more
time waiting on each other than they save, and past the 10 performance cores they land on efficiency cores, which
every other thread then waits for. Median ms and CPU ms per run, Cohere Transcribe:

| clip | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---:|---:|---:|---:|---:|---:|
| en 5 s | 24 (98 cpu) | 22.5 (135) | **22.1** (177) | 24.1 (225) | 31.8 (333) | 37.9 (475) |
| en 10 s | 43 (175) | 40 (239) | **37** (302) | 41 (350) | 47 (531) | 57 (742) |
| en 25 s | 137 (526) | 91 (547) | **83** (665) | 93 (822) | 101 (1108) | 118 (1465) |

## NEON and SME2

Median warm latency. "NEON" is `--no-sme`, which is also what M1-M3 chips run.

| clip | threads | NEON | SME2 |
|---|---:|---:|---:|
| en 5 s | 1 | 143 ms | 54 ms |
| en 5 s | 2 | 76 ms | 37 ms |
| en 5 s | 4 | 42 ms | 25 ms |
| en 5 s | 8 | 30 ms | 22 ms |
| pt 10 s | 1 | 277 ms | 107 ms |
| pt 10 s | 2 | 147 ms | 74 ms |
| pt 10 s | 4 | 80 ms | 46 ms |
| pt 10 s | 8 | 52 ms | 40 ms |
| en 25 s | 1 | 676 ms | 265 ms |
| en 25 s | 2 | 358 ms | 151 ms |
| en 25 s | 4 | 188 ms | 140 ms |
| en 25 s | 8 | 129 ms | 91 ms |

## Memory

Peak process footprint (`/usr/bin/time -l`). The weights are mapped from the file, so these numbers are working
memory only. The model's 444 MB stay in the file cache, not in the app's memory.

| clip | threads | peak |
|---|---:|---:|
| 10 s | 1 | 12.9 MiB |
| 10 s | 8 | 13.9 MiB |
| 25 s | 1 | 21.4 MiB |
| 25 s | 8 | 22.8 MiB |

## Full matrix (SME2 on)

| clip | thr | best | median | p90 | after 1 s idle | cpu/run | enc | dec | first | peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| en 2 s | 1 | 26.1 | 26.8 | 27.4 | 33.9 | 27 | 14.3 | 8.3 | 50.0 | 16 |
| en 2 s | 8 | 13.0 | 13.5 | 14.5 | 22.4 | 104 | 8.0 | 3.9 | 25.1 | 16 |
| en 5 s | 1 | 53.0 | 54.3 | 56.3 | 61.3 | 54 | 30.1 | 14.6 | 79.0 | 20 |
| en 5 s | 8 | 22.3 | 24.1 | 27.4 | 35.4 | 186 | 13.1 | 6.9 | 38.6 | 21 |
| pt 10 s | 1 | 106.1 | 107.2 | 108.2 | 114.1 | 107 | 56.8 | 32.4 | 133.5 | 22 |
| pt 10 s | 8 | 37.2 | 39.6 | 41.2 | 54.6 | 303 | 19.2 | 14.4 | 56.2 | 24 |
| en 25 s | 1 | 262.8 | 264.2 | 266.5 | 275.0 | 264 | 153.3 | 66.8 | 297.3 | 37 |
| en 25 s | 8 | 83.1 | 83.9 | 93.2 | 106.5 | 683 | 45.2 | 28.7 | 99.4 | 39 |

Times are in ms. Running 8 threads costs about 8x the CPU time of 1 thread for a 3x speedup, mostly from workers
spinning between jobs. For battery-sensitive use, 2-4 threads is a good middle ground.

## Live dictation

`build/fstt --live 1000` feeds the clip a second at a time with a preview after each, then times the final pass.
Warm median ms, Cohere Transcribe; "plain" is `fstt_transcribe` on the same clip.

| clip | threads | plain | final pass with draft | decoder plain | decoder with draft |
|---|---:|---:|---:|---:|---:|
| pt 10 s | 1 | 106 | 92 | 32 | 18 |
| pt 10 s | 8 | 38 | 33 | 15 | 10 |
| en 25 s | 1 | 267 | 225 | 65-71 | 28 |
| en 25 s | 8 | 87 | 68 | 29-31 | 12 |

Over all 28 clips in both modes, the final texts equal the plain ones (112/112, at 1 and 8 threads), and the
decoder takes 3x less time in total. Parakeet's decoder is already about 1-3 ms, so it gains nothing here.

Preview threads, `build/fstt -t 8 --live 1000 --preview-threads N` on the en 25 s clip: 24 previews, then the final
pass on 8 threads. CPU is the whole process, in seconds.

| model | preview threads | preview avg | last preview | final pass | CPU |
|---|---:|---:|---:|---:|---:|
| Cohere Transcribe | 8 | 38.6 | 64.7 | 67 | 8.2 |
| Cohere Transcribe | 4 | 52.2 | 81.4 | 66 | 5.5 |
| Cohere Transcribe | 2 | 79.4 | 142.3 | 67 | 4.5 |
| Parakeet 110M | 8 | 17.4 | 31.1 | 31 | 3.7 |
| Parakeet 110M | 4 | 21.4 | 47.0 | 32 | 2.4 |
| Parakeet 110M | 2 | 33.3 | 64.1 | 32 | 1.9 |
| Parakeet v3 | 8 | 56.3 | 107.8 | 99 | 11.2 |
| Parakeet v3 | 4 | 71.6 | 140.7 | 111 | 8.2 |
| Parakeet v3 | 2 | 103.3 | 159.3 | 108 | 5.4 |

Half the threads, the default, saves about a third of the CPU.

## Custom vocabulary

Seven sentences full of rare names (five English, two Portuguese) spoken with the macOS voices Samantha, Daniel
and Luciana, transcribed without and with a vocabulary of their 23 names. "Unrelated clips changed" counts the 28
reference clips, in the languages each model supports, whose text changes with that vocabulary. Parakeet 110M is
English only, so it gets the five English sentences.

| model | without | boost 3 | boost 5 (default) | boost 8 | unrelated clips changed at 5 / 8 |
|---|---:|---:|---:|---:|---:|
| Cohere Transcribe | 10/23 | 13/23 | 14/23 | 16/23 | 0/28 / 4/28 |
| Parakeet 110M | 2/16 | 2/16 | 2/16 | 4/16 | 0/2 / 1/2 |
| Parakeet v3 | 7/23 | 11/23 | 12/23 | 16/23 | 0/18 / 0/18 |

Without the speculation rule (every boosted token kept), boost 3 changes 6/28 unrelated Cohere clips and 3/18 on
Parakeet v3. The names still missed mostly sound unlike their spelling to these voices ("Aoife" read as "EFA").
With all 1,308 names of `/usr/share/dict/propernames` added, 1 of the 28 clips changes, a name the model already
spelled phonetically, and decoding time does not change measurably.

## Parakeet

Same machine and method, `bench/bench.py models/parakeet-110m.q8.fstt --threads 1,8 --quick` (and the same for
v3). Times in ms; "after 1 s idle" is the median when each run follows 1 s of idle.

| model | clip | thr | best | median | after 1 s idle | cpu/run | enc | dec | peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 110M | en 5 s | 1 | 18.4 | 18.6 | 37.0 | 19 | 12.8 | 1.6 | 9 |
| 110M | en 5 s | 8 | 7.4 | 7.4 | 22.0 | 60 | 5.8 | 0.6 | 10 |
| 110M | pt 10 s | 1 | 36.4 | 36.6 | 61.0 | 37 | 25.6 | 2.6 | 10 |
| 110M | pt 10 s | 8 | 12.8 | 13.1 | 26.9 | 106 | 9.6 | 1.1 | 11 |
| 110M | en 25 s | 1 | 101.8 | 102.4 | 126.1 | 103 | 74.7 | 5.6 | 13 |
| 110M | en 25 s | 8 | 31.1 | 31.6 | 48.1 | 252 | 23.1 | 2.5 | 15 |
| v3 | en 5 s | 1 | 57.2 | 58.2 | 82.7 | 58 | 47.1 | 4.1 | 14 |
| v3 | en 5 s | 8 | 21.1 | 22.1 | 41.8 | 176 | 18.0 | 1.5 | 15 |
| v3 | pt 10 s | 1 | 108.2 | 108.8 | 135.8 | 109 | 90.2 | 5.8 | 16 |
| v3 | pt 10 s | 8 | 36.7 | 38.0 | 58.4 | 300 | 31.4 | 2.2 | 18 |
| v3 | en 25 s | 1 | 299.0 | 301.8 | 327.2 | 303 | 253.6 | 14.3 | 22 |
| v3 | en 25 s | 8 | 94.0 | 108.0 | 111.0 | 833 | 80.2 | 5.5 | 26 |

NEON only (`--no-sme`, what M1-M3 chips run), median ms:

| clip | threads | 110M | v3 |
|---|---:|---:|---:|
| en 5 s | 1 | 42.5 | 199.3 |
| en 5 s | 8 | 8.9 | 34.9 |
| pt 10 s | 1 | 82.8 | 387.1 |
| pt 10 s | 8 | 16.2 | 63.1 |
| en 25 s | 1 | 216.7 | 980.4 |
| en 25 s | 8 | 38.7 | 155.2 |

The transducer decoder is cheap: one single-row product per step, and the LSTM only after a token, so nearly all
the time is in the encoder. The 110M encoder at 8 threads is bound by synchronization more than arithmetic: its
matrices are small, and each block runs about 45 parallel jobs.

**Fidelity.** On 72 English dictations, the int8 110M output is identical to the float32 output on 51 clips, with
0.72% of characters different. The float32 output equals the transformers reference on every test clip.

## How close to the hardware

Raw int8 throughput measured on this machine with register-only microbenchmarks:

| Unit | 1 thread | all |
|---|---:|---:|
| NEON `sdot` | 0.26 T MAC/s | 1.79 T MAC/s (8 cores) |
| NEON `smmla` (i8mm) | 0.24 T MAC/s | 1.75 T MAC/s |
| SME2 `SMOPA` | 1.96 T MAC/s | ~4 T MAC/s (2 units, cache-hot); ~2.7 T MAC/s streaming weights from DRAM |

For a 10 s clip:

| | Floor | fstt |
|---|---:|---:|
| Encoder, 46 GMAC, SME2 + NEON | ~12-13 ms | ~19 ms (about 3 T MAC/s achieved in the GEMMs; the rest is norms, attention and activations) |
| Decoder, 35 tokens x 72 MB = 2.5 GB at 273 GB/s | ~9 ms | ~14.5 ms |
| NEON only, 1 thread | ~205 ms | 277 ms |
| NEON only, 8 threads | ~40 ms | 52 ms |

Beyond this, gains require doing less work. [ARCHITECTURE.md](ARCHITECTURE.md#limits-and-what-was-tried) lists what
was tried.

## After idle

The first transcription after about 1 s of idle runs about 15 ms slower (10 s clip, 8 threads). Every encoder op is
20-30% slower until the CPU clocks ramp up, which takes about 40 ms of sustained all-core load. Raising thread QoS,
warming only the SME units, and light periodic work (1-5 ms every 20-100 ms) did not help. A 40-80 ms
`fstt_warm()` restores warm latency.
