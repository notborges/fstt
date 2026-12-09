# Benchmarks

All numbers are from an Apple M4 Pro (10 performance + 4 efficiency cores, 48 GB) running the int8 model.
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
