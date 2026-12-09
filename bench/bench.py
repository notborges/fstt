#!/usr/bin/env python3
"""Benchmark matrix for fstt: clip lengths x thread counts, warm and after-idle latency, CPU time, peak memory.

  python3 bench/bench.py [model.fstt] [--threads 1,2,4,8] [--runs 15] [--idle-ms 1000] [--quick] [--save]

Clips: 2 s and 5 s cuts plus the full 10 s and 25 s test clips (English and Portuguese).
Columns:
  best / median / p90   warm latency of one transcription (engine loaded, back-to-back runs)
  idle                  median latency when each run follows MS of idle (threads asleep, caches cold),
                        closest to pressing the dictation key after a pause
  cpu                   CPU time per transcription summed over threads (energy proxy; spinning counts)
  enc / dec             stage minimums in ms
  first                 first transcription in a fresh process (page faults on the mapped weights)
  peak MiB              peak memory footprint of the process (/usr/bin/time -l), weights are mapped clean
--save writes bench/results/<date>-<commit>.json and .md.
"""
import json, os, re, subprocess, sys, tempfile, time, wave

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
audio = os.path.join(root, "models/cohere-nano/tests/audio")
args = sys.argv[1:]

def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default

threads = [int(t) for t in opt("--threads", "1,2,4,8").split(",")]
runs = int(opt("--runs", "15"))
idle_ms = int(opt("--idle-ms", "1000"))
quick = "--quick" in args
save = "--save" in args
args = [a for a in args if a not in ("--quick", "--save")]
model = args[0] if args else os.path.join(root, "models/cohere-nano.q8.fstt")
binary = os.environ.get("FSTT_BIN", os.path.join(root, "build/fstt"))

def cut(src, seconds, dst):
    with wave.open(src) as r:
        params = r.getparams(); frames = r.readframes(int(seconds * r.getframerate()))
    with wave.open(dst, "wb") as w:
        w.setparams(params); w.writeframes(frames)
    return dst

tmp = tempfile.mkdtemp(prefix="fstt-bench-")
en10 = os.path.join(audio, "en_us-1671__row_000110.wav")
clips = [("en 2s", cut(en10, 2.0, os.path.join(tmp, "en2.wav")), "en"),
         ("en 5s", cut(en10, 5.0, os.path.join(tmp, "en5.wav")), "en"),
         ("en 10s", en10, "en"),
         ("pt 10s", os.path.join(audio, "pt_br-1797__row_000323.wav"), "pt"),
         ("en 25s", os.path.join(audio, "en_us-1852__row_000300.wav"), "en"),
         ("pt 25s", os.path.join(audio, "pt_br-1829__row_000739.wav"), "pt")]
if quick:
    clips = [c for c in clips if c[0] in ("en 5s", "pt 10s", "en 25s")]

def run(clip, lang, t, n, idle=0):
    cmd = ["/usr/bin/time", "-l", binary, "-m", model, "-t", str(t), "--lang", lang, "--bench", str(n)]
    if idle: cmd += ["--idle", str(idle)]
    p = subprocess.run(cmd + [clip], capture_output=True, text=True)
    err = p.stderr
    j = json.loads(re.search(r"benchjson (\{.*\})", err).group(1))
    j["first_ms"] = float(re.search(r"s audio, ([0-9.]+) ms", err).group(1))
    m = re.search(r"(\d+)\s+peak memory footprint", err)
    j["peak_mib"] = int(m.group(1)) / 1048576 if m else None
    m = re.search(r"(\d+)\s+maximum resident set size", err)
    j["rss_mib"] = int(m.group(1)) / 1048576 if m else None
    j["text"] = p.stdout.strip()
    return j

sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
print(f"fstt bench: {chip}, commit {sha}, model {os.path.basename(model)}, {runs} warm runs, idle {idle_ms} ms\n")
hdr = "| clip | thr | best | median | p90 | idle | cpu/run | enc | dec | first | peak MiB |"
print(hdr); print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
rows = []
for name, path, lang in clips:
    for t in threads:
        w = run(path, lang, t, runs)
        i = run(path, lang, t, max(3, runs // 3), idle_ms) if idle_ms else None
        r = dict(clip=name, threads=t, warm=w, idle=i)
        rows.append(r)
        print(f"| {name} | {t} | {w['best_ms']:.1f} | {w['median_ms']:.1f} | {w['p90_ms']:.1f} | "
              f"{i['median_ms'] if i else float('nan'):.1f} | {w['cpu_ms']:.0f} | {w['enc_ms']:.1f} | {w['dec_ms']:.1f} | "
              f"{w['first_ms']:.1f} | {w['peak_mib'] or 0:.0f} |", flush=True)

if save:
    out = os.path.join(root, "bench/results")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, time.strftime("%Y%m%d-%H%M%S") + "-" + sha)
    json.dump(dict(chip=chip, commit=sha, model=model, runs=runs, idle_ms=idle_ms, rows=rows), open(stem + ".json", "w"), indent=1)
    print(f"\nsaved {stem}.json")
