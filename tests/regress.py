#!/usr/bin/env python3
"""Run fstt on every reference clip in samples.json (both transcript modes) and compare with the reference
transcripts (NeMo, no dither). Prints exact matches and the character error rate against the reference.
usage: tests/regress.py MODEL.fstt [threads]"""
import json, os, subprocess, sys

def cer(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, threads = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "4"
tdir = os.path.join(root, "models/cohere-nano/tests")
samples = json.load(open(os.path.join(tdir, "samples.json")))["samples"]
tot = {"clean": [0, 0, 0, 0], "verbatim": [0, 0, 0, 0]}  # exact, n, edits, chars
for mode in ("clean", "verbatim"):
    for s in samples:
        ref = s["outputs"][mode].get("nemo_transcript") or s["outputs"][mode]["transcript"]
        out = subprocess.run([os.environ.get("FSTT_BIN", os.path.join(root, "build/fstt")), "-m", model, "-t", threads, "--lang", s["language"],
                              "--" + mode, os.path.join(tdir, s["audio"])], capture_output=True, text=True).stdout.strip()
        e = cer(out, ref)
        t = tot[mode]
        t[0] += out == ref; t[1] += 1; t[2] += e; t[3] += len(ref)
        if out != ref:
            print(f"  {mode:8s} {s['sample_id']}: {e} char edits\n    ref: {ref}\n    fstt: {out}")
for mode, (ex, n, e, c) in tot.items():
    print(f"{mode:8s}: {ex}/{n} exact, CER {100 * e / c:.2f}% vs reference")
