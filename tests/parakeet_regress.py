#!/usr/bin/env python3
"""Run fstt on the clips in parakeet_ref.json and compare with the reference transcripts (transformers, float32).
Prints exact matches and the character error rate against the reference. `make test-clips` downloads the clips.
usage: tests/parakeet_regress.py MODEL.fstt parakeet-110m|parakeet-v3 [threads]"""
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
model, key, threads = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "4"
refs = json.load(open(os.path.join(root, "tests/parakeet_ref.json")))[key]
adir = os.path.join(root, "models/cohere-nano/tests/audio")
exact = edits = chars = 0
for clip, ref in refs.items():
    out = subprocess.run([os.path.join(root, "build/fstt"), "-m", model, "-t", threads, os.path.join(adir, clip)],
                         capture_output=True, text=True).stdout.strip()
    e = cer(out, ref)
    exact += out == ref; edits += e; chars += len(ref)
    if out != ref:
        print(f"  {clip}: {e} char edits\n    ref: {ref}\n    fstt: {out}")
print(f"{key}: {exact}/{len(refs)} exact, CER {100 * edits / chars:.2f}% vs reference")
