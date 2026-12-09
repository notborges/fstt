#!/usr/bin/env python3
"""LLM regression: tokenizer ids vs the Hugging Face tokenizer, and S1-mini cleanup outputs vs a float32 reference,
at 1 and 8 threads, with and without draft verification (which must not change the output).
   FSTT_LLM_BIN=build/fstt-llm FSTT_LLM_MODEL=models/s1-mini.q8.fstt python3 tests/llm_regress.py"""
import json, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
binp = os.environ.get("FSTT_LLM_BIN", "build/fstt-llm")
model = os.environ.get("FSTT_LLM_MODEL", "models/s1-mini.q8.fstt")
fails = 0

toks = json.load(open(os.path.join(here, "llm_tokenizer.json")))
ok = 0
for t in toks:
    out = subprocess.run([binp, "-m", model, "--tokenize", t["text"]], capture_output=True, text=True, check=True).stdout
    got = [int(x) for x in out.split()]
    if got == t["ids"]: ok += 1
    else: print(f"tokenizer mismatch: {t['text']!r}\n  want {t['ids']}\n  got  {got}")
print(f"tokenizer: {ok}/{len(toks)} match the Hugging Face tokenizer")
fails += len(toks) - ok

cases = json.load(open(os.path.join(here, "llm_cases.json")))["cases"]
inp = "".join(c["input"] + "\n" for c in cases)
outs = {}
for threads in (1, 8):
    for draft in (0, 8):
        r = subprocess.run([binp, "-m", model, "-t", str(threads), "--draft", str(draft)], input=inp, capture_output=True,
                           text=True, check=True)
        outs[(threads, draft)] = r.stdout.splitlines()
base = outs[(1, 0)]
same = all(o == base for o in outs.values())
match = sum(a == c["output"] for a, c in zip(base, cases))
for a, c in zip(base, cases):
    if a != c["output"]: print(f"differs from reference:\n  in:   {c['input']}\n  ref:  {c['output']}\n  got:  {a}")
print(f"cleanup: {match}/{len(cases)} identical to the float32 reference; "
      f"{'identical' if same else 'DIFFERENT'} across threads and draft settings")
fails += (not same)
sys.exit(1 if fails else 0)
