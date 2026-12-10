#!/usr/bin/env python3
"""Join the 28 reference clips into one 8-minute recording, transcribe it in one call and as a replayed live
dictation, and check that both give the same text. `make test-clips` downloads the clips.
usage: tests/long_audio.py MODEL.fstt [threads]"""
import os, subprocess, sys, tempfile, wave

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, threads = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "8"
adir = os.path.join(root, "models/cohere-nano/tests/audio")
path = os.path.join(tempfile.mkdtemp(prefix="fstt-long-"), "long.wav")
with wave.open(path, "wb") as w:
    for i, name in enumerate(sorted(os.listdir(adir))):
        with wave.open(os.path.join(adir, name)) as r:
            if i == 0:
                w.setparams(r.getparams())
            w.writeframes(r.readframes(r.getnframes()))
    seconds = w.getnframes() / 16000
cmd = [os.path.join(root, "build/fstt"), "-m", model, "-t", threads]
one = subprocess.run(cmd + [path], capture_output=True, text=True)
live = subprocess.run(cmd + ["--live", "5000", path], capture_output=True, text=True)
os.remove(path)
same = one.stdout == live.stdout and one.stdout.strip() != ""
print(f"{os.path.basename(model)}: {seconds:.0f} s, live final text {'identical to' if same else 'DIFFERS from'} one call "
      f"({len(one.stdout.split())} words); {live.stderr.strip().splitlines()[-1].split(': ', 1)[-1]}")
sys.exit(0 if same else 1)
