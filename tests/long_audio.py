#!/usr/bin/env python3
"""Join the 28 reference clips into one 8-minute recording with 40 s of digital silence in the middle, transcribe it
in one call and as a replayed live dictation, and check that both give the same text and that silence alone gives
none. `make test-clips` downloads the clips.
usage: tests/long_audio.py MODEL.fstt [threads]"""
import os, subprocess, sys, tempfile, wave

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, threads = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "8"
adir = os.path.join(root, "models/cohere-nano/tests/audio")
tmp = tempfile.mkdtemp(prefix="fstt-long-")
path, quiet = os.path.join(tmp, "long.wav"), os.path.join(tmp, "silence.wav")
silence = b"\0\0" * 16000 * 40
clips = sorted(os.listdir(adir))
with wave.open(path, "wb") as w:
    for i, name in enumerate(clips):
        with wave.open(os.path.join(adir, name)) as r:
            if i == 0:
                w.setparams(r.getparams())
            w.writeframes(r.readframes(r.getnframes()))
        if i == len(clips) // 2:
            w.writeframes(silence)
    seconds = w.getnframes() / 16000
    params = w.getparams()
with wave.open(quiet, "wb") as w:
    w.setparams(params)
    w.writeframes(silence)
cmd = [os.path.join(root, "build/fstt"), "-m", model, "-t", threads]
one = subprocess.run(cmd + [path], capture_output=True, text=True)
live = subprocess.run(cmd + ["--live", "5000", path], capture_output=True, text=True)
none = subprocess.run(cmd + [quiet], capture_output=True, text=True).stdout.strip()
os.remove(path)
os.remove(quiet)
os.rmdir(tmp)
same = one.stdout == live.stdout and one.stdout.strip() != ""
print(f"{os.path.basename(model)}: {seconds:.0f} s, live final text {'identical to' if same else 'DIFFERS from'} one call "
      f"({len(one.stdout.split())} words); {live.stderr.strip().splitlines()[-1].split(': ', 1)[-1]}")
if none:
    print(f"  40 s of silence gave text: {none[:200]}")
sys.exit(0 if same and not none else 1)
