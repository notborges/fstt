#!/usr/bin/env python3
"""Custom vocabulary: speak sentences full of rare names with the macOS voice Samantha, transcribe them with and
without a vocabulary of those names, and check that the vocabulary finds more of them, that a replayed live dictation
gives the same text as one call, and that the reference clips in the model's languages do not change.
`make test-clips` downloads the clips.
usage: tests/vocab.py MODEL.fstt [threads]"""
import os, shutil, subprocess, sys, tempfile

SENTENCES = {
    "Please ask Siobhan and Niamh to review the Kubernetes manifests before Thursday.": ["Siobhan", "Niamh", "Kubernetes"],
    "We migrated the Postgres cluster to Hetzner and Grzegorz signed off on it.": ["Postgres", "Hetzner", "Grzegorz"],
    "The Supabase invoice went to Aoife, and Saoirse approved it.": ["Supabase", "Aoife", "Saoirse"],
    "Tell Xochitl that the Nginx config for Grafana is ready to deploy.": ["Xochitl", "Nginx", "Grafana"],
    "Run the Terraform plan, then ping Dhruv and Ngozi on Linear.": ["Terraform", "Dhruv", "Ngozi", "Linear"],
}
LANGUAGES = {"parakeet-110m": {"en"}, "parakeet-v3": {"de", "el", "en", "es", "fr", "it", "nl", "pl", "pt"}}

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model, threads = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "8"
name = os.path.basename(model).split(".")[0]
if "Samantha " not in subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout:
    print(f"{name}: vocabulary test skipped, the macOS voice Samantha is not installed")
    sys.exit(0)

tmp = tempfile.mkdtemp(prefix="fstt-vocab-")
clips = []
for i, text in enumerate(SENTENCES):
    clips.append(os.path.join(tmp, f"{i}.wav"))
    subprocess.run(["say", "-v", "Samantha", "-o", clips[-1], "--data-format=LEI16@16000", text], check=True, timeout=60)
vocab = os.path.join(tmp, "vocab.txt")
with open(vocab, "w") as f:
    f.write("\n".join(w for words in SENTENCES.values() for w in words) + "\n")
adir = os.path.join(root, "models/cohere-nano/tests/audio")
langs = LANGUAGES.get(name)
refs = [os.path.join(adir, c) for c in sorted(os.listdir(adir)) if not langs or c[:2] in langs]

def run(args, english=False):
    cmd = [os.path.join(root, "build/fstt"), "-m", model, "-t", threads]
    if english and "cohere" in name:
        cmd += ["--lang", "en"]
    return subprocess.run(cmd + args, capture_output=True, text=True).stdout.split("\n")[:-1]

def hits(texts):
    return sum(w in t for t, words in zip(texts, SENTENCES.values()) for w in words)

plain, boosted = run(clips, True), run(["--vocab", vocab] + clips, True)
live = [run(["--vocab", vocab, "--live", "1000", c], True)[0] for c in clips]
refs_plain, refs_vocab = run(refs), run(["--vocab", vocab] + refs)
shutil.rmtree(tmp)

total = sum(len(w) for w in SENTENCES.values())
ok = hits(boosted) > hits(plain) and live == boosted and refs_plain == refs_vocab
print(f"{name}: names found {hits(plain)}/{total} without the vocabulary, {hits(boosted)}/{total} with it; live "
      f"{'identical to' if live == boosted else 'DIFFERS from'} one call; reference clips "
      f"{'unchanged' if refs_plain == refs_vocab else 'CHANGED'}")
for p, b in zip(plain, boosted):
    if not ok and p != b:
        print(f"  without: {p}\n  with:    {b}")
sys.exit(0 if ok else 1)
