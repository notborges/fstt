#!/bin/sh
# Download Cohere Transcribe 2 Nano (Apache-2.0) from Hugging Face at a pinned revision and verify every file.
#   scripts/download-cohere.sh [dest-dir] [--clips-only]
#     default models/cohere-nano; ~0.9 GB plus 15 MB of test clips. --clips-only fetches just the test clips.
# Then convert:  build/fstt-convert models/cohere-nano models/cohere-nano.q8.fstt
set -eu

REPO=CohereLabs/cohere-transcribe-2.0-nano
REV=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8   # main as of 2026-12-07
DEST=${1:-models/cohere-nano}
CLIPS_ONLY=${2:-}
BASE="https://huggingface.co/$REPO/resolve/$REV"

# sha256 and path of every file the converter and tests read
FILES="
4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14 model.safetensors
257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95 config.json
66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4 generation_config.json
c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773 processor_config.json
e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5 tokenizer.json
9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3 tokenizer_config.json
d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf special_tokens_map.json
d579d56fb44f8d6e8a2c2b7c4d7dc9f3908aaa51dc1a13ae18473ca28396a193 tests/samples.json
"

fetch() { # sha path
    out="$DEST/$2"
    if [ -f "$out" ] && [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$1" ]; then return; fi
    mkdir -p "$(dirname "$out")"
    echo "downloading $2"
    curl -fL --retry 3 --progress-bar -o "$out.part" "$BASE/$2"
    got=$(shasum -a 256 "$out.part" | cut -d' ' -f1)
    if [ "$got" != "$1" ]; then
        echo "checksum mismatch for $2: expected $1, got $got" >&2
        rm -f "$out.part"
        exit 1
    fi
    mv "$out.part" "$out"
}

echo "$FILES" | while read -r sha path; do
    if [ -z "$sha" ]; then continue; fi
    if [ "$CLIPS_ONLY" = "--clips-only" ] && [ "$path" != tests/samples.json ]; then continue; fi
    fetch "$sha" "$path"
done

# reference clips: paths and checksums come from the verified samples.json
python3 -c '
import json, sys
for s in json.load(open(sys.argv[1]))["samples"]:
    print(s["audio_sha256"], "tests/" + s["audio"])
' "$DEST/tests/samples.json" | while read -r sha path; do
    fetch "$sha" "$path"
done

echo "files verified in $DEST"
