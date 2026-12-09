#!/bin/sh
# Download "S1-mini" by "Superwhisper" (transcript cleanup LLM, a Qwen3-0.6B derivative; Apache-2.0 with an attribution
# term, see LICENSE and NOTICE in the download) from Hugging Face at a pinned revision and verify every file.
#   scripts/download-s1-mini.sh [dest-dir]      (default models/s1-mini; ~1.5 GB)
# Then convert:  build/fstt-convert models/s1-mini models/s1-mini.q8.fstt
set -eu

REPO=superwhisper/s1-mini
REV=88f6b15896c73bbb13a3b596e0afe8ea0d5150b4
DEST=${1:-models/s1-mini}
BASE="https://huggingface.co/$REPO/resolve/$REV"

FILES="
69d2057077ab4dc738aaaab75d2a8ffa141e3a09fb9d956198cfce46f381131a model.safetensors
660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd config.json
6ca52b0bcb818c9e52db8ea18413494110c5f2def581b769f621dda951a7863b generation_config.json
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4 tokenizer.json
d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101 tokenizer_config.json
a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8 chat_template.jinja
f715982df6ce767ae64864d74b95644e5d658aab54717dbceeb252eb3cbcb421 LICENSE
4feae786f1766dc58e807bcae1e7bdd06bf3610a03a23d0621b6c6c4d05f2980 NOTICE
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
    if [ -n "$sha" ]; then fetch "$sha" "$path"; fi
done
echo "S1-mini by Superwhisper downloaded to $DEST"
