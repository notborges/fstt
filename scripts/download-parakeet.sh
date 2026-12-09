#!/bin/sh
# Download an NVIDIA Parakeet TDT checkpoint (CC-BY-4.0) from Hugging Face at a pinned revision and verify it.
#   scripts/download-parakeet.sh 110m [dest-dir]   English, 459 MB   (default models/parakeet-110m)
#   scripts/download-parakeet.sh v3 [dest-dir]     25 European languages, 2.5 GB   (default models/parakeet-v3)
# Then convert:  build/fstt-convert models/parakeet-110m/parakeet-tdt_ctc-110m.nemo models/parakeet-110m.q8.fstt
set -eu

case "${1:-}" in
110m)
    REPO=nvidia/parakeet-tdt_ctc-110m
    REV=431a349f3051ab85c22b9b7a2741b5fe77065665 # main as of 2026-12-09
    FILE=parakeet-tdt_ctc-110m.nemo
    SHA=1e6b5c3bcaa390b479bd8112512ede515d2ef5b61495568f2c266d6d5e680c3a
    ;;
v3)
    REPO=nvidia/parakeet-tdt-0.6b-v3
    REV=541d1f99c6b0c3cd0b11a95167540bb8edefd82b # main as of 2026-12-09
    FILE=parakeet-tdt-0.6b-v3.nemo
    SHA=3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d
    ;;
*)
    echo "usage: $0 110m|v3 [dest-dir]" >&2
    exit 1
    ;;
esac
DEST=${2:-models/parakeet-$1}
out="$DEST/$FILE"

if [ -f "$out" ] && [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$SHA" ]; then
    echo "$out already verified"
    exit 0
fi
mkdir -p "$DEST"
echo "downloading $REPO/$FILE"
curl -fL --retry 3 --progress-bar -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$FILE"
got=$(shasum -a 256 "$out.part" | cut -d' ' -f1)
if [ "$got" != "$SHA" ]; then
    echo "checksum mismatch for $FILE: expected $SHA, got $got" >&2
    rm -f "$out.part"
    exit 1
fi
mv "$out.part" "$out"
echo "verified $out"
