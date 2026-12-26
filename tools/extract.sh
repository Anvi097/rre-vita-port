#!/bin/bash
# Extract main.dol, apploader and the disc file system from your GameCube dump.
# Usage: tools/extract.sh [path/to/disc.rvz]   (defaults to the only image in orig/GC/)
set -euo pipefail
cd "$(dirname "$0")/.."

DTK=tools/bin/dtk
DISC="${1:-}"
if [ -z "$DISC" ]; then
  shopt -s nullglob
  images=(orig/GC/*.rvz orig/GC/*.iso orig/GC/*.gcm orig/GC/*.ciso)
  if [ "${#images[@]}" -ne 1 ]; then
    echo "Expected exactly one disc image in orig/GC/, found ${#images[@]}" >&2
    exit 1
  fi
  DISC="${images[0]}"
fi

OUT=extracted/GC
mkdir -p "$OUT/sys" "$OUT/files"
echo "Extracting from: $DISC"
# dtk copies a folder's contents into the destination
"$DTK" vfs cp "$DISC:sys" "$OUT/sys/"
"$DTK" vfs cp "$DISC:files" "$OUT/files/"   # ~1.2 GB: the game's data, read by the DVD emulation
echo "Done: $OUT"
