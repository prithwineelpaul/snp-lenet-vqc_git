#!/usr/bin/env bash
# Pack every ckpt/ folder of a results directory into checkpoints.zip (paths kept
# relative), ready to attach to a GitHub Release. Usage:
#   bash scripts/pack_checkpoints.sh ./snp_vqc_results
# Restore with:  unzip checkpoints.zip -d results/
set -euo pipefail
SRC="${1:-./snp_vqc_results}"
OUT="$(pwd)/checkpoints.zip"
cd "$SRC"
find . -type d -name ckpt -print0 | xargs -0 zip -qr "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
