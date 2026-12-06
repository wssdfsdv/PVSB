#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python scripts/download_data.py "$@"
python scripts/prepare_data.py --input data/manifests/train --audio-root data/audio --mode pvsb --output data/pvsb.jsonl
