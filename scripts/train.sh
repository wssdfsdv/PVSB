#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/training/plugin:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export AUDIO_PLACEHOLDER="<|audio_bos|><|AUDIO|><|audio_eos|>"
export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export MASTER_PORT="${MASTER_PORT:-29671}"
export DISABLE_VERSION_CHECK=1
CONFIG="${1:-configs/pvsb.yaml}"
llamafactory-cli train "$CONFIG" "${@:2}"
