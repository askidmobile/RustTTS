#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
converter="$repo_dir/tools/silero/download_and_convert.py"

if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' \
        'Install uv to prepare the Silero ONNX bundle. Python and PyTorch are conversion-only dependencies.' \
        >&2
    exit 1
fi

exec uv run "$converter" "$@"
