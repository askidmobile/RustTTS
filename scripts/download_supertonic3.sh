#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
model_dir=${1:-"$repo_dir/models/supertonic-3"}
model_revision=3cadd1ee6394adea1bd021217a0e650ede09a323

mkdir -p -- "$(dirname -- "$model_dir")"

if command -v hf >/dev/null 2>&1; then
    hf download Supertone/supertonic-3 --revision "$model_revision" --local-dir "$model_dir"
elif command -v git-lfs >/dev/null 2>&1; then
    if [[ -e "$model_dir" ]]; then
        printf 'Target already exists and the hf CLI is unavailable: %s\n' "$model_dir" >&2
        exit 1
    fi
    git lfs install --skip-repo
    GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/Supertone/supertonic-3 "$model_dir"
    git -C "$model_dir" checkout "$model_revision"
    git -C "$model_dir" lfs pull
else
    printf '%s\n' 'Install the Hugging Face CLI (`hf`) or Git LFS before downloading Supertonic 3.' >&2
    exit 1
fi

required_files=(
    "LICENSE"
    "onnx/tts.json"
    "onnx/unicode_indexer.json"
    "onnx/duration_predictor.onnx"
    "onnx/text_encoder.onnx"
    "onnx/vector_estimator.onnx"
    "onnx/vocoder.onnx"
    "voice_styles/M1.json"
    "voice_styles/M2.json"
    "voice_styles/M3.json"
    "voice_styles/M4.json"
    "voice_styles/M5.json"
    "voice_styles/F1.json"
    "voice_styles/F2.json"
    "voice_styles/F3.json"
    "voice_styles/F4.json"
    "voice_styles/F5.json"
)

for relative_path in "${required_files[@]}"; do
    if [[ ! -f "$model_dir/$relative_path" ]]; then
        printf 'Downloaded bundle is missing %s\n' "$relative_path" >&2
        exit 1
    fi
done

printf 'Supertonic 3 assets are ready in %s\n' "$model_dir"
