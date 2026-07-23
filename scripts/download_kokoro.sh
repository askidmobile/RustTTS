#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
model_dir=${1:-"$repo_dir/models/kokoro"}
release_base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0

model_name=kokoro-v1.0.int8.onnx
model_sha256=6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb
voices_name=voices-v1.0.bin
voices_sha256=bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d

if ! command -v curl >/dev/null 2>&1; then
    printf '%s\n' 'Install curl before downloading Kokoro assets.' >&2
    exit 1
fi

checksum() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        printf '%s\n' 'Install shasum or sha256sum to verify Kokoro assets.' >&2
        exit 1
    fi
}

download_asset() {
    local name=$1
    local expected_sha256=$2
    local destination="$model_dir/$name"

    if [[ -f "$destination" ]] && [[ "$(checksum "$destination")" == "$expected_sha256" ]]; then
        printf 'Using verified asset %s\n' "$destination"
        return
    fi

    local temporary_file="$download_tmp_dir/$name"
    printf 'Downloading %s\n' "$name"
    curl --fail --location --retry 3 --output "$temporary_file" "$release_base/$name"

    local actual_sha256
    actual_sha256=$(checksum "$temporary_file")
    if [[ "$actual_sha256" != "$expected_sha256" ]]; then
        printf 'Checksum mismatch for %s: expected %s, got %s\n' \
            "$name" "$expected_sha256" "$actual_sha256" >&2
        exit 1
    fi

    mv -f -- "$temporary_file" "$destination"
}

mkdir -p -- "$model_dir"
download_tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/rusttts-kokoro.XXXXXX")
trap 'rm -rf -- "$download_tmp_dir"' EXIT

download_asset "$model_name" "$model_sha256"
download_asset "$voices_name" "$voices_sha256"

printf 'Kokoro v1.0 INT8 assets are ready in %s\n' "$model_dir"
