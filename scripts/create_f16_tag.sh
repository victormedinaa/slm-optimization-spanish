#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "usage: $0 <hf-repo> <revision> <gguf-file> <sha256> <ollama-tag>" >&2
  echo "example: $0 Qwen/Qwen2.5-0.5B-Instruct-GGUF 9217f5db79a29953eb74d5343926648285ec7e67 \\" >&2
  echo "  qwen2.5-0.5b-instruct-fp16.gguf 8e0ae260...cf3fc slm-es/qwen2.5-0.5b-instruct:f16" >&2
  exit 2
fi

repo="$1"
revision="$2"
file="$3"
sha256="$4"
tag="$5"
models_dir="${MODELS_DIR:-data/models}"
template_tag="hf.co/${repo}:Q8_0"
target="${models_dir}/${file}"

mkdir -p "${models_dir}"
if [[ ! -f "${target}" ]]; then
  curl --fail --location --output "${target}.part" \
    "https://huggingface.co/${repo}/resolve/${revision}/${file}"
  echo "${sha256}  ${target}.part" | sha256sum --check --strict -
  mv "${target}.part" "${target}"
fi
echo "${sha256}  ${target}" | sha256sum --check --strict -

ollama pull "${template_tag}"
modelfile="${models_dir}/${file%.gguf}.Modelfile"
ollama show --modelfile "${template_tag}" \
  | sed "s|^FROM .*|FROM $(realpath "${target}")|" > "${modelfile}"
ollama create "${tag}" --file "${modelfile}"
