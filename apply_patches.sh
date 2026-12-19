#!/usr/bin/env bash
# Install the GALA-8 patch set in vLLM v0.35.0, or restore the original files.
set -euo pipefail
if [[ ${1:-} == rtx5090 ]]; then shift; fi
action=${1:-install}
if [[ $# -gt 1 || ( $action != install && $action != --restore ) ]]; then
  echo "Usage: bash apply_patches.sh [rtx5090] [install|--restore]" >&2
  exit 2
fi
src="$(cd "$(dirname "$0")" && pwd)/patches/rtx5090"
root=${VLLM_ROOT:-$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent)')}
backup="$root/.backup_gala8_rtx5090"
files=(
  models/inkling2/configs.py
  models/inkling2/speculator_config.py
  models/inkling2/nvidia/model.py
  models/inkling2/nvidia/attention.py
  models/inkling2/nvidia/dspark.py
  models/inkling2/nvidia/ops/attention_sm90.py
  models/inkling/nvidia/sconv_swa_attn.py
  models/inkling2/nvidia/ops/mla_int4_sm120.py
)
if [[ "$action" == --restore ]]; then
  [[ -f "$backup/complete" ]] || { echo "No complete backup in $backup" >&2; exit 1; }
  for rel in "${files[@]}"; do
    if [[ -f "$backup/$rel" ]]; then
      cp -a "$backup/$rel" "$root/$rel"
    elif [[ "$rel" == */mla_int4_sm120.py ]]; then
      rm -f "$root/$rel"
    else
      echo "Missing backup for $rel" >&2
      exit 1
    fi
  done
  echo "Restored vLLM sources from $backup"
  exit 0
fi
if [[ ! -f "$backup/complete" ]]; then
  for rel in "${files[@]}"; do
    if [[ "$rel" == */mla_int4_sm120.py && ! -f "$root/$rel" ]]; then continue; fi
    mkdir -p "$backup/$(dirname "$rel")"
    cp -a "$root/$rel" "$backup/$rel"
  done
  touch "$backup/complete"
fi
for rel in "${files[@]}"; do
  cp "$src/${rel##*/}" "$root/$rel"
done
python3 -m py_compile "${files[@]/#/$root/}"
echo "Installed and compiled ${#files[@]} GALA-8 patches in $root"
