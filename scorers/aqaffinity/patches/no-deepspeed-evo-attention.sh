#!/usr/bin/env bash
# AQAffinity's binding head asks for DeepSpeed Evo Attention at two call sites in
# modules/model/runner.py, and neither is configurable:
#
#     out_1 = self.model_1(..., use_deepspeed_evo_attention=True, ...)
#     out_2 = self.model_2(..., use_deepspeed_evo_attention=True, ...)
#
set -euo pipefail

repo="${1:?usage: $0 <aq_repo>}"
file="$repo/src/aqaffinity/modules/model/runner.py"
[ -f "$file" ] || { echo "no such file: $file" >&2; exit 1; }

before=$(grep -c 'use_deepspeed_evo_attention=True' "$file" || true)
if [ "$before" -eq 0 ]; then
    if grep -q 'use_deepspeed_evo_attention=False' "$file"; then
        echo "already patched: $file"; exit 0
    fi
    echo "neither True nor False found -- upstream changed, re-read the file" >&2
    exit 1
fi
if [ "$before" -ne 2 ]; then
    echo "expected 2 call sites, found $before -- re-read before patching" >&2
    exit 1
fi

sed -i 's/use_deepspeed_evo_attention=True/use_deepspeed_evo_attention=False/g' "$file"
after=$(grep -c 'use_deepspeed_evo_attention=False' "$file")
echo "patched $file: $before -> False ($after sites now False)"
