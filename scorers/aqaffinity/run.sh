#!/usr/bin/env bash
# Run AQAffinity over one or more targets, at one step count.
#
#     nix develop . --command scorers/aqaffinity/run.sh 0 steps200 tyk2 ptp1b mcl1
#     nix develop . --command scorers/aqaffinity/run.sh 1 steps15  tyk2 ptp1b mcl1
#
#     $1  GPU index
set -euo pipefail
cd "$(dirname "$0")/../.."
here="scorers/aqaffinity"

gpu="${1:?usage: run.sh <gpu> <config> <target>...}"
config="${2:?}"
shift 2
[ "$#" -gt 0 ] || { echo "no targets given" >&2; exit 1; }

head_ckpt="$PWD/$here/aq_repo/model_weights/model_weights_only.safetensors"
trunk_ckpt="$PWD/$here/weights-p1/of3_ft3_v1.pt"
yaml="$PWD/$here/configs/${config}.yaml"

for f in "$head_ckpt" "$trunk_ckpt" "$yaml"; do
    [ -f "$f" ] || { echo "missing: $f  (run setup.sh first)" >&2; exit 1; }
done

export PATH="$PWD/$here/shim-bin:$PATH"
export OPENFOLD_CACHE="$PWD/$here/of3cache-p1"
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16

mkdir -p "$here/runs" "$here/logs"
for t in "$@"; do
    out="$here/runs/${config}_${t}"
    echo "[aq] $t  config=$config  gpu=$gpu  -> $out"
    "$here/.venv/bin/aqaffinity" predict \
        --query_json "$here/queries/${t}.json" \
        --runner_yaml "$yaml" \
        --inference_ckpt_path "$trunk_ckpt" \
        --binding_affinity_ckpt_path "$head_ckpt" \
        --use_msa_server false \
        --num_diffusion_samples 5 \
        --output_dir "$out" \
        > "$here/logs/${config}_${t}.log" 2>&1
    rc=$?
    heads=$(find "$out" -name '*_binding_head.txt' 2>/dev/null | wc -l)
    echo "[aq] $t rc=$rc heads=$heads"
    if [ "$heads" -eq 0 ]; then
        echo "[aq] WARNING: no affinity values written -- check $here/logs/${config}_${t}.log" >&2
    fi
done
