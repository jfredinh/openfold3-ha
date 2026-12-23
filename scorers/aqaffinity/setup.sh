#!/usr/bin/env bash
# Build the AQAffinity environment: openfold3 0.3.1 + the preview-1 weights.
#
#     nix develop . --command scorers/aqaffinity/setup.sh
#
# Run it from the repository root. It is idempotent.
#
set -euo pipefail
cd "$(dirname "$0")/../.."          # repository root
here="scorers/aqaffinity"
venv="$here/.venv"

if [ ! -d "$here/aq_repo" ]; then
    echo "==> fetching SandboxAQ/AQAffinity (gated; needs an accepted licence)"
    python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('SandboxAQ/AQAffinity', local_dir='$here/aq_repo')
print('downloaded to', p)
"
fi

# ------------------------------------------------------------- 2. the patches
"$here/patches/no-deepspeed-evo-attention.sh" "$here/aq_repo"

if [ ! -d "$venv" ]; then
    echo "==> creating $venv"
    uv venv "$venv" --python 3.12
fi
echo "==> installing the frozen environment"
uv pip install --python "$venv/bin/python" --torch-backend=cu128 \
    -r "$here/requirements.txt"
echo "==> installing openfold3 0.3.1 and aqaffinity (no deps)"
uv pip install --python "$venv/bin/python" --no-deps openfold3==0.3.1
uv pip install --python "$venv/bin/python" --no-deps -e "$here/aq_repo"

chmod +x "$here/shim-bin/kalign"

mkdir -p "$here/weights-p1"
if [ ! -f "$here/weights-p1/of3_ft3_v1.pt" ]; then
    echo "==> fetching the preview-1 checkpoint (2.3 GB)"
    aws s3 cp --no-sign-request \
        s3://openfold/openfold3_params/of3_ft3_v1.pt \
        "$here/weights-p1/of3_ft3_v1.pt"
fi

echo
echo "AQAffinity environment ready:"
"$venv/bin/python" -c "
import openfold3, aqaffinity, torch
print('  openfold3', openfold3.__version__ if hasattr(openfold3,'__version__') else '0.3.1')
print('  torch    ', torch.__version__)
print('  cuda     ', torch.cuda.is_available())
"
