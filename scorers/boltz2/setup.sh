#!/usr/bin/env bash
# Build the Boltz-2 environment.
#
#     nix develop . --command scorers/boltz2/setup.sh
#
# Run it from the repository root. It is idempotent.
#
set -euo pipefail
cd "$(dirname "$0")/../.."
venv="scorers/boltz2/.venv"

if [ ! -d "$venv" ]; then
    echo "==> creating $venv"
    uv venv "$venv" --python 3.12
fi

echo "==> installing boltz 2.2.1 + cuEquivariance"
uv pip install --python "$venv/bin/python" --torch-backend=cu128 \
    boltz==2.2.1 \
    'cuequivariance==0.14.1' \
    'cuequivariance-torch==0.14.1' \
    'cuequivariance-ops-cu12==0.14.1' \
    'cuequivariance-ops-torch-cu12==0.14.1'

echo
echo "Boltz-2 environment ready:"
"$venv/bin/python" -c "
import torch, cuequivariance_torch
print('  torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('  cuequivariance_torch ok')
"
echo
echo "Weights (5.2 GB) download on first predict, into --cache."
echo "The nix shell ships no CA bundle, so that download needs"
echo "  SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt"
echo "which scorers/boltz2/run.py sets for you."
