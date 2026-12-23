# OpenFold3 step count and affinity readout

Ranking congeneric ligand series (tyk2, ptp1b, mcl1) with OpenFold3, Boltz-2 and
AQAffinity, and how many diffusion steps that needs.

## Main outcome

- **15 denoising steps reproduce the 200-step ranking** (agreement 0.83–0.99,
  ligand pose within 0.18–0.69 Å). At 10 steps it breaks. Boltz-2 is about 3×
  cheaper per ligand at 15 steps with unchanged accuracy.
- **The readout matters more than the step count.** Spearman against measured ΔG:

| scorer | steps | tyk2 | ptp1b | mcl1 |
| --- | --- | --- | --- | --- |
| OpenFold3 ipTM | 200 / 15 | +0.14 / +0.20 | +0.58 / +0.70 | +0.60 / +0.58 |
| Boltz-2 affinity | 200 / 15 | +0.77 / +0.76 | +0.74 / +0.74 | +0.91 / +0.91 |
| AQAffinity head | 200 / 15 | +0.27 / +0.37 | +0.78 / +0.83 | +0.74 / +0.75 |
| FEP+ (reference) | – | +0.93 | +0.88 | +0.67 |

In the Boltz-2 "15" arm only the structure steps are cut (affinity stays at
200); AQAffinity's cuts both.

Cost per ligand on one H100 is about 3.2 s fixed plus 39 ms per denoising step
(15 steps: 3.9 s, 200 steps: 11.0 s), so cutting steps helps up to about 3×
(`results/step_cost.png`). Every number is in a CSV under `results/`.

![OpenFold3 cost and pose against step count](results/step_cost.png)

## Layout

| path | what it does |
| --- | --- |
| `data_prep/download.py` | fetch the benchmark and OpenFold3 weights |
| `data_prep/prepare.py` | benchmark → one ligand series per target |
| `data_prep/msa.py` | build alignments shared by all models |
| `data_prep/show.py` | dataset table → `results/dataset.csv` |
| `scorers/openfold3/run.py` | run OpenFold3 at a given step count and seed; also writes `gpu_timing.json` |
| `scorers/openfold3/time_steps.py` | time a few ligands at several step counts |
| `scorers/boltz2/` | Boltz-2 runner, collection, throughput `benchmark.py` |
| `scorers/aqaffinity/` | AQAffinity setup, patch and runner |
| `analysis/step_metrics.py` | ranking agreement vs the 200-step reference, noise floor |
| `analysis/pose_rmsd.py` | ligand pose drift vs step count |
| `analysis/step_cost.py` | runtime split into denoiser and fixed cost → `results/step_cost.csv` |
| `analysis/matrix.py` | scorers × step counts → `results/matrix.csv` |
| `analysis/compare_scorers.py` | comparison against FEP+ → `results/rankers.csv` |
| `analysis/export_per_ligand.py`, `analysis/weight_memory.py` | per-ligand scores, memory split |
| `figures/` | plots from the tables above (`steps_vs_quality.py`, `step_cost.py`, `throughput.py`, `trajectory.py`, `schedule_compare.py`) |
| `tests/run_tests.py` | sanity checks, including that committed CSVs regenerate |

Each scorer needs its own environment; see [`scorers/README.md`](scorers/README.md).

## Running it

Requires nix and an NVIDIA GPU. Python runs through `uv`.

```bash
nix develop . --command uv sync

# data
nix develop . --command uv run python data_prep/download.py
nix develop . --command uv run python data_prep/prepare.py \
    --bench data/fep_benchmark --target tyk2 --out data/series/tyk2
nix develop . --command uv run python data_prep/show.py

# OpenFold3: one run per step count and seed
nix develop . --command uv run python scorers/openfold3/run.py \
    --queries data/msas/tyk2/query_msa.json --out results/tyk2 --steps 15 --seed 1

# other scorers
nix develop . --command scorers/boltz2/setup.sh
nix develop . --command scorers/aqaffinity/setup.sh

# time vs step count (3 ligands; one GPU)
CUDA_VISIBLE_DEVICES=0 nix develop . --command uv run python scorers/openfold3/time_steps.py \
    --queries data/msas/tyk2/query_msa.json --out results/step_cost/tyk2
nix develop . --command uv run python analysis/pose_rmsd.py --results results/step_cost/tyk2
nix develop . --command uv run python analysis/step_cost.py --runs results/step_cost/tyk2
nix develop . --command uv run python figures/step_cost.py

# analysis and figures
nix develop . --command uv run python analysis/step_metrics.py
nix develop . --command uv run python analysis/matrix.py
nix develop . --command uv run python figures/steps_vs_quality.py

# checks
nix develop . --command uv run python tests/run_tests.py
```

Prediction outputs are tens of GB and are not committed; the CSVs and figures
are. The analysis and figure scripts need no GPU, but most read the benchmark
series under `data/`, so run `data_prep/download.py` and `data_prep/prepare.py`
first. `tests/run_tests.py` needs that data too.
