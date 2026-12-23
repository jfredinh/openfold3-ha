# Scorers

Three ways to score a ligand, each in its own Python environment because their
dependencies conflict.

| scorer | what it is | environment |
| --- | --- | --- |
| OpenFold3 ipTM | the model's protein–ligand interface confidence | root `.venv` (openfold3 0.5.1) |
| Boltz-2 | separate model with an affinity module | `scorers/boltz2/.venv` (boltz 2.2.1) |
| AQAffinity | affinity head on OpenFold3 trunk representations | `scorers/aqaffinity/.venv` (openfold3 0.3.1) |

All three use the data and alignments from `data_prep/`.

## Setup

```bash
nix develop . --command scorers/boltz2/setup.sh
nix develop . --command scorers/aqaffinity/setup.sh   # needs an accepted HF licence
```

## Boltz-2

```bash
V=scorers/boltz2/.venv/bin/python
nix develop . --command $V scorers/boltz2/build_msa.py
nix develop . --command $V scorers/boltz2/prepare_yaml.py
# arms are name:sampling_steps:sampling_steps_affinity
nix develop . --command $V scorers/boltz2/run_all_arms.py --gpu 0 --arms \
    base:200:200 struct15:15:200 affinity15:200:15 both10:10:10
nix develop . --command $V scorers/boltz2/collect.py     # -> results/boltz2/scores.csv
nix develop . --command $V scorers/boltz2/stability.py
```

`benchmark.py` keeps one model resident and measures cost per ligand.

## AQAffinity

```bash
for t in tyk2 ptp1b mcl1; do
  nix develop . --command uv run python scorers/aqaffinity/prepare_queries.py \
      --queries data/msas/$t/query_msa.json --out scorers/aqaffinity/queries/$t.json
done
nix develop . --command scorers/aqaffinity/run.sh 0 steps200 tyk2 ptp1b mcl1
nix develop . --command scorers/aqaffinity/run.sh 1 steps15  tyk2 ptp1b mcl1
nix develop . --command uv run python scorers/aqaffinity/collect_affinity.py
```

The source patch in `scorers/aqaffinity/patches/` and the kalign shim in
`scorers/aqaffinity/shim-bin/` are set up by `setup.sh` and `run.sh`.

## After running

`analysis/matrix.py` reads the committed `results/per_ligand.csv` and
`results/aqaffinity/affinity.csv`, not the prediction directories. Refresh them
with `analysis/export_per_ligand.py` and `scorers/aqaffinity/collect_affinity.py`.
