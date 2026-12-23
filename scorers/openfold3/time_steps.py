#!/usr/bin/env python3
"""Time OpenFold3 on a few ligands at several step counts (one process per step count).

    CUDA_VISIBLE_DEVICES=3 nix develop . --command uv run python scorers/openfold3/time_steps.py \
        --queries data/msas/tyk2/query_msa.json --out results/step_cost/tyk2

The first ligand of every process pays one-off warm-up, so the analysis treats it separately.
"""
import argparse
import json
import pathlib
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queries", required=True, type=pathlib.Path, help="query json with MSAs attached")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--steps", nargs="+", type=int, default=[10, 15, 25, 50, 100, 200])
    p.add_argument("--ligands", type=int, default=3, help="use the first N queries")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    payload = json.loads(a.queries.read_text())
    payload["queries"] = dict(list(payload["queries"].items())[:a.ligands])
    a.out.mkdir(parents=True, exist_ok=True)
    subset = a.out / "queries.json"
    subset.write_text(json.dumps(payload, indent=2))

    run = pathlib.Path(__file__).with_name("run.py")
    for steps in a.steps:
        subprocess.run([sys.executable, str(run), "--queries", str(subset), "--out", str(a.out),
                        "--steps", str(steps), "--seed", str(a.seed)], check=True)


if __name__ == "__main__":
    main()
