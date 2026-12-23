#!/usr/bin/env python3
"""Split OpenFold3's per-ligand runtime into denoiser time and everything else, per step count.

    nix develop . --command uv run python analysis/step_cost.py --runs results/step_cost/tyk2

Reads the runs written by scorers/openfold3/time_steps.py (and pose_rmsd.csv from
analysis/pose_rmsd.py, if present). Writes results/step_cost.csv and results/step_cost_fit.csv.
"""
import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_runs(runs: pathlib.Path) -> pd.DataFrame:
    """One row per (steps, ligand): total runtime, denoiser time, processing order."""
    rows = []
    for run in sorted(runs.glob("steps*_seed*")):
        steps, seed = map(int, re.fullmatch(r"steps(\d+)_seed(\d+)", run.name).groups())
        calls = json.loads((run / "gpu_timing.json").read_text())["per_call_ms"]
        queries = list(json.loads((run / "queries_dedup.json").read_text())["queries"])
        if len(calls) != steps * len(queries):
            raise SystemExit(f"{run.name}: {len(calls)} denoiser calls, expected {steps} x {len(queries)}")
        for i, query in enumerate(queries):
            total = json.loads((run / query / f"seed_{seed}" / "timing.json").read_text())["runtime_s"]
            denoiser = sum(calls[i * steps:(i + 1) * steps]) / 1e3
            rows.append(dict(steps=steps, query=query, order=i, warm=i > 0, total_s=total,
                             denoiser_s=denoiser, other_s=total - denoiser))
    return pd.DataFrame(rows)


def add_pose(df: pd.DataFrame, pose_csv: pathlib.Path) -> pd.DataFrame:
    """Median ligand RMSD per (steps, query): against the 200-step pose, or 200-step sample to sample."""
    if not pose_csv.exists():
        return df.assign(pose_rmsd=np.nan, pose_kind="")
    pose = (pd.read_csv(pose_csv).groupby(["steps", "query", "kind"]).rmsd.median().reset_index()
            .rename(columns={"kind": "pose_kind", "rmsd": "pose_rmsd"}))
    return df.merge(pose, on=["steps", "query"], how="left")


def fit_cost(df: pd.DataFrame) -> pd.DataFrame:
    """total_s = fixed + per_step * steps, on the warm ligands."""
    warm = df[df.warm]
    design = np.column_stack([np.ones(len(warm)), warm.steps])
    (fixed, per_step), *_ = np.linalg.lstsq(design, warm.total_s.values, rcond=None)
    resid = warm.total_s.values - design @ [fixed, per_step]
    return pd.DataFrame([dict(fixed_s=fixed, per_step_ms=per_step * 1e3,
                              max_abs_residual_s=np.abs(resid).max(), n_points=len(warm))])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=pathlib.Path, help="directory written by time_steps.py")
    p.add_argument("--pose", type=pathlib.Path, default=None, help="default: <runs>/pose_rmsd.csv")
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "results")
    a = p.parse_args()

    df = load_runs(a.runs)
    if df.empty:
        raise SystemExit(f"no steps*_seed* runs found under {a.runs}")
    df = add_pose(df, a.pose or a.runs / "pose_rmsd.csv")
    fit = fit_cost(df)

    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "step_cost.csv", index=False)
    fit.to_csv(a.out / "step_cost_fit.csv", index=False)
    print(df[df.warm].groupby("steps")[["total_s", "denoiser_s", "other_s"]].median().round(2).to_string())
    print(f"\nruntime = {fit.fixed_s[0]:.2f} s + {fit.per_step_ms[0]:.1f} ms x steps "
          f"(max residual {fit.max_abs_residual_s[0]:.2f} s)\nwrote {a.out / 'step_cost.csv'}")


if __name__ == "__main__":
    main()
