#!/usr/bin/env python3
"""Turn the runs into one table and one figure.

    nix develop . --command uv run python analysis/step_metrics.py --results results --series data/series"""

import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REFERENCE_STEPS = 200
SCORE = "chain_pair_iptm"


def load_runs(results, target):
    """One row per (steps, seed, ligand): the top sample's score and runtime."""
    rows = []
    for run in sorted((results / target).glob("steps*_seed*")):
        m = re.fullmatch(r"steps(\d+)_seed(\d+)", run.name)
        if not m:
            continue
        for seed_dir in sorted(d for d in run.rglob("seed_*") if d.is_dir()):
            samples = []
            for conf in seed_dir.glob("*_confidences_aggregated.json"):
                d = json.loads(conf.read_text())
                pair = d[SCORE]
                samples.append((d["sample_ranking_score"],
                                max(pair.values()) if isinstance(pair, dict) else pair))
            if not samples:
                continue
            timing = seed_dir / "timing.json"
            rows.append(dict(
                steps=int(m[1]), seed=int(m[2]),
                ligand=seed_dir.parent.name.partition("__")[2],
                score=max(samples)[1],
                runtime_s=json.loads(timing.read_text())["runtime_s"]
                if timing.exists() else np.nan,
            ))
    return pd.DataFrame(rows)


def reference_ranking(runs, steps, seed):
    """The 200-step score per ligand, averaged over the three seeds."""
    ref = runs[runs.steps == REFERENCE_STEPS]
    if steps == REFERENCE_STEPS:
        ref = ref[ref.seed != seed]
    return ref.groupby("ligand").score.mean()


def experimental_dg(series_dir, target):
    """ligand id -> measured dG, keyed the way query names were sanitised."""
    lig = pd.read_csv(series_dir / target / "ligands.csv").dropna(subset=["exp_dg"])
    lig = lig.drop_duplicates("smiles")
    lig["ligand"] = lig.ligand_id.astype(str).str.replace(r"[^A-Za-z0-9_.-]", "_",
                                                          regex=True)
    return lig.set_index("ligand").exp_dg


def fep_baseline(series_dir, target):
    """Spearman of the benchmark's own FEP+ predictions against experiment."""
    path = series_dir / target / "fep_reference.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path).dropna(subset=["Exp. dG (kcal/mol)", "Pred. dG (kcal/mol)"])
    return len(d), spearmanr(d["Pred. dG (kcal/mol)"],
                             d["Exp. dG (kcal/mol)"]).statistic


def summarise(results, series_dir, target):
    """One row per step count: does the ranking survive, is it still right, did the ligand move, and what did it cost."""
    runs = load_runs(results, target)
    if runs.empty:
        return None
    exp_dg = experimental_dg(series_dir, target)

    per_seed = []
    for (steps, seed), g in runs.groupby(["steps", "seed"]):
        reference = reference_ranking(runs, steps, seed)
        both = g.set_index("ligand").join(reference.rename("ref"), how="inner")
        measured = g.set_index("ligand").join(-exp_dg.rename("neg_dg"), how="inner")
        per_seed.append(dict(
            steps=steps, seed=seed,
            n_ligands=len(measured),
            rank_stability=spearmanr(both.score, both.ref).statistic,
            exp_spearman=spearmanr(measured.score, measured.neg_dg).statistic,
            # MEDIAN, not mean. The first ligand in a process pays CUDA
            # context setup, kernel autotuning and allocator warmup: on tyk2 at
            # 200 steps it took 36.05 s where the other fifteen took 10.02-10.24
            # and agreed to within 2%. A mean charges a sixteenth of that spike
            # to every ligand -- 11.73 s against a true 10.09 -- and the
            # inflation is worse for SHORT series, so it silently flattered
            # mcl1 (42 ligands) over tyk2 (16). That is the same error as
            # charging a checkpoint load to every arm, hidden inside an average.
            seconds_per_ligand=g.runtime_s.median(),
        ))
    per_seed = pd.DataFrame(per_seed)

    out = per_seed.groupby("steps").agg(
        n_ligands=("n_ligands", "max"), n_seeds=("seed", "nunique"),
        rank_stability=("rank_stability", "mean"),
        rank_stability_sd=("rank_stability", "std"),
        exp_spearman=("exp_spearman", "mean"),
        exp_spearman_sd=("exp_spearman", "std"),
        seconds_per_ligand=("seconds_per_ligand", "mean"),
    ).reset_index()
    out.insert(0, "target", target)
    out["speedup"] = (out.loc[out.steps == REFERENCE_STEPS,
                              "seconds_per_ligand"].iloc[0]
                      / out.seconds_per_ligand)

    pose = results / target / "pose_rmsd.csv"
    if pose.exists():
        med = pd.read_csv(pose).groupby("steps").rmsd.median()
        out["ligand_rmsd"] = out.steps.map(med)
    return out


def figure(summary, path):
    """The three metrics against step count, one panel each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    for i, (target, g) in enumerate(summary.groupby("target")):
        g = g.sort_values("steps")
        c = palette[i % len(palette)]

        floor = g.loc[g.steps == REFERENCE_STEPS, "rank_stability"].iloc[0]
        axes[0].errorbar(g.steps, g.rank_stability, yerr=g.rank_stability_sd,
                         fmt="o-", capsize=3, color=c, label=target)
        axes[0].axhline(floor, ls=":", color=c)

        if "ligand_rmsd" in g and g.ligand_rmsd.notna().any():
            axes[1].plot(g.steps, g.ligand_rmsd, "o-", color=c, label=target)
            axes[1].axhline(g.loc[g.steps == REFERENCE_STEPS,
                                  "ligand_rmsd"].iloc[0], ls=":", color=c)
        axes[2].plot(g.steps, g.seconds_per_ligand, "o-", color=c, label=target)

    axes[0].plot([], [], ls=":", color="gray",
                 label="that target's own seed-to-seed floor")
    axes[1].plot([], [], ls=":", color="gray",
                 label="that target's own sample-to-sample floor")

    axes[0].set_ylabel("Spearman vs the 200-step ranking")
    axes[0].set_title("Does the ranking survive?")
    axes[1].set_ylabel("median ligand RMSD vs the 200-step pose ($\\AA$)")
    axes[1].set_title("Does the ligand move?")
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].set_ylabel("seconds per ligand")
    axes[2].set_title("What does it cost?")
    for i, ax in enumerate(axes):
        ax.set_xscale("log")
        ax.set_xticks([10, 15, 25, 50, 100, 200])
        ax.set_xticklabels(["10", "15", "25", "50", "100", "200"])
        ax.set_xlabel("denoising steps")
        if i < 2:  # mark where it falls apart
            ax.axvspan(9, 12.5, color="red", alpha=0.08)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def guard_overwrite(out: pathlib.Path, fresh: pd.DataFrame, force: bool) -> None:
    """Refuse to replace summary.csv with a version covering fewer arms."""
    if force or not out.exists():
        return
    have = pd.read_csv(out)
    key = ["target", "steps"]
    if not set(key).issubset(have.columns):
        return
    old_arms = set(map(tuple, have[key].values))
    new_arms = set(map(tuple, fresh[key].values))
    lost = sorted(old_arms - new_arms)
    if not lost:
        return
    listed = ", ".join(f"{t}@{int(st)}" for t, st in lost)
    raise SystemExit(
        f"refusing to overwrite {out}\n"
        f"  it currently covers {len(old_arms)} arms; this run produced "
        f"{len(new_arms)}\n"
        f"  {len(lost)} would be LOST: {listed}\n"
        f"  Those are archival measurements whose raw run directories were\n"
        f"  pruned (tens of GB, never committed). Only the 200- and 15-step\n"
        f"  runs regenerate. Overwriting would also rewrite\n"
        f"  steps_vs_quality.png / _all.png from the reduced table.\n"
        f"  Pass --force only if you have actually re-run the pruned arms.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results", type=pathlib.Path)
    p.add_argument("--series", default="data/series", type=pathlib.Path)
    p.add_argument("--force", action="store_true",
                   help="overwrite summary.csv even if that would DROP arms "
                        "it currently holds; see guard_overwrite()")
    a = p.parse_args()

    targets = sorted(d.name for d in a.results.iterdir()
                     if d.is_dir() and any(d.glob("steps*_seed*")))
    summary = pd.concat([summarise(a.results, a.series, t) for t in targets],
                        ignore_index=True)
    summary = summary.sort_values(["target", "steps"], ascending=[True, False])

    out = a.results / "summary.csv"
    guard_overwrite(out, summary, a.force)
    summary.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out}")

    for target in targets:
        fep = fep_baseline(a.series, target)
        if fep:
            print(f"FEP+ baseline, {target}: Spearman {fep[1]:.3f} "
                  f"vs experiment on {fep[0]} ligands")

    figure(summary, a.results / "steps_vs_quality.png")


if __name__ == "__main__":
    main()
