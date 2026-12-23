#!/usr/bin/env python3
"""Step count vs quality, for all three scorers on one axis.

    nix develop . --command uv run python figures/steps_vs_quality.py"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SERIES = ROOT / "data" / "series"
TARGETS = ["tyk2", "ptp1b", "mcl1"]

STYLE = {
    "OpenFold3 ipTM": dict(color="#2a78d6", marker="o"),
    "Boltz-2 affinity": dict(color="#eb6834", marker="s"),
    "AQAffinity head": dict(color="#7a4fb6", marker="^"),
}


def experimental(target):
    lig = pd.read_csv(SERIES / target / "ligands.csv").dropna(subset=["exp_dg"])
    lig["ligand"] = lig.ligand_id.astype(str).str.replace(
        r"[^A-Za-z0-9_.-]", "_", regex=True)
    return lig.drop_duplicates("smiles").set_index("ligand")["exp_dg"]


def oriented(values, exp, lower_is_tighter):
    """Spearman oriented so positive = tighter binder called tighter."""
    joined = pd.concat([values.rename("v"), exp.rename("e")], axis=1).dropna()
    if len(joined) < 4:
        return np.nan, len(joined)
    sign = 1.0 if lower_is_tighter else -1.0
    return spearmanr(sign * joined.v.values, joined.e.values).statistic, len(joined)


def openfold_rows():
    """From results/summary.csv, which the step sweep already wrote."""
    df = pd.read_csv(RESULTS / "summary.csv")
    for _, r in df.iterrows():
        yield dict(scorer="OpenFold3 ipTM", target=r.target, steps=int(r.steps),
                   stability=r.rank_stability, stability_sd=r.rank_stability_sd,
                   exp_rho=r.exp_spearman, exp_rho_sd=r.exp_spearman_sd,
                   n=int(r.n_ligands), n_seeds=int(r.n_seeds),
                   is_floor=int(r.steps) == 200)


def boltz_rows():
    """Stability from the committed table; dG agreement recomputed per arm."""
    stab = pd.read_csv(RESULTS / "boltz2" / "stability_affinity_pred_value.csv")
    scores = pd.read_csv(RESULTS / "boltz2" / "scores.csv")
    keep = {"base": 200, "struct15": 15, "struct10": 10}
    for target in TARGETS:
        exp = experimental(target)
        for arm, steps in keep.items():
            row = stab[(stab.target == target) & (stab.arm == arm)]
            sub = scores[(scores.target == target) & (scores.arm == arm)]
            if row.empty or sub.empty:
                continue
            per_lig = sub.groupby("job")["affinity_pred_value"].mean()
            rho, n = oriented(per_lig, exp, lower_is_tighter=True)
            per_seed = [oriented(g.set_index("job")["affinity_pred_value"],
                                 exp, lower_is_tighter=True)[0]
                        for _, g in sub.groupby("seed")]
            per_seed = [v for v in per_seed if not np.isnan(v)]
            yield dict(scorer="Boltz-2 affinity", target=target, steps=steps,
                       stability=float(row.stability_mean.iloc[0]),
                       stability_sd=float(row.stability_sd.iloc[0]),
                       exp_rho=rho,
                       exp_rho_sd=(float(np.std(per_seed, ddof=1))
                                   if len(per_seed) > 1 else np.nan),
                       n=n, n_seeds=int(sub.seed.nunique()),
                       is_floor=arm == "base")


def aqaffinity_seed_floor(aff, target):
    """Leave-one-out seed floor, where more than one seed was run."""
    for arm in ("steps200", "steps15"):
        sub = aff[(aff.target == target) & (aff.arm == arm)]
        seeds = sorted(sub.seed.unique())
        if len(seeds) < 3:
            continue
        wide = sub.pivot_table(index="ligand", columns="seed",
                               values="affinity").dropna()
        loo = [spearmanr(
            wide[s].values,
            wide[[c for c in seeds if c != s]].mean(axis=1).values).statistic
            for s in seeds]
        return float(np.mean(loo)), float(np.std(loo, ddof=1))
    return np.nan, np.nan


def aqaffinity_rows():
    """Three points per target from the committed per-ligand affinities."""
    path = RESULTS / "aqaffinity" / "affinity.csv"
    if not path.exists():
        return
    aff = pd.read_csv(path)
    for target in TARGETS:
        exp = experimental(target)
        floor, floor_sd = aqaffinity_seed_floor(aff, target)
        sub = (aff[aff.target == target]
               .groupby(["arm", "ligand"], as_index=False)["affinity"].mean())
        ref = sub[sub.arm == "steps200"].set_index("ligand")["affinity"]
        for arm, steps in (("steps200", 200), ("steps15", 15), ("steps10", 10)):
            vals = sub[sub.arm == arm].set_index("ligand")["affinity"]
            if vals.empty:
                continue
            both = pd.concat([vals.rename("a"), ref.rename("b")], axis=1).dropna()
            stability = (spearmanr(both.a.values, both.b.values).statistic
                         if len(both) >= 4 else np.nan)
            rho, n = oriented(vals, exp, lower_is_tighter=False)
            seed_rows = aff[(aff.target == target) & (aff.arm == arm)]
            per_seed = [oriented(g.set_index("ligand")["affinity"], exp,
                                 lower_is_tighter=False)[0]
                        for _, g in seed_rows.groupby("seed")]
            per_seed = [v for v in per_seed if not np.isnan(v)]
            is_ref = steps == 200 and not np.isnan(floor)
            yield dict(scorer="AQAffinity head", target=target, steps=steps,
                       stability=floor if is_ref else stability,
                       stability_sd=floor_sd if is_ref else np.nan,
                       exp_rho=rho,
                       exp_rho_sd=(float(np.std(per_seed, ddof=1))
                                   if len(per_seed) > 1 else np.nan),
                       n=n, n_seeds=int(seed_rows.seed.nunique()),
                       is_floor=is_ref)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(list(openfold_rows()) + list(boltz_rows())
                      + list(aqaffinity_rows()))
    out_csv = RESULTS / "steps_vs_quality_all.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out_csv}")

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), facecolor="white",
                             sharex=True)
    for col, target in enumerate(TARGETS):
        for row, (field, label) in enumerate(
                ((("stability"), "agreement with its own 200-step ranking"),
                 (("exp_rho"), "Spearman vs measured ΔG"))):
            ax = axes[row][col]
            for scorer, style in STYLE.items():
                g = df[(df.scorer == scorer) & (df.target == target)]
                g = g.dropna(subset=[field]).sort_values("steps")
                if g.empty:
                    continue
                single = scorer == "AQAffinity head"
                ax.plot(g.steps, g[field], lw=1.8,
                        ls="--" if single else "-",
                        mfc="none" if single else style["color"],
                        label=scorer if (row == 0 and col == 0) else None,
                        **style)
                sd_col = "stability_sd" if row == 0 else "exp_rho_sd"
                if sd_col in g and not g[sd_col].isna().all():
                    ax.fill_between(g.steps, g[field] - g[sd_col],
                                    g[field] + g[sd_col],
                                    color=style["color"], alpha=0.15, lw=0)
                if row == 0:
                    floor = g[g.is_floor]
                    if not floor.empty:
                        ax.axhline(float(floor[field].iloc[0]),
                                   color=style["color"], lw=1.0,
                                   ls=(0, (2, 2)), alpha=0.8)
            ax.set_xscale("log")
            ax.set_xticks([10, 15, 25, 50, 100, 200])
            ax.set_xticklabels(["10", "15", "25", "50", "100", "200"])
            ax.grid(alpha=0.3)
            ax.axvspan(9, 12, color="#d1342f", alpha=0.09, lw=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if row == 0:
                n = df[(df.target == target)].n.max()
                ax.set_title(f"{target}  (n = {n})", fontsize=11, loc="left")
                ax.set_ylim(-0.15, 1.08)
            else:
                ax.set_ylim(-0.15, 1.0)
                ax.set_xlabel("structure denoising steps")
            if col == 0:
                ax.set_ylabel(label)
            ax.axhline(0, color="0.6", lw=0.8)

    axes[0][0].legend(fontsize=9, frameon=False, loc="lower right")
    axes[0][2].text(0.98, 0.06, "dashed horizontal = that scorer's\n"
                                "seed-to-seed floor",
                    transform=axes[0][2].transAxes, fontsize=7.5, color="0.35",
                    ha="right")
    axes[1][2].text(0.98, 0.06, "open markers = AQAffinity.\nA band is 3 seeds,\n"
                                "a bare point is 1 (n_seeds in the csv)",
                    transform=axes[1][2].transAxes, fontsize=7.5, color="0.35",
                    ha="right")
    fig.suptitle("How few denoising steps can each scorer take?  "
                 "Red band = where OpenFold3's ranking breaks.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = RESULTS / "steps_vs_quality_all.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
