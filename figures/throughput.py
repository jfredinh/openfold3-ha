#!/usr/bin/env python3
"""What each step setting costs, against what it buys.

    nix develop . --command uv run python figures/throughput.py"""
import argparse
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TARGETS = ["tyk2", "ptp1b", "mcl1"]

STOCK, MATCHED = "#2a78d6", "#eb6834"


def load():
    frames = []
    for target in TARGETS:
        path = RESULTS / f"throughput_{target}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            print(f"[missing] {path}")
    if not frames:
        raise SystemExit("no throughput_*.csv found; run "
                         "scorers/boltz2/benchmark.py first")
    df = pd.concat(frames, ignore_index=True)
    for column, default in (("seed", 1), ("structure_samples", 1),
                            ("affinity_samples", np.nan),
                            ("peak_mem_gb", np.nan)):
        if column not in df:
            df[column] = default
    df["target"] = pd.Categorical(df.target, TARGETS, ordered=True)
    return df.sort_values(["target", "structure_samples", "structure_steps",
                           "affinity_steps", "seed"])


def summarise(df):
    """Per arm: mean and sd over seeds of cost, quality and peak memory."""
    keys = ["target", "structure_steps", "affinity_steps", "structure_samples"]
    g = df.groupby(keys, observed=True)
    out = g.agg(
        n_seeds=("seed", "nunique"),
        n_ligands=("n_ligands", "max"),
        cost=("compute_s_per_ligand", "mean"),
        cost_sd=("compute_s_per_ligand", "std"),
        rho=("spearman_vs_dG", "mean"),
        rho_sd=("spearman_vs_dG", "std"),
        peak_mem_gb=("peak_mem_gb", "mean"),
    ).reset_index()
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load()
    out_csv = RESULTS / "throughput.csv"
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}  ({len(df)} rows)")

    s = summarise(df)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    present = [t for t in TARGETS if (s.target == t).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(5.0 * len(present), 4.8),
                             facecolor="white", squeeze=False)
    for ax, target in zip(axes[0], present, strict=True):
        g = s[s.target == target]
        for samples, colour in ((1, STOCK), (5, MATCHED)):
            h = g[g.structure_samples == samples]
            if h.empty:
                continue
            ax.errorbar(h.cost, h.rho,
                        xerr=h.cost_sd.fillna(0), yerr=h.rho_sd.fillna(0),
                        fmt="o", ms=9, lw=0, elinewidth=1.4, capsize=3,
                        color=colour,
                        mfc=colour if samples == 1 else "white",
                        mec=colour, mew=1.8, zorder=3,
                        label=f"{samples} structure sample"
                              f"{'s' if samples > 1 else ''}"
                              + (" (OpenFold3's stock)" if samples == 5
                                 else " (Boltz-2's stock)"))
            dy = 6 if samples == 1 else -12
            for r in h.itertuples():
                ax.annotate(f"{r.structure_steps}/{r.affinity_steps}",
                            (r.cost, r.rho), textcoords="offset points",
                            xytext=(8, dy), fontsize=8, color="#2b2b2b")
        n = int(g.n_ligands.max())
        seeds = int(g.n_seeds.max())
        ax.set_title(f"{target}  (n = {n} ligands, "
                     f"{seeds} seed{'s' if seeds != 1 else ''})",
                     fontsize=11, loc="left")
        ax.set_xlabel("seconds per ligand  (model already resident)")
        ax.grid(alpha=0.3, zorder=0)
        ax.set_xlim(left=0)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.18)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("Spearman vs measured ΔG")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.945))

    mem = s.peak_mem_gb.dropna()
    note = ("point label = structure steps / affinity steps;  "
            "error bars = ±1 sd over seeds"
            + (f";  peak allocated {mem.min():.1f}-{mem.max():.1f} GB "
               f"(per arm in results/throughput.csv)" if len(mem) else ""))
    fig.text(0.5, 0.012, note, fontsize=7.5, color="#52514e", ha="center")

    fig.suptitle("Boltz-2: what the denoising steps cost, and what they buy",
                 fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.045, 1, 0.925))
    out = RESULTS / "throughput.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
