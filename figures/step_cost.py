#!/usr/bin/env python3
"""Cost and pose quality against OpenFold3 step count.

    nix develop . --command uv run python figures/step_cost.py

Reads results/step_cost.csv and results/step_cost_fit.csv (from analysis/step_cost.py); writes results/step_cost.png.
"""
import argparse
import pathlib

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax, steps):
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.set_xlim(min(steps) * 0.8, max(steps) * 1.65)
    ax.set_xticks(steps)
    ax.set_xticklabels(steps)
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("diffusion steps")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_cost(ax, df, fit, steps):
    """Median over warm ligands as a line, every ligand as a dot; open dots are the warm-up ligand."""
    median = df[df.warm].groupby("steps")[["total_s", "denoiser_s"]].median()
    for col, colour, label in (("total_s", BLUE, "total runtime"), ("denoiser_s", ORANGE, "denoiser only")):
        ax.plot(median.index, median[col], color=colour, lw=2, zorder=3)
        ax.scatter(df[df.warm].steps, df[df.warm][col], s=22, color=colour, alpha=0.45, lw=0)
        ax.scatter(df[~df.warm].steps, df[~df.warm][col], s=26, facecolors="none", edgecolors=colour, lw=1.2)
        ax.annotate(label, (max(steps), median[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=colour, va="center")
    fixed = fit.fixed_s[0]
    ax.axhline(fixed, color=MUTED, ls=":", lw=1)
    ax.text(min(steps) * 0.85, fixed - 0.3, f"fixed cost ≈ {fixed:.1f} s", color=MUTED, fontsize=9, va="top")
    ax.set_ylabel("seconds per ligand")
    ax.set_ylim(0, None)
    ax.set_title(f"Cost: ≈ {fixed:.1f} s fixed + {fit.per_step_ms[0]:.0f} ms per step", loc="left", fontsize=11)


def plot_pose(ax, df, steps):
    """Ligand RMSD to the 200-step pose; the dashed line is the 200-step sample-to-sample noise."""
    vs = df[df.pose_kind == "vs_200step"]
    floor = df[df.pose_kind == "200step_self"].pose_rmsd.median()
    median = vs.groupby("steps").pose_rmsd.median()
    ax.plot(median.index, median.values, "-o", color=BLUE, lw=2, ms=5, zorder=3)
    ax.scatter(vs.steps, vs.pose_rmsd, s=22, color=BLUE, alpha=0.4, lw=0)
    ax.axhline(floor, color=MUTED, ls="--", lw=1)
    ax.text(min(steps) * 0.85, floor * 1.12, f"200-step sample-to-sample noise ({floor:.2f} Å)",
            color=MUTED, fontsize=9, va="bottom")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_ylabel("ligand RMSD to the 200-step pose (Å)")
    ax.set_title("Quality: pose against the 200-step pose", loc="left", fontsize=11)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=pathlib.Path, default=RESULTS)
    a = p.parse_args()

    df = pd.read_csv(a.results / "step_cost.csv").fillna({"pose_kind": ""})
    fit = pd.read_csv(a.results / "step_cost_fit.csv")
    steps = sorted(df.steps.unique())

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for ax in (left, right):
        style(ax, steps)
    plot_cost(left, df, fit, steps)
    if (df.pose_kind != "").any():
        plot_pose(right, df, steps)
    else:
        right.set_visible(False)

    n = df["query"].nunique()
    fig.suptitle(f"OpenFold3 step count: cost and pose ({n} ligands, one H100)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.02, "Lines: median over the warm ligands. Filled dots: those ligands; "
             "open dots: the first ligand, which pays process warm-up.", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    out = a.results / "step_cost.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
