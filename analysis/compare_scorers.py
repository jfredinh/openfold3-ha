#!/usr/bin/env python3
"""Three ways to rank the same ligands, scored against the same experiment.

    nix develop . --command uv run python analysis/compare_scorers.py"""

import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]

RT_LOG10 = 1.3642
METHODS = ["openfold3_iptm", "aqaffinity_head", "boltz2_affinity", "fep_plus"]
LOWER_IS_TIGHTER = {"openfold3_iptm": False, "aqaffinity_head": False,
                    "boltz2_affinity": True, "fep_plus": True}


def aqaffinity_head_mean(path, target, arm):
    """Mean AQAffinity head value per ligand over the seeds."""
    if not path.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(path)
    d = d[(d.target == target) & (d.arm == arm)]
    if d.empty:
        return pd.Series(dtype=float)
    return d.groupby(d.ligand.astype(str)).affinity.mean()


def distinct_ligands(series, target):
    """The ligands we score: one row per distinct SMILES, first id wins."""
    lig = pd.read_csv(series / target / "ligands.csv").dropna(subset=["exp_dg"])
    lig["ligand"] = lig.ligand_id.astype(str).str.replace(r"[^A-Za-z0-9_.-]",
                                                          "_", regex=True)
    return lig.drop_duplicates("smiles").set_index("ligand")[["exp_dg"]]


def openfold_iptm_mean(results, target, steps, pattern=None):
    """Mean interface ipTM per ligand over the seeds, at one step count."""
    per_seed = []
    glob = pattern or f"steps{steps}_seed*"
    for run in sorted((results / target).glob(glob)):
        for seed_dir in sorted(d for d in run.rglob("seed_*") if d.is_dir()):
            samples = []
            for conf in seed_dir.glob("*_confidences_aggregated.json"):
                d = json.loads(conf.read_text())
                pair = d["chain_pair_iptm"]      # {"(A, L)": value}
                samples.append((d["sample_ranking_score"],
                                max(pair.values()) if isinstance(pair, dict)
                                else pair))
            if samples:
                per_seed.append((seed_dir.parent.name.partition("__")[2],
                                 max(samples)[1]))
    if not per_seed:
        return pd.Series(dtype=float)
    df = pd.DataFrame(per_seed, columns=["ligand", "iptm"])
    return df.groupby("ligand").iptm.mean()


def boltz_affinity_mean(boltz, target, arm):
    """Mean Boltz-2 affinity value per ligand over the seeds."""
    per_seed, seconds = [], []
    if (boltz / "out").is_dir():
        boltz = boltz / "out"
    for tag in sorted(boltz.glob(f"{target}__{arm}__seed*")):
        if not re.fullmatch(rf"{target}__{arm}__seed\d+", tag.name):
            continue
        for aff in sorted(tag.rglob("affinity_*.json")):
            d = json.loads(aff.read_text())
            per_seed.append(dict(ligand=aff.name[len("affinity_"):-len(".json")],
                                 value=d["affinity_pred_value"],
                                 head1=d["affinity_pred_value1"],
                                 head2=d["affinity_pred_value2"]))
        timing = tag / "timing.json"
        if timing.exists():
            seconds.append(json.loads(timing.read_text())["s_per_ligand"])
    if not per_seed:
        return pd.DataFrame(columns=["value", "head1", "head2"]), np.nan
    df = pd.DataFrame(per_seed).groupby("ligand").mean()
    return df, np.mean(seconds) if seconds else np.nan


def from_cache(cache, scorer, target, arm):
    """One arm out of results/per_ligand.csv, averaged over seeds."""
    sub = cache[(cache.scorer == scorer) & (cache.target == target)
                & (cache.arm == arm)]
    if sub.empty:
        return (pd.Series(dtype=float) if scorer == "openfold3_iptm"
                else (pd.DataFrame(columns=["value", "head1", "head2"]),
                      np.nan))
    if scorer == "openfold3_iptm":
        return sub.groupby("ligand")["value"].mean()
    df = sub.groupby("ligand")[["value", "head1", "head2"]].mean()
    seconds = sub.groupby("seed")["seconds_per_ligand"].first().mean()
    return df, seconds


def fep_predictions(series, target):
    """The benchmark's own FEP+ predicted dG, keyed like the ligand ids."""
    path = series / target / "fep_reference.csv"
    d = pd.read_csv(path).dropna(subset=["Pred. dG (kcal/mol)"])
    d["ligand"] = d["Ligand name"].astype(str).str.replace(r"[^A-Za-z0-9_.-]",
                                                           "_", regex=True)
    d = d.drop_duplicates("ligand")
    have = set(d["ligand"])
    alias = d[d["ligand"].str.endswith("_flip")].copy()
    alias["ligand"] = alias["ligand"].str.replace(r"_flip$", "", regex=True)
    alias = alias[~alias["ligand"].isin(have)]
    d = pd.concat([d, alias], ignore_index=True)
    return d.drop_duplicates("ligand").set_index("ligand")["Pred. dG (kcal/mol)"]


def score(method, prediction, exp_dg):
    """Spearman oriented so positive = tighter binder called tighter, plus MAE."""
    sign = 1.0 if LOWER_IS_TIGHTER[method] else -1.0
    rho, p = spearmanr(sign * prediction.values, exp_dg.values)
    if method == "boltz2_affinity":
        pred_dg = RT_LOG10 * (prediction - 6.0)
    elif method == "fep_plus":
        pred_dg = prediction
    else:
        return rho, p, np.nan, np.nan
    return (rho, p, np.abs(pred_dg - exp_dg).mean(),
            np.abs((pred_dg - pred_dg.mean()) - (exp_dg - exp_dg.mean())).mean())


def compare(target, ligands, predictions, members, seconds, matched,
            settings):
    """One row per method, all of them on the ligands every method covers."""
    rows = []
    for method in METHODS:
        pred = predictions[method]
        if pred.empty:
            continue
        joined = ligands.join(pred.rename("pred"), how="inner").dropna()
        joined = joined.loc[joined.index.intersection(matched)]
        rho, p, mae, mae_off = score(method, joined.pred, joined.exp_dg)
        row = dict(target=target, method=method,
                   setting=settings.get(method, 'n/a'),
                   n_ligands=len(joined),
                   spearman=rho, p_value=p, mae_kcal=mae,
                   mae_kcal_offset_removed=mae_off,
                   seconds_per_ligand=seconds.get(method, np.nan))
        if method == "boltz2_affinity" and not members.empty:
            for head in ("head1", "head2"):
                m = ligands.join(members[head].rename("pred"), how="inner")
                m = m.loc[m.index.intersection(matched)]
                row[f"spearman_{head}"] = score(method, m.pred, m.exp_dg)[0]
        rows.append(row)
    return rows


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"openfold3_iptm": "#2a78d6", "aqaffinity_head": "#9467bd",
              "boltz2_affinity": "#eb6834", "fep_plus": "#1baf7a"}
    label = {"openfold3_iptm": "OpenFold3 interface ipTM",
             "aqaffinity_head": "AQAffinity head",
             "boltz2_affinity": "Boltz-2 affinity head",
             "fep_plus": "FEP+ (physics)"}

    targets = list(dict.fromkeys(summary.target))
    width = 0.20
    group = width * len(METHODS)
    x = np.arange(len(targets)) * (group + 0.45)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="white",
                             gridspec_kw=dict(width_ratios=[1.55, 1]))
    for ax in axes:
        ax.set_facecolor("white")
        ax.set_xticks(x, [f"{t}\n(n = {n})" for t, n in
                          zip(targets, [summary[summary.target == t].n_ligands.max()
                                        for t in targets], strict=True)])
        ax.grid(axis="y", alpha=0.3, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for i, method in enumerate(METHODS):
        g = summary[summary.method == method].set_index("target")
        offset = (i - (len(METHODS) - 1) / 2) * width
        rho = [g.spearman.get(t, np.nan) for t in targets]
        axes[0].bar(x + offset, rho, width * 0.92, color=colour[method],
                    label=label[method], zorder=3)
        for xi, (value, target) in enumerate(zip(rho, targets, strict=True)):
            if np.isnan(value):
                continue
            ns = g.p_value.get(target, 1.0) >= 0.05
            axes[0].text(x[xi] + offset, value + 0.02,
                         f"{value:+.2f}" + ("\nn.s." if ns else ""),
                         ha="center", va="bottom", fontsize=8,
                         color="#52514e" if ns else "#0b0b0b")

        mae = [g.mae_kcal.get(t, np.nan) for t in targets]
        if not np.all(np.isnan(mae)):
            axes[1].bar(x + offset, mae, width * 0.92, color=colour[method],
                        label=label[method], zorder=3)
            for xi, (value, target) in enumerate(zip(mae, targets, strict=True)):
                if np.isnan(value):
                    continue
                axes[1].text(x[xi] + offset, value + 0.015, f"{value:.2f}",
                             ha="center", va="bottom", fontsize=8,
                             color="#0b0b0b")
                off = g.mae_kcal_offset_removed.get(target, np.nan)
                if value - off > 0.1:
                    axes[1].hlines(off, x[xi] + offset - width * 0.46,
                                   x[xi] + offset + width * 0.46, color="#0b0b0b",
                                   lw=1.3, ls=(0, (3, 2)), zorder=5)
                    axes[1].text(x[xi] + offset + width * 0.55, off,
                                 f"{off:.2f} once a constant\noffset is removed",
                                 ha="left", va="center", fontsize=7.5,
                                 color="#0b0b0b")

    axes[0].set_ylabel("Spearman vs measured affinity")
    axes[0].set_title("Does it rank the series?", loc="left")
    axes[0].set_ylim(0, 1.32)
    axes[0].axhline(0, color="#52514e", lw=0.8)
    axes[0].legend(fontsize=9, frameon=False, ncol=3, loc="upper center")

    axes[1].set_ylabel("mean absolute error (kcal/mol)")
    axes[1].set_title("And how far off is the number?", loc="left")
    axes[1].set_ylim(0, max(1.0, summary.mae_kcal.max() * 1.25))
    axes[1].text(0.02, 0.97, "ipTM is a confidence, not an energy:\nno kcal/mol"
                 " error to report", transform=axes[1].transAxes, fontsize=8,
                 va="top", color="#52514e")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boltz", default=ROOT.parent / "boltz2" / "data_boltz",
                   type=pathlib.Path,
                   help="directory holding one Boltz-2 output directory per "
                        "(target, seed), named <target>__<arm>__seed<N>. A "
                        "timing.json beside one, if you wrote the wall clock "
                        "there, fills the seconds-per-ligand column; without "
                        "it that column is blank and nothing else changes")
    p.add_argument("--results", default=ROOT / "results", type=pathlib.Path,
                   help="OpenFold3 results, as scorers/openfold3/run.py "
                        "wrote them")
    p.add_argument("--series", default=ROOT / "data" / "series",
                   type=pathlib.Path)
    p.add_argument("--cache", default=ROOT / "results" / "per_ligand.csv",
                   type=pathlib.Path,
                   help="committed per-ligand scores for OpenFold3 and "
                        "Boltz-2; written by analysis/export_per_ligand.py")
    p.add_argument("--no-cache", action="store_true",
                   help="ignore the csv and read the raw run directories")
    p.add_argument("--steps", type=int, default=200,
                   help="which OpenFold3 step count to read ipTM from. "
                        "Defaults to 200 so this table is stock-for-stock "
                        "against Boltz-2's `base` arm, which is 200/200, and "
                        "consistent with matrix.csv's 200 row. It used to "
                        "default to 15 while Boltz-2 stayed at base, so the "
                        "committed table mixed step counts without saying so."
                   )
    p.add_argument("--arm", default="base",
                   help="which Boltz-2 arm to read (base = stock defaults)")
    p.add_argument("--aqaffinity", type=pathlib.Path,
                   default=ROOT / "results" / "aqaffinity" / "affinity.csv",
                   help="committed AQAffinity per-ligand values")
    p.add_argument("--aq-steps", type=int, default=200,
                   help="which AQAffinity arm to read; 200 matches the other "
                        "methods' stock setting")
    p.add_argument("--targets", nargs="*", default=["tyk2", "ptp1b", "mcl1"])
    p.add_argument("--force", action="store_true",
                   help="overwrite even if existing populated rows would be lost")
    a = p.parse_args()

    cache = None
    if not a.no_cache and a.cache.exists():
        cache = pd.read_csv(a.cache)
        print(f"[cache] {a.cache} ({len(cache)} rows); "
              f"--no-cache to read the run directories instead")

    rows, notes = [], []
    for target in a.targets:
        ligands = distinct_ligands(a.series, target)
        if cache is not None:
            boltz, seconds = from_cache(cache, "boltz2_affinity", target,
                                        a.arm)
            iptm = from_cache(cache, "openfold3_iptm", target,
                              f"steps{a.steps}")
        else:
            boltz, seconds = boltz_affinity_mean(a.boltz, target, a.arm)
            iptm = openfold_iptm_mean(a.results, target, a.steps)
        predictions = {
            "openfold3_iptm": iptm,
            "aqaffinity_head": aqaffinity_head_mean(
                a.aqaffinity, target, f"steps{a.aq_steps}"),
            "boltz2_affinity": boltz.value if len(boltz) else pd.Series(dtype=float),
            "fep_plus": fep_predictions(a.series, target),
        }
        for method, pred in predictions.items():
            missing = len(ligands.index.difference(pred.index))
            if pred.empty:
                print(f"[warn] {target}: no {method} predictions found")
            elif missing and method != "fep_plus":
                print(f"[warn] {target}: {method} is missing {missing} of "
                      f"{len(ligands)} ligands")

        matched = ligands.index
        for pred in predictions.values():
            if not pred.empty:
                matched = matched.intersection(pred.index)
        settings = {"openfold3_iptm": f"steps{a.steps}",
                    "aqaffinity_head": f"steps{a.aq_steps}",
                    "boltz2_affinity": f"arm={a.arm}",
                    "fep_plus": "n/a (no step count)"}
        rows += compare(target, ligands, predictions, boltz,
                        {"boltz2_affinity": seconds}, matched,
                        settings)

        everything = ligands.index
        if len(everything) > len(matched):
            extra = compare(target, ligands, predictions, boltz, {},
                            everything, settings)
            for r in extra:
                if r["method"] != "fep_plus":
                    r["target"], r["method"] = target, r["method"] + "_all"
                    notes.append(r)

    summary = pd.DataFrame(rows)
    summary["target"] = pd.Categorical(summary.target, a.targets, ordered=True)
    summary["method"] = pd.Categorical(summary.method, METHODS, ordered=True)
    summary = summary.sort_values(["target", "method"])
    full = pd.concat([summary, pd.DataFrame(notes)], ignore_index=True)

    out = a.results / "rankers.csv"
    key = ["target", "method"]
    if out.exists() and not a.force:
        old = pd.read_csv(out)
        old = old[old.spearman.notna()][key].drop_duplicates()
        new = full[full.spearman.notna()][key].drop_duplicates().astype(str)
        lost = old.merge(new, how="left", indicator=True)
        lost = lost[lost._merge == "left_only"]
        if len(lost):
            raise SystemExit(
                f"refusing to overwrite {out}: {len(lost)} populated rows would "
                f"be lost, e.g. {lost[key].iloc[0].tolist()}. "
                f"Pass --force if that is intended.")
    full.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(full.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out}")

    figure(summary, a.results / "rankers.png")


if __name__ == "__main__":
    main()
