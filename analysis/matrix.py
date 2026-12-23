#!/usr/bin/env python3
"""The comparison matrix: three scorers x two step counts x three targets.

    nix develop . --command uv run python analysis/matrix.py"""
import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

LOWER_IS_TIGHTER = {
    "openfold3_iptm": False,
    "boltz2_affinity": True,
    "aqaffinity_head": False,
}

ARMS = {
    "openfold3_iptm": {200: "steps200_seed*", 15: "steps15_seed*"},
    "boltz2_affinity": {200: "base", 15: "struct15"},
    "aqaffinity_head": {200: "steps200", 15: "steps15"},
}

CACHED_ARMS = {
    "openfold3_iptm": {200: "steps200", 15: "steps15"},
    "boltz2_affinity": {200: "base", 15: "struct15"},
    "aqaffinity_head": {200: "steps200", 15: "steps15"},
}

ARM_STEPS = {
    "openfold3_iptm": {200: (200, np.nan), 15: (15, np.nan)},
    "boltz2_affinity": {200: (200, 200), 15: (15, 200)},
    "aqaffinity_head": {200: (200, 200), 15: (15, 15)},
}

TRUNK = {
    "openfold3_iptm": "openbind",
    "boltz2_affinity": "boltz2-own",
    "aqaffinity_head": "of3-preview-1",
}

COLUMNS = ["seed", "ligand", "value", "structure_samples", "affinity_samples"]


def empty():
    return pd.DataFrame(columns=COLUMNS)


def distinct_ligands(series, target):
    """The ligands we score: one row per distinct SMILES, first id wins."""
    lig = pd.read_csv(series / target / "ligands.csv").dropna(subset=["exp_dg"])
    lig["ligand"] = lig.ligand_id.astype(str).str.replace(r"[^A-Za-z0-9_.-]",
                                                          "_", regex=True)
    return lig.drop_duplicates("smiles").set_index("ligand")[["exp_dg"]]


def from_cache(cache, scorer, target, arm):
    """One arm out of results/per_ligand.csv, or an empty frame."""
    if cache is None:
        return empty()
    sub = cache[(cache.scorer == scorer) & (cache.target == target)
                & (cache.arm == arm)]
    if sub.empty:
        return empty()
    return sub[COLUMNS].reset_index(drop=True)


def openfold_iptm_per_seed(results, target, steps, pattern=None):
    """Interface ipTM per (seed, ligand), at one step count."""
    rows = []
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
            if not samples:
                continue
            rows.append(dict(seed=int(seed_dir.name.rpartition("_")[2]),
                             ligand=seed_dir.parent.name.partition("__")[2],
                             value=max(samples)[1],
                             structure_samples=len(samples),
                             affinity_samples=np.nan))
    return pd.DataFrame(rows, columns=COLUMNS) if rows else empty()


def boltz_affinity_per_seed(boltz, target, arm):
    """Boltz-2 affinity per (seed, ligand)."""
    if (boltz / "out").is_dir():
        boltz = boltz / "out"
    rows = []
    for tag in sorted(boltz.glob(f"{target}__{arm}__seed*")):
        if not re.fullmatch(rf"{target}__{arm}__seed\d+", tag.name):
            continue
        seed = int(tag.name.rpartition("seed")[2])
        timing = tag / "timing.json"
        meta = json.loads(timing.read_text()) if timing.exists() else {}
        for aff in sorted(tag.rglob("affinity_*.json")):
            d = json.loads(aff.read_text())
            rows.append(dict(
                seed=seed,
                ligand=aff.name[len("affinity_"):-len(".json")],
                value=d["affinity_pred_value"],
                structure_samples=meta.get("diffusion_samples", np.nan),
                affinity_samples=meta.get("diffusion_samples_affinity",
                                          np.nan)))
    return pd.DataFrame(rows, columns=COLUMNS) if rows else empty()


def aqaffinity_head(target, arm):
    """AQAffinity head value per (seed, ligand), from the committed csv."""
    csv_path = RESULTS / "aqaffinity" / "affinity.csv"
    if not csv_path.exists():
        raise SystemExit(
            f"missing {csv_path}\n"
            f"regenerate it with:\n"
            f"  nix develop . --command uv run python "
            f"scorers/aqaffinity/collect_affinity.py")
    aff = pd.read_csv(csv_path)
    sub = aff[(aff.target == target) & (aff.arm == arm)]
    if sub.empty:
        print(f"[missing] {csv_path.name} has no rows for {target} {arm}")
        return empty()
    return (sub.rename(columns={"affinity": "value"})[COLUMNS]
            .reset_index(drop=True))


def common_seeds(frames):
    """The seeds every non-empty arm of one (scorer, target) has."""
    sets = [{int(v) for v in f.seed.unique()} for f in frames if not f.empty]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def collapse(frame, seeds):
    """Per-ligand mean over the chosen seeds, plus that arm's sample counts."""
    sub = frame[frame.seed.isin(seeds)]
    if sub.empty:
        return pd.Series(dtype=float), np.nan, np.nan
    counts = (sub.structure_samples.dropna().unique(),
              sub.affinity_samples.dropna().unique())
    return (sub.groupby("ligand")["value"].mean(),
            counts[0][0] if len(counts[0]) == 1 else np.nan,
            counts[1][0] if len(counts[1]) == 1 else np.nan)


def per_seed_spread(frame, seeds, ligands, sign):
    """Mean and sd of the correlation computed on EACH seed separately."""
    rhos = []
    for seed in seeds:
        pred = (frame[frame.seed == seed].groupby("ligand")["value"].mean())
        joined = ligands.join(pred.rename("pred"), how="inner").dropna()
        if len(joined) < 4:
            continue
        rhos.append(spearmanr(sign * joined.pred.values,
                              joined.exp_dg.values).statistic)
    if not rhos:
        return np.nan, np.nan
    return (float(np.mean(rhos)),
            float(np.std(rhos, ddof=1)) if len(rhos) > 1 else np.nan)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=ROOT / "results", type=pathlib.Path)
    p.add_argument("--series", default=ROOT / "data" / "series",
                   type=pathlib.Path)
    p.add_argument("--boltz", default=ROOT.parent / "boltz2" / "data_boltz",
                   type=pathlib.Path,
                   help="raw Boltz-2 outputs, used only with --no-cache or "
                        "when results/per_ligand.csv is absent")
    p.add_argument("--cache", default=RESULTS / "per_ligand.csv",
                   type=pathlib.Path,
                   help="committed per-ligand scores for OpenFold3 and "
                        "Boltz-2; written by analysis/export_per_ligand.py")
    p.add_argument("--no-cache", action="store_true",
                   help="ignore the csv and read the raw run directories")
    p.add_argument("--targets", nargs="*", default=["tyk2", "ptp1b", "mcl1"])
    p.add_argument("--steps", nargs="*", type=int, default=[200, 15])
    p.add_argument("--of3-arm-200", default=ARMS["openfold3_iptm"][200],
                   help="run-directory glob for the OpenFold3 200-step arm")
    p.add_argument("--of3-arm-15", default=ARMS["openfold3_iptm"][15],
                   help="run-directory glob for the OpenFold3 15-step arm")
    p.add_argument("--aq-arm-200", default=ARMS["aqaffinity_head"][200],
                   help="AQAffinity 200-step run prefix; directories are "
                        "<prefix>_<target> under --aq")
    p.add_argument("--aq-arm-15", default=ARMS["aqaffinity_head"][15])
    p.add_argument("--force", action="store_true",
                   help="overwrite even if existing populated rows would be lost")
    a = p.parse_args()
    arms_of3 = {200: a.of3_arm_200, 15: a.of3_arm_15}
    arms_aq = {200: a.aq_arm_200, 15: a.aq_arm_15}

    cache = None
    if not a.no_cache and a.cache.exists():
        cache = pd.read_csv(a.cache)
        print(f"[cache] {a.cache} ({len(cache)} rows); "
              f"--no-cache to read the run directories instead")

    rows = []
    for target in a.targets:
        ligands = distinct_ligands(a.series, target)

        read = {}
        for steps in a.steps:
            read[("openfold3_iptm", steps)] = (
                from_cache(cache, "openfold3_iptm", target,
                           CACHED_ARMS["openfold3_iptm"][steps])
                if cache is not None else
                openfold_iptm_per_seed(a.results, target, steps,
                              pattern=arms_of3[steps]))
            read[("boltz2_affinity", steps)] = (
                from_cache(cache, "boltz2_affinity", target,
                           CACHED_ARMS["boltz2_affinity"][steps])
                if cache is not None else
                boltz_affinity_per_seed(a.boltz, target,
                               ARMS["boltz2_affinity"][steps]))
            read[("aqaffinity_head", steps)] = aqaffinity_head(
                target, arms_aq[steps])

        for scorer in LOWER_IS_TIGHTER:
            frames = [read[(scorer, s)] for s in a.steps]
            seeds = common_seeds(frames)
            dropped = sorted(set().union(
                *[{int(v) for v in f.seed.unique()}
                  for f in frames if not f.empty] or [set()]) - set(seeds))
            if dropped:
                print(f"[seeds] {target} {scorer}: using {seeds}; "
                      f"{dropped} dropped -- not present in every arm")

            for steps, frame in zip(a.steps, frames, strict=True):
                pred, n_struct, n_aff = collapse(frame, seeds)
                if pred.empty:
                    print(f"[missing] {target} {scorer} @ {steps} steps")
                    rows.append(dict(target=target, scorer=scorer, steps=steps,
                                     structure_steps=ARM_STEPS[scorer][steps][0],
                                     affinity_steps=ARM_STEPS[scorer][steps][1],
                                     trunk=TRUNK[scorer], n=0,
                                     spearman=np.nan, p_value=np.nan,
                                     spearman_per_seed_mean=np.nan,
                                     spearman_per_seed_sd=np.nan,
                                     seeds_used="", n_seeds=0,
                                     structure_samples=np.nan,
                                     affinity_samples=np.nan))
                    continue
                joined = ligands.join(pred.rename("pred"),
                                      how="inner").dropna()
                sign = 1.0 if LOWER_IS_TIGHTER[scorer] else -1.0
                rho, pv = spearmanr(sign * joined.pred.values,
                                    joined.exp_dg.values)
                seed_mean, seed_sd = per_seed_spread(frame, seeds, ligands,
                                                     sign)
                rows.append(dict(target=target, scorer=scorer, steps=steps,
                                 structure_steps=ARM_STEPS[scorer][steps][0],
                                 affinity_steps=ARM_STEPS[scorer][steps][1],
                                 trunk=TRUNK[scorer], n=len(joined),
                                 spearman=rho, p_value=pv,
                                 spearman_per_seed_mean=seed_mean,
                                 spearman_per_seed_sd=seed_sd,
                                 seeds_used=";".join(str(s) for s in seeds),
                                 n_seeds=len(seeds),
                                 structure_samples=n_struct,
                                 affinity_samples=n_aff))

    matrix = pd.DataFrame(rows)
    matrix = matrix.sort_values(
        ["target", "steps", "scorer"],
        key=lambda c: (c.map({t: i for i, t in enumerate(a.targets)})
                       if c.name == "target" else
                       c.map({s: i for i, s in enumerate(a.steps)})
                       if c.name == "steps" else
                       c.map({s: i for i, s in enumerate(LOWER_IS_TIGHTER)})))
    out = a.results / "matrix.csv"
    key = ["target", "scorer", "steps"]
    if out.exists() and not a.force:
        old = pd.read_csv(out)
        old = old[old.n > 0][key]
        new = matrix[matrix.n > 0][key]
        lost = old.merge(new, how="left", indicator=True)
        lost = lost[lost._merge == "left_only"]
        if len(lost):
            raise SystemExit(
                f"refusing to overwrite {out}: {len(lost)} populated rows would "
                f"become empty, e.g. {', '.join(map(str, lost[key].iloc[0]))}. "
                f"Pass --force if that is intended.")
    out.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    print(matrix.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nSpearman vs experimental dG, positive = tighter called tighter\n")
    wide = matrix.pivot_table(index=["scorer", "steps"], columns="target",
                              values="spearman", sort=False)
    print(wide.reindex(columns=a.targets).to_string(
        float_format=lambda v: f"{v:+.3f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
