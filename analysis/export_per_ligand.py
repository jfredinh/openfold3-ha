#!/usr/bin/env python3
"""Freeze the OpenFold3 and Boltz-2 per-ligand scores into one small csv.

    nix develop . --command uv run python analysis/export_per_ligand.py --results results --boltz ../boltz2/data_boltz"""
import argparse
import collections
import json
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

OF3_ARMS = {200: "steps200_seed*", 15: "steps15_seed*"}
BOLTZ_ARMS = {200: "base", 15: "struct15"}


def openfold_rows(results: pathlib.Path, target: str, steps: int, pattern: str):
    """One row per (seed, ligand): the ipTM of the sample OpenFold3 ranked first."""
    rows = []
    for run in sorted((results / target).glob(pattern)):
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
            rows.append(dict(
                scorer="openfold3_iptm", target=target,
                arm=f"steps{steps}", steps=steps,
                structure_samples=len(samples), affinity_samples="",
                seed=int(seed_dir.name.rpartition("_")[2]),
                ligand=seed_dir.parent.name.partition("__")[2],
                value=max(samples)[1], head1="", head2="",
                seconds_per_ligand=""))
    return rows


def boltz_rows(boltz: pathlib.Path, target: str, steps: int, arm: str):
    """One row per (seed, ligand) from Boltz-2's own affinity JSONs."""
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
                scorer="boltz2_affinity", target=target, arm=arm, steps=steps,
                structure_samples=meta.get("diffusion_samples", ""),
                affinity_samples=meta.get("diffusion_samples_affinity", ""),
                seed=seed,
                ligand=aff.name[len("affinity_"):-len(".json")],
                value=d["affinity_pred_value"],
                head1=d["affinity_pred_value1"],
                head2=d["affinity_pred_value2"],
                seconds_per_ligand=meta.get("s_per_ligand", "")))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=ROOT / "results", type=pathlib.Path,
                    help="OpenFold3 run directories, one per target")
    ap.add_argument("--boltz", default=ROOT.parent / "boltz2" / "data_boltz",
                    type=pathlib.Path,
                    help="holds out/<target>__<arm>__seed<N>")
    ap.add_argument("--out", default=ROOT / "results" / "per_ligand.csv",
                    type=pathlib.Path)
    ap.add_argument("--targets", nargs="*",
                    default=["tyk2", "ptp1b", "mcl1"])
    ap.add_argument("--force", action="store_true",
                    help="overwrite even if some existing (scorer, target, arm) would be lost")
    a = ap.parse_args()

    rows = []
    for target in a.targets:
        for steps, pattern in OF3_ARMS.items():
            rows += openfold_rows(a.results, target, steps, pattern)
        for steps, arm in BOLTZ_ARMS.items():
            rows += boltz_rows(a.boltz, target, steps, arm)

    if not rows:
        raise SystemExit("found nothing to export; check --results/--boltz")

    df = pd.DataFrame(rows)
    order = {t: i for i, t in enumerate(a.targets)}
    df = df.sort_values(["scorer", "target", "steps", "seed", "ligand"],
                        key=lambda c: c.map(order) if c.name == "target" else c)

    counts = collections.Counter(
        (r.scorer, r.target, r.arm) for r in df.itertuples())
    for (scorer, target, arm), n in sorted(counts.items()):
        seeds = sorted(df[(df.scorer == scorer) & (df.target == target)
                          & (df.arm == arm)].seed.unique())
        print(f"  {scorer:16s} {target:6s} {arm:9s} "
              f"{n:4d} rows  seeds {seeds}")

    key = ["scorer", "target", "arm"]
    if a.out.exists() and not a.force:
        old = pd.read_csv(a.out, usecols=key).drop_duplicates()
        lost = old.merge(df[key].drop_duplicates(), how="left", indicator=True)
        lost = lost[lost._merge == "left_only"]
        if len(lost):
            raise SystemExit(
                f"refusing to overwrite {a.out}: it would lose "
                f"{len(lost)} existing (scorer, target, arm) groups, e.g. "
                f"{lost[key].iloc[0].tolist()}. Pass --force if that is intended.")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
