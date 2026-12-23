#!/usr/bin/env python3
"""Gather every AQAffinity head value into results/aqaffinity/affinity.csv.

    nix develop . --command uv run python scorers/aqaffinity/collect_affinity.py"""
import argparse
import csv
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGETS = ["tyk2", "ptp1b", "mcl1"]

EXPECTED = {"tyk2": 16, "ptp1b": 23, "mcl1": 69}

SOURCES = [
    ("steps200", 1, "legacy", "aq031_out_{target}"),
    ("steps200", 2, "runs", "steps200_seed2_{target}"),
    ("steps200", 3, "runs", "steps200_seed3_{target}"),
    ("steps15", 1, "legacy", "aq031s15_out_{target}"),
    ("steps15", 2, "runs", "steps15_seed2_{target}"),
    ("steps15", 3, "runs", "steps15_seed3_{target}"),
    ("steps10", 1, "runs", "steps10_{target}"),
]


def _stage_runtime(seed_dir: pathlib.Path) -> float | str:
    """What AQAffinity's own timing.json recorded for this (ligand, seed)."""
    timing = seed_dir / "timing.json"
    if not timing.exists():
        return ""
    try:
        return round(float(json.loads(timing.read_text())["runtime_s"]), 3)
    except (ValueError, KeyError, json.JSONDecodeError):
        return ""


def read_run(directory: pathlib.Path) -> list[dict]:
    """One record per head value under one run directory."""
    out = []
    for path in sorted(directory.glob("*/seed_*/*_binding_head.txt")):
        match = re.fullmatch(r".*?__(?P<ligand>.+)_seed_(?P<seed>\d+)"
                             r"_sample_\d+_binding_head", path.stem)
        if not match:
            raise SystemExit(f"unparseable head filename: {path}")
        out.append(dict(seed=int(match["seed"]), ligand=match["ligand"],
                        affinity=float(path.read_text().strip()),
                        structure_samples=len(list(
                            path.parent.glob("*_model.cif"))),
                        affinity_samples=len(list(
                            path.parent.glob("*_pocket.cif"))),
                        stage_runtime_s=_stage_runtime(path.parent)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=pathlib.Path,
                    default=ROOT / "scorers" / "aqaffinity" / "runs",
                    help="this branch's AQAffinity run directories")
    ap.add_argument("--legacy", type=pathlib.Path,
                    default=ROOT.parent / "aqaffinity",
                    help="the worktree holding the seed-1 aq031* runs")
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "results" / "aqaffinity" / "affinity.csv")
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="write partial arms instead of refusing; the csv is "
                         "committed, so this is off by default")
    a = ap.parse_args()

    bases = {"runs": a.runs, "legacy": a.legacy}
    rows, problems = [], []
    for target in a.targets:
        for arm, seed, where, template in SOURCES:
            directory = bases[where] / template.format(target=target)
            if not directory.is_dir():
                problems.append(f"{target} {arm} seed {seed}: no {directory}")
                continue
            found = read_run(directory)
            if not found:
                problems.append(f"{target} {arm} seed {seed}: no head values "
                                f"under {directory} (did stage 3 run?)")
                continue
            seeds_found = sorted({r["seed"] for r in found})
            if seeds_found != [seed]:
                problems.append(f"{target} {arm}: expected seed {seed}, "
                                f"directory {directory.name} contains "
                                f"{seeds_found}")
                continue
            expected = EXPECTED.get(target)
            if expected is not None and len(found) != expected:
                problems.append(f"{target} {arm} seed {seed}: {len(found)} "
                                f"head values, expected {expected}")
                continue
            samples = sorted({r["structure_samples"] for r in found})
            if len(samples) > 1:
                problems.append(f"{target} {arm} seed {seed}: ligands drew "
                                f"different numbers of structure samples "
                                f"{samples}; the arm is not internally matched")
                continue
            for record in sorted(found, key=lambda r: r["ligand"]):
                rows.append(dict(target=target, arm=arm, seed=seed,
                                 stage_runtime_s=record["stage_runtime_s"],
                                 structure_samples=record["structure_samples"],
                                 affinity_samples=record["affinity_samples"],
                                 ligand=record["ligand"],
                                 affinity=record["affinity"]))
            print(f"  {target:6s} {arm:8s} seed {seed}: {len(found)} ligands"
                  f", {samples[0]} structure samples each")

    if problems:
        print("\nincomplete:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        if not a.allow_incomplete:
            raise SystemExit("\nrefusing to overwrite a committed csv from an "
                             "incomplete set; pass --allow-incomplete if that "
                             "is really what you want")

    if not rows:
        raise SystemExit("no affinity values found at all")

    arm_order = {arm: i for i, arm in enumerate(
        dict.fromkeys(s[0] for s in SOURCES))}
    target_order = {t: i for i, t in enumerate(a.targets)}
    rows.sort(key=lambda r: (arm_order[r["arm"]], target_order[r["target"]],
                             r["seed"], r["ligand"]))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, ["target", "arm", "seed", "stage_runtime_s",
                                     "structure_samples", "affinity_samples",
                                     "ligand", "affinity"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {a.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
