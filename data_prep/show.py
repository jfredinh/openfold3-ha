#!/usr/bin/env python3
"""nix develop . --command uv run python data_prep/show.py"""
import argparse
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGETS = ["tyk2", "ptp1b", "mcl1"]


def fep_names(fep: pd.DataFrame) -> set:
    """FEP+ ligand names, with the `<id> flip` alias folded onto `<id>`."""
    names = {}
    for raw in fep["Ligand name"].astype(str):
        names.setdefault(raw, raw)
    for raw in list(names):
        base = re.sub(r"[ _]flip$", "", raw)
        if base != raw:
            names.setdefault(base, raw)
    return set(names)


def describe(series_dir: pathlib.Path, target: str) -> dict:
    d = series_dir / target
    ligands = pd.read_csv(d / "ligands.csv")
    measured = ligands.dropna(subset=["exp_dg"])
    distinct = measured.drop_duplicates("smiles")

    fasta = (d / "protein.fasta").read_text().splitlines()
    sequence = "".join(line for line in fasta if not line.startswith(">"))

    fep_path = d / "fep_reference.csv"
    n_fep = 0
    if fep_path.exists():
        fep = pd.read_csv(fep_path).dropna(subset=["Pred. dG (kcal/mol)"])
        names = fep_names(fep)
        n_fep = sum(1 for x in distinct.ligand_id.astype(str) if x in names)

    return dict(
        target=target,
        residues=len(sequence),
        records=len(ligands),
        compounds=len(distinct),
        duplicates=len(measured) - len(distinct),
        dg_min=measured.exp_dg.min(),
        dg_max=measured.exp_dg.max(),
        dg_spread=measured.exp_dg.max() - measured.exp_dg.min(),
        fep_covered=n_fep,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=pathlib.Path, default=ROOT / "data" / "series")
    p.add_argument("--targets", nargs="*", default=TARGETS)
    p.add_argument("--out", type=pathlib.Path,
                   default=ROOT / "results" / "dataset.csv")
    a = p.parse_args()

    rows = [describe(a.series, t) for t in a.targets]
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print("The three congeneric series\n")
    header = (f"{'target':8} {'residues':>8} {'records':>8} {'compounds':>10} "
              f"{'dupes':>6} {'measured dG (kcal/mol)':>26} {'FEP+':>6}")
    print(header)
    print("-" * len(header))
    for r in rows:
        dg = f"{r['dg_min']:.2f} to {r['dg_max']:.2f}  (spread {r['dg_spread']:.2f})"
        print(f"{r['target']:8} {r['residues']:>8} {r['records']:>8} "
              f"{r['compounds']:>10} {r['duplicates']:>6} {dg:>26} "
              f"{r['fep_covered']:>6}")

    total = sum(r["compounds"] for r in rows)
    print(f"\n{total} distinct compounds across {len(rows)} unrelated targets, "
          f"every one with a MEASURED binding free energy.")
    for r in rows:
        if r["duplicates"]:
            print(f"  {r['target']}: {r['records']} records are "
                  f"{r['compounds']} distinct compounds -- "
                  f"{r['duplicates']} are alternative poses of a molecule "
                  f"already in the set, with identical SMILES and identical "
                  f"measured affinity. We deduplicate.")
        if r["fep_covered"] < r["compounds"]:
            print(f"  {r['target']}: FEP+ covers {r['fep_covered']} of "
                  f"{r['compounds']}, so the three-way comparison uses those "
                  f"{r['fep_covered']}.")
    print(f"\nwrote {a.out}")
    print("next: data_prep/msa.py  (stage 4 — the alignments)")


if __name__ == "__main__":
    main()
