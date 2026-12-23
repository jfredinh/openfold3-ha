#!/usr/bin/env python3
"""How far does the ligand move when we cut the step count?

    nix develop . --command uv run python analysis/pose_rmsd.py --results results/tyk2"""

import argparse
import itertools
import json
import pathlib
import re

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pandas as pd
from rdkit import Chem

LIGAND_CHAIN = "L"
BOND_TYPES = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
              "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}


def read_pose(path):
    """(protein CA atoms, ligand atoms, ligand graph symmetries) from a CIF."""
    cif = pdbx.CIFFile.read(str(path))
    atoms = pdbx.get_structure(cif, model=1)
    ca = atoms[(atoms.atom_name == "CA") & (atoms.chain_id != LIGAND_CHAIN)]
    ligand = atoms[atoms.chain_id == LIGAND_CHAIN]
    return ca, ligand, symmetries(cif, list(ligand.atom_name))


def symmetries(cif, atom_names):
    """Atom index permutations that map the ligand onto itself."""
    bonds = cif.block.get("chem_comp_bond")
    if bonds is None:
        return [tuple(range(len(atom_names)))]
    index = {name: i for i, name in enumerate(atom_names)}
    mol = Chem.RWMol()
    for name in atom_names:
        element = "".join(c for c in name if c.isalpha()).capitalize()
        mol.AddAtom(Chem.Atom(element if element in
                              ("Cl", "Br", "Si", "Se", "Fe", "Zn", "Mg", "Mn")
                              else element[0]))
    seen = set()
    for a, b, order in zip(bonds["atom_id_1"].as_array(str),
                           bonds["atom_id_2"].as_array(str),
                           bonds["value_order"].as_array(str), strict=True):
        if a in index and b in index:
            pair = tuple(sorted((index[a], index[b])))
            if pair not in seen:
                seen.add(pair)
                mol.AddBond(*pair, BOND_TYPES.get(order, Chem.BondType.SINGLE))
    mol = mol.GetMol()
    Chem.SanitizeMol(mol, catchErrors=True)
    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False,
                                      maxMatches=20000)
    return list(matches) or [tuple(range(len(atom_names)))]


def ligand_rmsd(path_a, path_b):
    """Symmetry-corrected ligand RMSD after superimposing on the protein."""
    ca_a, lig_a, perms = read_pose(path_a)
    ca_b, lig_b, _ = read_pose(path_b)
    if len(ca_a) != len(ca_b) or len(lig_a) != len(lig_b):
        return None
    transform = struc.superimpose(ca_a, ca_b)
    transform = transform[1] if isinstance(transform, tuple) else transform
    x, y = lig_a.coord, transform.apply(lig_b).coord
    return min(float(np.sqrt(((x - y[list(p)]) ** 2).sum(axis=1).mean()))
               for p in perms)


def best_sample(seed_dir):
    """The CIF of the sample OpenFold3 itself ranks first for this ligand."""
    best, best_score = None, -np.inf
    for conf in sorted(seed_dir.glob("*_confidences_aggregated.json")):
        score = json.loads(conf.read_text())["sample_ranking_score"]
        if score > best_score:
            best, best_score = conf, score
    return None if best is None else pathlib.Path(
        str(best).replace("_confidences_aggregated.json", "_model.cif"))


def seed_dirs(run):
    """{query name: the one seed_N directory inside it} for a run."""
    return {d.parent.name: d
            for d in sorted(run.rglob("seed_*")) if d.is_dir()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, type=pathlib.Path,
                   help="one target's results directory")
    a = p.parse_args()

    runs = {}  # (steps, seed) -> run directory
    for run in sorted(a.results.glob("steps*_seed*")):
        m = re.fullmatch(r"steps(\d+)_seed(\d+)", run.name)
        if m:
            runs[(int(m[1]), int(m[2]))] = run

    rows = []
    for (steps, seed), run in runs.items():
        reference = runs.get((200, seed))
        if reference is None:
            continue
        for query, seed_dir in seed_dirs(run).items():
            ref_dir = seed_dirs(reference).get(query)
            if ref_dir is None:
                continue
            if steps == 200:
                cifs = sorted(seed_dir.glob("*_model.cif"))
                pairs = [(x, y) for x, y in itertools.combinations(cifs, 2)]
                kind = "200step_self"
            else:
                pairs = [(best_sample(ref_dir), best_sample(seed_dir))]
                kind = "vs_200step"
            for x, y in pairs:
                if x is None or y is None:
                    continue
                r = ligand_rmsd(x, y)
                if r is not None:
                    rows.append(dict(steps=steps, seed=seed, query=query,
                                     kind=kind, rmsd=r))
        print(f"  steps{steps}_seed{seed}: {len(rows)} comparisons so far",
              flush=True)

    out = a.results / "pose_rmsd.csv"
    if not rows:
        raise SystemExit(f"no comparable runs found under {a.results}; not overwriting {out}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    print(pd.DataFrame(rows).groupby(["kind", "steps"]).rmsd.median()
          .to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
