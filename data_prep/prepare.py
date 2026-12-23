#!/usr/bin/env python3
"""Pull one congeneric ligand series out of the Schrodinger FEP benchmark and turn it into the files OpenFold3 needs, then describe what we got.

    nix develop . --command uv run python data_prep/prepare.py --bench data/fep_benchmark --target tyk2 --out data/series/tyk2"""

import argparse
import csv
import json
import pathlib
import re
import shutil
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
    "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K", "ARN": "R", "TYM": "Y",
    "MSE": "M",
}


def read_protein(pdb_path):
    """One-letter sequence of the first protein chain, in residue order."""
    seq, seen, chain = [], set(), None
    for line in open(pdb_path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        resname = line[17:20].strip().upper()
        if resname not in THREE_TO_ONE:
            continue  # ligand, water or ion
        if chain is None:
            chain = line[21]
        if line[21] != chain:
            continue
        key = line[22:27]  # residue number + insertion code
        if key in seen:
            continue
        seen.add(key)
        seq.append(THREE_TO_ONE[resname])
    return "".join(seq), chain


def read_ligands(sdf_path):
    """(name, SMILES, experimental dG, heavy atom count) per SDF record."""
    out = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(sdf_path), removeHs=False)):
        if mol is None:
            print(f"  warning: SDF record {i} did not parse, skipped", file=sys.stderr)
            continue
        dg = None
        for tag in ("r_exp_dg", "exp_dg", "r_user_dg", "r_f3d_dg_expt"):
            if mol.HasProp(tag):
                dg = float(mol.GetProp(tag))
                break
        plain = Chem.RemoveHs(mol)
        out.append((mol.GetProp("_Name").strip() or f"lig{i}",
                    Chem.MolToSmiles(plain), dg, plain.GetNumHeavyAtoms()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, type=pathlib.Path,
                   help="clone of schrodinger/public_binding_free_energy_benchmark")
    p.add_argument("--set", dest="setname", default="jacs_set")
    p.add_argument("--target", required=True,
                   help="file prefix in the set, e.g. tyk2 or mcl1_extra_flips")
    p.add_argument("--out", required=True, type=pathlib.Path)
    a = p.parse_args()

    src = a.bench / "fep_benchmark_inputs" / "structure_inputs" / a.setname
    sdf = src / f"{a.target}_ligands.sdf"
    pdb = src / f"{a.target}_protein.pdb"
    if not sdf.exists():
        sys.exit(f"no such target: {sdf}\navailable: " + ", ".join(
            sorted(x.name[: -len("_ligands.sdf")] for x in src.glob("*_ligands.sdf"))))

    a.out.mkdir(parents=True, exist_ok=True)
    sequence, chain = read_protein(pdb)
    (a.out / "protein.fasta").write_text(f">{a.target}|chain_{chain}\n{sequence}\n")

    ligands = read_ligands(sdf)
    with open(a.out / "ligands.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "smiles", "exp_dg"])
        for name, smiles, dg, _ in ligands:
            w.writerow([name, smiles, "" if dg is None else dg])

    refdir = a.bench / "21_4_results" / "ligand_predictions" / a.setname
    refs = sorted(refdir.glob(f"{a.target}*_out.csv")) if refdir.exists() else []
    if refs:
        shutil.copy(refs[0], a.out / "fep_reference.csv")

    queries = {}
    for name, smiles, _, _ in ligands:
        key = f"{a.out.name}__{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
        queries[key] = {"chains": [
            {"molecule_type": "protein", "chain_ids": "A", "sequence": sequence},
            {"molecule_type": "ligand", "chain_ids": "L", "smiles": smiles,
             "ligand_name": "LIG"},
        ]}
    (a.out / "queries.json").write_text(json.dumps({"queries": queries}, indent=2))

    smiles = {s for _, s, _, _ in ligands}
    print(f"{a.target}: chain {chain}, {len(sequence)} residues, "
          f"{len(ligands)} records ({len(smiles)} distinct SMILES), "
          f"FEP+ {'yes' if refs else 'not shipped'}")
    print(f"  wrote {a.out}/ ({len(queries)} queries)  "
          f"next: data_prep/show.py")


if __name__ == "__main__":
    main()
