"""Gather every Boltz-2 affinity JSON into results/boltz2/scores.csv."""
import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)
OUT = ROOT / "data" / "boltz2"
RES = ROOT / "results" / "boltz2"

# Boltz-2's post-hoc MW correction: scores.csv holds this derived value, not the raw output.
MODEL_COEF, MW_COEF, BIAS = 1.03525938, -0.59992683, 2.83288489


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    index = json.loads((OUT / "job_index.json").read_text())
    job_meta = {
        (t, r["job"]): r for t, rows in index.items() for r in rows
    }
    mw = {}

    rows = []
    for tag_dir in sorted((OUT / "out").glob("*")):
        tjson = tag_dir / "timing.json"
        if not (tag_dir / "DONE").exists() or not tjson.exists():
            continue
        meta = json.loads(tjson.read_text())
        if meta["target"] not in index:
            print(f"skipping {tag_dir.name}: target {meta['target']!r} is not in job_index.json")
            continue
        for aff in tag_dir.rglob("affinity_*.json"):
            job = aff.name[len("affinity_"):-len(".json")]
            d = json.loads(aff.read_text())
            jm = job_meta[(meta["target"], job)]
            smi = jm["smiles"]
            if smi not in mw:
                mw[smi] = Descriptors.MolWt(Chem.MolFromSmiles(smi))
            rec = {
                "target": meta["target"], "arm": meta["arm"], "seed": meta["seed"],
                "sampling_steps": meta["sampling_steps"],
                "sampling_steps_affinity": meta["sampling_steps_affinity"],
                "job": job, "smiles": smi, "exp_dg": jm["exp_dg"],
                "n_records": jm["n_records"], "mw": mw[smi],
                "s_per_ligand": meta["s_per_ligand"],
                "wall_s": meta["wall_s"],
                "cpu_threads": meta.get("cpu_threads"),
            }
            rec.update(d)
            rec["affinity_pred_value_mw"] = (
                MODEL_COEF * d["affinity_pred_value"] + MW_COEF * mw[smi] ** 0.3 + BIAS
            )
            rows.append(rec)

    if not rows:
        raise SystemExit(f"no affinity records found under {OUT / 'out'}; "
                         f"not overwriting {RES / 'scores.csv'}")
    df = pd.DataFrame(rows)
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / "scores.csv", index=False)
    print(f"{len(df)} affinity records -> {RES / 'scores.csv'}")
    if len(df):
        print(df.groupby(["target", "arm", "seed"]).size().to_string())


if __name__ == "__main__":
    main()
