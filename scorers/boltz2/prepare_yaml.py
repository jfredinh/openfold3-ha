"""Build one Boltz-2 affinity YAML per ligand, reusing the cached ColabFold MSA."""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)
OUT = ROOT / "data" / "boltz2"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def main() -> None:
    index = {}
    for target in ("tyk2", "ptp1b", "mcl1"):
        lig = pd.read_csv(ROOT / "data" / "series" / target / "ligands.csv")
        fasta = (ROOT / "data" / "series" / target / "protein.fasta").read_text()
        seq = "".join(l.strip() for l in fasta.splitlines() if not l.startswith(">"))
        msa = (OUT / "msa" / f"{target}.a3m").resolve()
        assert msa.exists(), msa

        ydir = OUT / "yaml" / target
        ydir.mkdir(parents=True, exist_ok=True)
        for f in ydir.glob("*.yaml"):
            f.unlink()

        rows = []
        for smiles, grp in lig.groupby("smiles", sort=False):
            ids = list(grp.ligand_id)
            job = slug(str(ids[0]))
            (ydir / f"{job}.yaml").write_text(
                "version: 1\n"
                "sequences:\n"
                "  - protein:\n"
                "      id: A\n"
                f"      sequence: {seq}\n"
                f"      msa: {msa}\n"
                "  - ligand:\n"
                "      id: B\n"
                f"      smiles: '{smiles}'\n"
                "properties:\n"
                "  - affinity:\n"
                "      binder: B\n"
            )
            rows.append(
                {
                    "job": job,
                    "smiles": smiles,
                    "ligand_ids": ids,
                    "exp_dg": float(grp.exp_dg.iloc[0]),
                    "n_records": len(ids),
                }
            )
        index[target] = rows
        print(f"{target}: {len(lig)} records -> {len(rows)} jobs (L={len(seq)})")

    (OUT / "job_index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
