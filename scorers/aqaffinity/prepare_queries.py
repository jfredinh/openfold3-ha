#!/usr/bin/env python3
"""Convert an OpenFold3 query set into the form AQAffinity's 0.3.1 validator accepts.

    python scorers/aqaffinity/prepare_queries.py --queries data/msas/tyk2/query_msa.json --out scorers/aqaffinity/queries/tyk2.json"""
import argparse
import json
import pathlib

KEEP = (
    "chain_ids",
    "molecule_type",
    "sequence",
    "smiles",
    "main_msa_file_paths",
    "template_alignment_file_path",
)


def convert_chain(chain: dict) -> dict:
    out = {}
    for key in KEEP:
        value = chain.get(key)
        if value is None:
            continue
        out[key] = value.lower() if key == "molecule_type" else value
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, type=pathlib.Path,
                    help="OpenFold3 query_msa.json (post align-msa-server)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="do NOT drop repeated ligand SMILES; only for "
                         "reproducing the pre-dedup mcl1 runs")
    a = ap.parse_args()

    src = json.loads(a.queries.read_text())
    queries = src["queries"] if "queries" in src else src

    if not a.keep_duplicates:
        seen, kept = set(), {}
        for name, q in queries.items():
            smiles = next((c["smiles"] for c in q["chains"]
                           if c.get("smiles")), None)
            if smiles is not None and smiles in seen:
                continue
            if smiles is not None:
                seen.add(smiles)
            kept[name] = q
        if len(kept) != len(queries):
            print(f"  {len(queries)} queries -> {len(kept)} distinct ligands "
                  f"({len(queries) - len(kept)} duplicate SMILES dropped)")
        queries = kept

    converted = {
        name: {"chains": [convert_chain(c) for c in q["chains"]]}
        for name, q in queries.items()
    }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"queries": converted}, indent=1))
    n_lig = sum(
        1 for q in converted.values()
        for c in q["chains"] if c.get("molecule_type") == "ligand"
    )
    print(f"wrote {a.out}: {len(converted)} queries, {n_lig} ligand chains")


if __name__ == "__main__":
    main()
