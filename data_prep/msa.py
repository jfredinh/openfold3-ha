#!/usr/bin/env python3
"""nix develop ."""
import argparse
import csv
import hashlib
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TARGETS = ["tyk2", "ptp1b", "mcl1"]


def sequence_of(series: pathlib.Path, target: str) -> str:
    fasta = (series / target / "protein.fasta").read_text().splitlines()
    return "".join(line for line in fasta if not line.startswith(">"))


def digest(sequences) -> tuple[int, str]:
    """(depth, content hash) of an alignment, independent of order and format."""
    rows = sorted(
        "".join(c for c in str(s) if not c.islower()).upper()
        for s in sequences if str(s).strip())
    rows = [r for r in rows if r.replace("-", "")]
    h = hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]
    return len(rows), h


def openfold_alignment(msas: pathlib.Path, target: str, seq_hash: str):
    npz = msas / target / "main" / f"{seq_hash}.npz"
    if not npz.exists():
        return None
    payload = np.load(npz, allow_pickle=True)["colabfold_main"].item()
    return ["".join(row) for row in payload["msa"]]


def boltz_alignment(msas: pathlib.Path, target: str):
    a3m = msas / target / "boltz.a3m"
    if not a3m.exists():
        return None
    return [ln for ln in a3m.read_text().splitlines() if not ln.startswith(">")]


def fetch(series: pathlib.Path, msas: pathlib.Path, target: str) -> None:
    """Ask ColabFold for this target's alignment and write OpenFold3's cache."""
    from openfold3.core.data.tools.colabfold_msa_server import (
        add_msa_paths_to_iqs, collect_colabfold_msa_data)
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet)

    queries = series / target / "queries.json"
    if not queries.exists():
        sys.exit(f"{queries} missing -- run data_prep/prepare.py first")

    print(f"  {target}: querying the ColabFold MSA server (network, "
          f"rate-limited) ...", flush=True)
    iqs = InferenceQuerySet.model_validate_json(queries.read_text())
    mapper = collect_colabfold_msa_data(iqs)
    out = msas / target
    out.mkdir(parents=True, exist_ok=True)
    iqs = add_msa_paths_to_iqs(iqs, mapper, out)
    (out / "query_msa.json").write_text(iqs.model_dump_json(indent=4))
    print(f"  {target}: wrote {out}/query_msa.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=pathlib.Path, default=ROOT / "data" / "series")
    p.add_argument("--msas", type=pathlib.Path, default=ROOT / "data" / "msas")
    p.add_argument("--targets", nargs="*", default=TARGETS)
    p.add_argument("--fetch", action="store_true",
                   help="build any MISSING alignment. Needs network; the "
                        "public server is rate-limited. Never refetches a "
                        "target whose cache is already present.")
    p.add_argument("--out", type=pathlib.Path,
                   default=ROOT / "results" / "msa_fingerprints.csv")
    a = p.parse_args()

    rows = []
    for target in a.targets:
        seq = sequence_of(a.series, target)
        from openfold3.core.data.tools.colabfold_msa_server import \
            get_sequence_hash
        seq_hash = get_sequence_hash(seq)

        of3 = openfold_alignment(a.msas, target, seq_hash)
        if of3 is None:
            if a.fetch:
                fetch(a.series, a.msas, target)
                of3 = openfold_alignment(a.msas, target, seq_hash)
            else:
                print(f"  {target}: NO CACHE -- pass --fetch to build it")
        boltz = boltz_alignment(a.msas, target)

        of3_depth, of3_hash = digest(of3) if of3 else (0, "")
        bz_depth, bz_hash = digest(boltz) if boltz else (0, "")
        rows.append(dict(
            target=target, residues=len(seq), sequence_hash=seq_hash[:16],
            openfold3_depth=of3_depth, openfold3_hash=of3_hash,
            boltz2_depth=bz_depth, boltz2_hash=bz_hash,
            same_evidence=bool(of3 and boltz and of3_hash == bz_hash)))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nDo both models see the same alignment?\n")
    header = (f"{'target':8} {'residues':>8} {'OF3 depth':>10} "
              f"{'Boltz depth':>12} {'same evidence':>14}")
    print(header)
    print("-" * len(header))
    for r in rows:
        verdict = ("yes" if r["same_evidence"] else
                   "NO" if r["openfold3_depth"] and r["boltz2_depth"] else
                   "(incomplete)")
        print(f"{r['target']:8} {r['residues']:>8} {r['openfold3_depth']:>10} "
              f"{r['boltz2_depth']:>12} {verdict:>14}")

    disagree = [r["target"] for r in rows
                if r["openfold3_depth"] and r["boltz2_depth"]
                and not r["same_evidence"]]
    if disagree:
        print(f"\nMISMATCH on {', '.join(disagree)}. The two models are being "
              f"given different evidence, so any cross-model comparison on "
              f"those targets is confounded. Rebuild boltz.a3m with "
              f"scorers/boltz2/build_msa.py.")
    print(f"\nwrote {a.out}")
    print("next: scorers/*/setup.sh, then scorers/openfold3/run.py")


if __name__ == "__main__":
    main()
