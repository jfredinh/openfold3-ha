"""Merge cached ColabFold a3m shards into one Boltz-compatible a3m per target."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)
SHARDS = ["uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"]


def read_shard(p: Path) -> list[str]:
    raw = p.read_text(errors="replace").replace("\x00", "")
    return [ln for ln in raw.splitlines() if ln.strip()]


def main() -> None:
    out_dir = ROOT / "data" / "boltz2" / "msa"
    out_dir.mkdir(parents=True, exist_ok=True)
    for target in ("tyk2", "ptp1b", "mcl1"):
        src = ROOT / "data" / "msas" / target / "raw" / "main"
        fasta = (ROOT / "data" / "series" / target / "protein.fasta").read_text()
        query = "".join(l.strip() for l in fasta.splitlines() if not l.startswith(">"))

        lines, n = [], 0
        for shard in SHARDS:
            p = src / shard
            if not p.exists():
                print(f"  {target}: shard {shard} missing, skipped")
                continue
            sl = read_shard(p)
            n += sum(1 for ln in sl if ln.startswith(">"))
            lines.extend(sl)

        hdrs = [i for i, ln in enumerate(lines) if ln.startswith(">")]
        first_seq = lines[hdrs[0] + 1]
        assert first_seq == query, f"{target}: a3m query != protein.fasta"

        out = out_dir / f"{target}.a3m"
        out.write_text("\n".join(lines) + "\n")
        kept = len({ln for ln in lines if not ln.startswith(">")})
        print(f"{target}: {n} raw seqs -> {kept} unique, L={len(query)} -> {out}")


if __name__ == "__main__":
    sys.exit(main())
