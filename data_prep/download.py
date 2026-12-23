#!/usr/bin/env python3
"""This IS OpenFold3's setup, together with pyproject.toml.

    nix develop . --command uv run python data_prep/download.py"""
import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

BENCHMARK_URL = ("https://github.com/schrodinger/"
                 "public_binding_free_energy_benchmark.git")
CHECKPOINT = "of3-ob-2025-06-30-174k.pt"


def run(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def fetch_benchmark(dest: pathlib.Path) -> None:
    """Schrodinger's public binding free energy benchmark."""
    if dest.exists():
        print(f"benchmark already at {dest}")
        return
    print(f"==> cloning the benchmark into {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", BENCHMARK_URL, str(dest)])


def fetch_checkpoint(cache: pathlib.Path) -> None:
    """OpenFold3's OpenBind weights, through OpenFold3's own downloader."""
    if (cache / CHECKPOINT).exists():
        print(f"checkpoint already at {cache / CHECKPOINT}")
        return
    print(f"==> fetching {CHECKPOINT} (2.3 GB) into {cache}")
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENFOLD_CACHE=str(cache))
    run(["setup_openfold", "--download-weights"], env=env)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", type=pathlib.Path,
                   default=ROOT / "data" / "fep_benchmark")
    p.add_argument("--cache", type=pathlib.Path,
                   default=ROOT / "data" / "openfold3_cache")
    p.add_argument("--skip-weights", action="store_true",
                   help="data only; useful when re-running the analysis on a "
                        "machine that will never call the model")
    a = p.parse_args()

    fetch_benchmark(a.benchmark)
    if not a.skip_weights:
        fetch_checkpoint(a.cache)

    print("\nnext: data_prep/prepare.py  (stage 2 — benchmark to ligand series)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
