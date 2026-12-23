#!/usr/bin/env python3
"""Load Boltz-2 once, then rank the same ligands at several step counts.

    nix develop . --command ../boltz2/.venv-boltz/bin/python scorers/boltz2/benchmark.py --target tyk2 --gpu 0 --seeds 1 2 3"""
import argparse
import csv
import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]

ARMS = [(200, 200, 1), (15, 200, 1), (200, 15, 1), (15, 15, 1),
        (200, 200, 5), (15, 15, 5)]


def build_yamls(target: str, out_dir: pathlib.Path) -> int:
    """One Boltz YAML per DISTINCT ligand, reusing the already-built MSA."""
    series = ROOT / "data" / "series" / target
    msa = (ROOT / "data" / "boltz2" / "msa" / f"{target}.a3m").resolve()
    if not msa.exists():
        raise SystemExit(
            f"missing MSA: {msa}\n"
            f"build it once with scorers/boltz2/build_msa.py")

    fasta = (series / "protein.fasta").read_text().splitlines()
    sequence = "".join(l for l in fasta if not l.startswith(">"))

    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    for row in csv.DictReader((series / "ligands.csv").open()):
        if not row.get("exp_dg") or row["smiles"] in seen:
            continue
        seen.add(row["smiles"])
        name = "".join(c if c.isalnum() or c in "_.-" else "_"
                       for c in row["ligand_id"])
        (out_dir / f"{name}.yaml").write_text(
            "version: 1\n"
            "sequences:\n"
            f"  - protein:\n      id: A\n      sequence: {sequence}\n"
            f"      msa: {msa}\n"
            f"  - ligand:\n      id: B\n      smiles: '{row['smiles']}'\n"
            "properties:\n"
            "  - affinity:\n      binder: B\n")
    return len(seen)


def install_resident_model():
    """Make Boltz-2's two checkpoint loads happen at most once each."""
    from boltz.model.models.boltz2 import Boltz2

    cache: dict[str, object] = {}
    load_times: dict[str, float] = {}
    original = Boltz2.load_from_checkpoint

    def cached(cls, checkpoint, *args, **kwargs):
        key = str(checkpoint)
        kind = "affinity" if "aff" in pathlib.Path(key).name else "structure"
        if key not in cache:
            t = time.perf_counter()
            cache[key] = original(checkpoint, *args, **kwargs)
            load_times[kind] = time.perf_counter() - t
            print(f"  [load] {kind} checkpoint: {load_times[kind]:.1f} s",
                  flush=True)
        else:
            model = cache[key]
            new_args = kwargs.get("predict_args")
            if new_args is not None:
                model.predict_args.update(new_args)
        return cache[key]

    Boltz2.load_from_checkpoint = classmethod(cached)
    return load_times


def score_arm(out_dir: pathlib.Path, target: str) -> tuple[float, float, int]:
    """Spearman of this arm's affinities against measured dG, plus the MAE-free sanity number: how many ligands were actually scored."""
    import csv as _csv
    from scipy.stats import spearmanr

    exp, seen = {}, set()
    series = ROOT / "data" / "series" / target
    for row in _csv.DictReader((series / "ligands.csv").open()):
        if not row.get("exp_dg") or row["smiles"] in seen:
            continue
        seen.add(row["smiles"])
        name = "".join(c if c.isalnum() or c in "_.-" else "_"
                       for c in row["ligand_id"])
        exp[name] = float(row["exp_dg"])

    pred = {}
    for path in out_dir.rglob("affinity_*.json"):
        ligand = path.stem[len("affinity_"):]
        pred[ligand] = json.loads(path.read_text())["affinity_pred_value"]

    shared = sorted(set(pred) & set(exp))
    if len(shared) < 4:
        return float("nan"), float("nan"), len(shared)
    res = spearmanr([pred[k] for k in shared], [exp[k] for k in shared])
    return float(res.statistic), float(res.pvalue), len(shared)


def other_processes_on_gpu(gpu: str) -> int:
    """Compute processes on this GPU that are not us, at this instant."""
    import os
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid",
             "--format=csv,noheader", "-i", str(gpu)],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except Exception:
        return -1
    pids = {line.strip() for line in out.splitlines() if line.strip()}
    return len(pids - {str(os.getpid())})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tyk2")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--cache", type=pathlib.Path,
                    default=(ROOT / "data" / "boltz2" / "cache").resolve())
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "scorers" / "boltz2" / "runs" / "throughput")
    ap.add_argument("--arms", default=None,
                    help="override, e.g. 200:200:1,15:15:5 as "
                         "structure:affinity:samples; the samples field may "
                         "be omitted and defaults to --diffusion-samples")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1],
                    help="run every arm once per seed, in one process, so "
                         "the checkpoints are still loaded once in total")
    ap.add_argument("--yaml-subdir", default=None,
                    help="use an already-built yaml directory instead of "
                         "building one for --target; for smoke tests")
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--diffusion-samples-affinity", type=int, default=5)
    a = ap.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")

    if a.arms:
        arms = []
        for spec in a.arms.split(","):
            parts = [int(x) for x in spec.split(":")]
            if len(parts) == 2:
                parts.append(a.diffusion_samples)
            arms.append(tuple(parts))
    else:
        arms = ARMS

    yaml_dir = a.out / "yaml" / (a.yaml_subdir or a.target)
    n = (len(list(yaml_dir.glob("*.yaml"))) if a.yaml_subdir
         else build_yamls(a.target, yaml_dir))
    print(f"{a.target}: {n} distinct ligands, {len(arms)} arms, "
          f"seeds {a.seeds}, gpu {a.gpu}\n", flush=True)

    load_times = install_resident_model()
    import torch
    from boltz.main import predict

    stem = a.target if not a.yaml_subdir else f"{a.target}_{a.yaml_subdir}"
    out_csv = ROOT / "results" / f"throughput_{stem}.csv"
    out_csv.parent.mkdir(exist_ok=True)

    rows = []
    for structure_steps, affinity_steps, samples in arms:
        for seed in a.seeds:
            tag = f"s{structure_steps}_a{affinity_steps}_x{samples}_seed{seed}"
            out_dir = a.out / a.target / tag
            print(f"[arm] seed={seed} structure={structure_steps} "
                  f"affinity={affinity_steps} samples={samples}", flush=True)

            before = dict(load_times)
            others = other_processes_on_gpu(a.gpu)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            predict.callback(
                data=str(yaml_dir), out_dir=str(out_dir), cache=str(a.cache),
                sampling_steps=structure_steps,
                sampling_steps_affinity=affinity_steps,
                diffusion_samples=samples,
                diffusion_samples_affinity=a.diffusion_samples_affinity,
                output_format="mmcif", num_workers=0, override=True,
                seed=seed,
            )
            wall = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            loaded_now = {k: v for k, v in load_times.items()
                          if k not in before}

            rho, pval, n_scored = score_arm(out_dir, a.target)
            rows.append(dict(
                target=a.target, seed=seed,
                structure_steps=structure_steps,
                affinity_steps=affinity_steps,
                structure_samples=samples,
                affinity_samples=a.diffusion_samples_affinity,
                n_ligands=n,
                n_scored=n_scored, spearman_vs_dG=round(rho, 4),
                p_value=float(f"{pval:.3g}"),
                wall_s=round(wall, 1),
                s_per_ligand=round(wall / n, 2),
                loaded_this_arm=",".join(sorted(loaded_now)) or "none",
                load_s=round(sum(loaded_now.values()), 1),
                compute_s=round(wall - sum(loaded_now.values()), 1),
                compute_s_per_ligand=round(
                    (wall - sum(loaded_now.values())) / n, 2),
                peak_mem_gb=round(peak, 2),
                gpu=a.gpu, other_procs_on_gpu=others,
            ))
            print(f"  wall {wall:.1f} s -> {wall / n:.2f} s/ligand   "
                  f"rho={rho:+.3f} (n={n_scored})   peak {peak:.1f} GB   "
                  f"loaded this arm: {rows[-1]['loaded_this_arm']}\n",
                  flush=True)

            with out_csv.open("w", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    load_total = sum(load_times.values())
    print("\nModel load, paid ONCE: "
          + ", ".join(f"{k} {v:.0f} s" for k, v in sorted(load_times.items()))
          + f"  (total {load_total:.0f} s)\n")
    print(f"{'seed':>5} {'structure':>10} {'affinity':>9} {'samples':>8} "
          f"{'s/ligand':>10} {'peak GB':>8} {'rho vs dG':>11} {'n':>4}  loaded")
    for r in rows:
        print(f"{r['seed']:>5} {r['structure_steps']:>10} "
              f"{r['affinity_steps']:>9} {r['structure_samples']:>8} "
              f"{r['compute_s_per_ligand']:>10.2f} "
              f"{r['peak_mem_gb']:>8.2f} "
              f"{r['spearman_vs_dG']:>+11.3f} {r['n_scored']:>4}"
              f"  {r['loaded_this_arm']}")
    later = [r for r in rows[1:] if r["loaded_this_arm"] != "none"]
    if later:
        print("\nWARNING: a checkpoint was loaded after the first arm, so the "
              "model was NOT resident and these timings are not what this "
              "experiment claims to measure.")
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
