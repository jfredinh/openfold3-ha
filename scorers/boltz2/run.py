"""Run one Boltz-2 arm: a whole ligand series, one seed, one step setting."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)
OUT = ROOT / "data" / "boltz2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--sampling-steps-affinity", type=int, default=200)
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--diffusion-samples-affinity", type=int, default=5)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--threads", type=int, default=16,
                    help="cap on intra-op CPU threads (shared box)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tag = f"{args.target}__{args.arm}__seed{args.seed}"
    out_dir = OUT / "out" / tag
    done = out_dir / "DONE"
    if done.exists():
        print(f"{tag}: already done, skipping")
        return 0

    cmd = [
        str(ROOT / "scorers" / "boltz2" / ".venv" / "bin" / "boltz"), "predict",
        str(OUT / "yaml" / args.target),
        "--out_dir", str(out_dir),
        "--cache", str(OUT / "cache"),
        "--accelerator", "gpu", "--devices", "1",
        "--seed", str(args.seed),
        "--sampling_steps", str(args.sampling_steps),
        "--sampling_steps_affinity", str(args.sampling_steps_affinity),
        "--diffusion_samples", str(args.diffusion_samples),
        "--diffusion_samples_affinity", str(args.diffusion_samples_affinity),
        "--output_format", "mmcif",
        "--num_workers", "2",
        "--preprocessing-threads", "4",
    ]
    if args.dry_run:
        print(" ".join(cmd))
        return 0

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = str(args.threads)
    env["BOLTZ_CPU_THREADS"] = str(args.threads)

    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "run.log"
    t0 = time.time()
    with log.open("w") as fh:
        rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0

    n = len(list((OUT / "yaml" / args.target).glob("*.yaml")))
    meta = {
        "tag": tag, "target": args.target, "arm": args.arm, "seed": args.seed,
        "sampling_steps": args.sampling_steps,
        "sampling_steps_affinity": args.sampling_steps_affinity,
        "diffusion_samples": args.diffusion_samples,
        "diffusion_samples_affinity": args.diffusion_samples_affinity,
        "returncode": rc, "wall_s": dt, "n_jobs": n, "s_per_ligand": dt / n,
        "cpu_threads": args.threads,
    }
    (out_dir / "timing.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    if rc == 0:
        done.touch()
    return rc


if __name__ == "__main__":
    sys.exit(main())
