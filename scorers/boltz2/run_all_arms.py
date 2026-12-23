"""Serial launcher for the Boltz-2 matrix. One job at a time, one GPU."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["tyk2", "ptp1b", "mcl1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--arms", nargs="+", default=["base:200:200"])
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = [(t, a, s) for t in args.targets for a in args.arms for s in args.seeds]
    print(f"{len(jobs)} jobs")
    t0 = time.time()
    fail = 0
    for i, (target, arm, seed) in enumerate(jobs, 1):
        name, steps, steps_aff = arm.split(":")
        cmd = [sys.executable, "-I", str(ROOT / "scorers" / "boltz2" / "run.py"),
               "--target", target, "--seed", str(seed), "--arm", name,
               "--sampling-steps", steps, "--sampling-steps-affinity", steps_aff,
               "--gpu", args.gpu, "--threads", str(args.threads)]
        if args.dry_run:
            cmd.append("--dry-run")
        print(f"[{i}/{len(jobs)}] {target} {name} seed{seed} "
              f"(elapsed {time.time() - t0:.0f}s)", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            fail += 1
            print(f"  FAILED rc={rc}", flush=True)
    print(f"done in {time.time() - t0:.0f}s, {fail} failures")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
