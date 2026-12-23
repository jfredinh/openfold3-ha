"""Rank stability of each Boltz-2 arm against the 200-step reference arm."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]   # repository root (scorers/boltz2/..)
RES = ROOT / "results" / "boltz2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="affinity_pred_value")
    ap.add_argument("--ref-arm", default="base")
    args = ap.parse_args()

    df = pd.read_csv(RES / "scores.csv")
    rows = []
    for target, g in df.groupby("target"):
        ref = g[g.arm == args.ref_arm]
        if ref.empty:
            continue
        ref_w = ref.pivot_table(index="job", columns="seed", values=args.score)
        ref_mean = ref_w.mean(axis=1)

        for arm, ga in g.groupby("arm"):
            w = ga.pivot_table(index="job", columns="seed", values=args.score)
            w = w.reindex(ref_w.index)
            vals = []
            for s in w.columns:
                if arm == args.ref_arm:
                    others = [c for c in ref_w.columns if c != s]
                    target_rank = ref_w[others].mean(axis=1)   # leave-one-out
                else:
                    target_rank = ref_mean
                vals.append(spearmanr(w[s], target_rank).statistic)
            vals = np.array(vals)
            rows.append({
                "target": target, "arm": arm, "score": args.score,
                "n": len(w), "n_seeds": len(vals),
                "stability_mean": vals.mean(),
                "stability_sd": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                "stability_min": vals.min(),
                "steps": ga.sampling_steps.iloc[0],
                "steps_aff": ga.sampling_steps_affinity.iloc[0],
                "s_per_ligand": ga.s_per_ligand.mean(),
                "is_floor": arm == args.ref_arm,
            })

    out = pd.DataFrame(rows).sort_values(["target", "steps", "steps_aff"])
    out.to_csv(RES / f"stability_{args.score}.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
