#!/usr/bin/env python3
"""Put the 200-, 15- and 10-step schedules on one axis, and show the cliff.

    nix develop . --command uv run python figures/schedule_compare.py --series data/series/tyk2 --ligand jmc_23 --npz 200:results/_traj/tyk2_200steps.npz 15:results/_traj/tyk2_15steps.npz 10:results/_traj/tyk2_10steps.npz"""
import argparse
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIGAND_CHAIN = "L"


def _sigma(d):
    """The per-step noise level, from whichever key the npz carries."""
    if "sigma_out" in d.files:
        _sigma.key = "sigma_out"
        return d["sigma_out"]
    _sigma.key = "sigma_in"
    return d["sigma_in"]


_sigma.key = "sigma_out"

def kabsch(mobile, fixed):
    """Rotation+translation putting `mobile` onto `fixed` (both [N, 3])."""
    mc, fc = mobile.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (fixed - fc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, fc - rot @ mc


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}


def read_crystal_ca(pdb_path):
    """CA coordinates and the one-letter sequence, in file order."""
    xyz, seq = [], []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            xyz.append((float(line[30:38]), float(line[38:46]),
                        float(line[46:54])))
            seq.append(THREE_TO_ONE.get(line[17:20].strip(), "X"))
    return np.asarray(xyz, dtype=np.float64), "".join(seq)


def align_residues(pred_seq, xtal_seq, min_ratio=0.95):
    """Index arrays pairing predicted residues with crystal residues."""
    import difflib

    sm = difflib.SequenceMatcher(None, pred_seq, xtal_seq, autojunk=False)
    if sm.ratio() < min_ratio:
        raise SystemExit(
            f"sequence identity {sm.ratio():.3f} below {min_ratio}: the "
            f"crystal and the prediction are not the same protein")
    pred_idx, xtal_idx = [], []
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            pred_idx.append(block.a + k)
            xtal_idx.append(block.b + k)
    return np.asarray(pred_idx), np.asarray(xtal_idx)


def read_sdf_ligand(sdf_path, name):
    """Heavy-atom coordinates and elements for one named ligand in an SDF."""
    for block in sdf_path.read_text().split("$$$$"):
        lines = block.strip("\n").split("\n")
        if not lines or lines[0].strip() != name:
            continue
        n_atoms = int(lines[3][0:3])
        xyz, els = [], []
        for i in range(n_atoms):
            row = lines[4 + i]
            el = row[31:34].strip()
            if el == "H":                      # heavy atoms only
                continue
            xyz.append((float(row[0:10]), float(row[10:20]), float(row[20:30])))
            els.append(el.upper())
        return np.asarray(xyz, dtype=np.float64), np.asarray(els)
    raise SystemExit(f"ligand {name!r} not found in {sdf_path}")


def assigned_rmsd(pred, pred_el, ref, ref_el):
    """RMSD over the best element-preserving assignment (a LOWER bound)."""
    from scipy.optimize import linear_sum_assignment

    cost = np.linalg.norm(pred[:, None, :] - ref[None, :, :], axis=-1) ** 2
    forbidden = pred_el[:, None] != ref_el[None, :]
    cost = np.where(forbidden, 1e9, cost)
    rows, cols = linear_sum_assignment(cost)
    paired = cost[rows, cols]
    if paired.max() >= 1e9:                     # element multisets disagree
        return float("nan")
    return float(np.sqrt(paired.mean()))


def curves(npz_path, series, ligand):
    """Per-step ligand RMSD to the crystal, for both x0 and the iterate."""
    d = np.load(npz_path, allow_pickle=False)
    chain, name = d["chain_id"], d["atom_name"]
    lig = chain == LIGAND_CHAIN
    ca = (chain != LIGAND_CHAIN) & (name == "CA")
    pred_el = np.char.upper(d["element"][lig])

    xtal_ca_all, xtal_seq = read_crystal_ca(series / "protein.pdb")
    pred_seq = "".join(THREE_TO_ONE.get(r, "X") for r in d["res_name"][ca])
    pred_sel, xtal_sel = align_residues(pred_seq, xtal_seq)
    xtal_ca = xtal_ca_all[xtal_sel]
    xtal_lig, xtal_el = read_sdf_ligand(series / "ligands.sdf", ligand)
    centre = xtal_ca.mean(0)
    xtal_lig_c = xtal_lig - centre
    ca_idx = np.flatnonzero(ca)[pred_sel]

    def frame(coords):
        rot, t = kabsch(coords[ca_idx], xtal_ca)
        return (coords @ rot.T + t) - centre

    out = {"sigma": np.asarray(_sigma(d), dtype=float)}
    for key in ("denoised", "iterate"):
        vals = []
        for i in range(len(d["step"])):
            moved = frame(d[key][i].astype(np.float64))
            vals.append(assigned_rmsd(moved[lig], pred_el, xtal_lig_c, xtal_el))
        out[key] = np.asarray(vals)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--series", required=True, type=pathlib.Path)
    p.add_argument("--ligand", required=True)
    p.add_argument("--npz", nargs="+", required=True,
                   help="STEPS:path entries, e.g. 200:results/_traj/a.npz")
    p.add_argument("--out", default=str(ROOT / "results" / "schedule_compare.png"))
    p.add_argument("--floor", type=float, default=None,
                   help="this target's sample-to-sample pose floor (A). Read "
                        "from results/<target>/pose_rmsd.csv when omitted; "
                        "pass it only to override.")
    a = p.parse_args()

    if a.floor is None:
        pose = ROOT / "results" / a.series.name / "pose_rmsd.csv"
        if pose.exists():
            import pandas as _pd
            _d = _pd.read_csv(pose)
            _self = _d[(_d.kind == "200step_self") & (_d.steps == 200)]
            if len(_self):
                a.floor = float(_self.rmsd.median())
        if a.floor is None:
            raise SystemExit(
                f"no pose floor for {a.series.name}: run\n"
                f"  analysis/pose_rmsd.py --results results/{a.series.name}\n"
                f"or pass --floor explicitly. Refusing to guess, because the "
                f"band is labelled as a measurement.")
        print(f"  pose floor for {a.series.name}: {a.floor:.4f} A "
              f"(from {pose})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for item in a.npz:
        steps, _, path = item.partition(":")
        runs[int(steps)] = curves(pathlib.Path(path), a.series, a.ligand)
        print(f"{steps:>4} steps: final x0 {runs[int(steps)]['denoised'][-1]:.2f} A, "
              f"final iterate {runs[int(steps)]['iterate'][-1]:.2f} A")

    colour = {200: "#2a78d6", 15: "#1baf7a", 10: "#d1342f"}
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), facecolor="white",
                             sharey=True)

    for ax, key, title in (
            (axes[0], "denoised",
             "Does the model know the answer?\n(its estimate of the finished structure)"),
            (axes[1], "iterate",
             "Did the integration land on it?\n(the state the sampler carries — the output)")):
        for steps in sorted(runs, reverse=True):
            r = runs[steps]
            ax.plot(r["sigma"], r[key], "-o", ms=3.5, lw=1.8,
                    color=colour.get(steps, "0.4"), label=f"{steps} steps")
            ax.plot(r["sigma"][-1], r[key][-1], "o", ms=11, mfc="none",
                    mec=colour.get(steps, "0.4"), mew=2.0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.invert_xaxis()          # the run proceeds left to right
        ax.axhspan(0, a.floor, color="0.88", zorder=0)
        ax.set_xlabel("noise level $\\sigma$ (Å)  —  the run proceeds this way →")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(alpha=0.3, which="both")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("ligand RMSD to the crystal (Å)")
    axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    axes[0].text(0.02, 0.055, f"{a.floor:.2f} Å — two samples of the same model",
                 transform=axes[0].transAxes, fontsize=7.5, color="0.35")
    axes[1].text(0.98, 0.95,
                 "open circles = what you actually get",
                 transform=axes[1].transAxes, fontsize=8, color="0.3",
                 ha="right", va="top")

    fig.suptitle("Same ligand, three step budgets, plotted against the noise "
                 "level they share", fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out, dpi=150, facecolor="white")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
