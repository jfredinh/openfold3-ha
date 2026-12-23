#!/usr/bin/env python3
"""Animate what the model believes the answer is, at every denoising step.

    nix develop . --command uv run python figures/trajectory.py results/_traj/tyk2_200steps.npz --series data/series/tyk2 --ligand jmc_23"""
import argparse
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIGAND_CHAIN = "L"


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


def _sigma(d):
    """The per-step noise level, from whichever key the npz carries."""
    if "sigma_out" in d.files:
        _sigma.key = "sigma_out"
        return d["sigma_out"]
    _sigma.key = "sigma_in"
    return d["sigma_in"]


_sigma.key = "sigma_out"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=pathlib.Path)
    p.add_argument("--series", required=True, type=pathlib.Path,
                   help="data/series/<target>, holding protein.pdb + ligands.sdf")
    p.add_argument("--ligand", required=True,
                   help="ligand_id as named in ligands.sdf, e.g. jmc_23")
    p.add_argument("--out", default=str(RESULTS / "trajectory.gif"))
    p.add_argument("--csv", default=str(RESULTS / "trajectory_convergence.csv"))
    p.add_argument("--frames", type=int, default=80)
    p.add_argument("--fps", type=int, default=4)
    p.add_argument("--x", choices=("step", "sigma"), default="step",
                   help="x-axis quantity. step (default) is the raw index, "
                        "evenly spaced and easiest to read for one run. "
                        "sigma is the noise level, the axis every step budget "
                        "shares, so two budgets of different lengths line up "
                        "-- use it when comparing them.")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    d = np.load(a.npz, allow_pickle=False)
    chain, name, element = d["chain_id"], d["atom_name"], d["element"]
    final = d["final"].astype(np.float64)
    lig = chain == LIGAND_CHAIN
    ca = (chain != LIGAND_CHAIN) & (name == "CA")
    pred_el = np.char.upper(element[lig])

    xtal_ca_all, xtal_seq = read_crystal_ca(a.series / "protein.pdb")
    pred_seq = "".join(THREE_TO_ONE.get(r, "X") for r in d["res_name"][ca])
    pred_sel, xtal_sel = align_residues(pred_seq, xtal_seq)
    if len(pred_sel) != len(pred_seq) or len(xtal_ca_all) != len(xtal_seq):
        print(f"[align] crystal {len(xtal_seq)} residues, predicted "
              f"{len(pred_seq)}, {len(pred_sel)} aligned")
    xtal_ca = xtal_ca_all[xtal_sel]
    xtal_lig, xtal_el = read_sdf_ligand(a.series / "ligands.sdf", a.ligand)

    n = len(d["step"])
    idx = sorted(set(np.unique(np.round(
        np.geomspace(1, n, a.frames)).astype(int) - 1).tolist()))

    centre = xtal_ca.mean(0)
    xtal_ca_c, xtal_lig_c = xtal_ca - centre, xtal_lig - centre
    lim = np.abs(np.vstack([xtal_ca_c, xtal_lig_c])).max() * 1.05

    ca_idx = np.flatnonzero(ca)[pred_sel]      # aligned CA, predicted frame

    def to_crystal_frame(coords):
        """Superimpose on the crystal using the PROTEIN, then centre."""
        rot, t = kabsch(coords[ca_idx], xtal_ca)
        return (coords @ rot.T + t) - centre

    rows = []
    for i in range(n):
        est = to_crystal_frame(d["denoised"][i].astype(np.float64))
        rows.append(dict(
            step=int(d["step"][i]) + 1,
            sigma=float(_sigma(d)[i]),
            ca_rmsd_crystal=float(np.sqrt(
                ((est[ca_idx] - xtal_ca_c) ** 2).sum(1).mean())),
            ligand_rmsd_crystal=assigned_rmsd(
                est[lig], pred_el, xtal_lig_c, xtal_el),
            ligand_rmsd_final=float(np.sqrt(
                ((to_crystal_frame(final)[lig] - est[lig]) ** 2).sum(1).mean())),
        ))

    import csv as _csv
    with open(a.csv, "w", newline="") as fh:
        w = _csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.csv}")

    steps = np.array([r["step"] for r in rows])
    xt = np.array([r["ligand_rmsd_crystal"] for r in rows])
    cax = np.array([r["ca_rmsd_crystal"] for r in rows])
    sf = np.array([r["ligand_rmsd_final"] for r in rows])
    d_lig = xt[0] - xt
    d_ca = cax[0] - cax
    print(f"ligand RMSD to crystal: step 1 = {xt[0]:.2f} A, "
          f"final = {xt[-1]:.2f} A, min = {np.nanmin(xt):.2f} A")

    floor = None
    pose_csv = RESULTS / a.series.name / "pose_rmsd.csv"
    if pose_csv.exists():
        import pandas as _pd
        _d = _pd.read_csv(pose_csv)
        _self = _d[(_d.kind == "200step_self") & (_d.steps == 200)]
        if len(_self):
            floor = float(_self.rmsd.median())
    if floor is None:
        print(f"  no pose floor for {a.series.name}: run "
              f"analysis/pose_rmsd.py --results results/{a.series.name}; "
              f"drawing no band rather than borrowing another target's")

    ground = np.concatenate([xt[np.isfinite(xt)], cax[np.isfinite(cax)]])
    lo = max(min([ground.min()] + ([floor] if floor else [])) * 0.70, 1e-3)
    hi = max([ground.max(), np.nanmax(sf[:len(sf) // 2])]
             + ([floor] if floor else [])) * 1.45
    ylim = (lo, hi)

    fig = plt.figure(figsize=(15.5, 5.0), facecolor="white")
    ax3d = fig.add_subplot(131, projection="3d")
    axc = fig.add_subplot(132)
    axd = fig.add_subplot(133)
    dlim = max(0.25, float(np.nanmax(np.abs(np.concatenate([d_lig, d_ca])))) * 1.25)

    sigma = np.array([r["sigma"] for r in rows])

    caption = (f"a complete {n}-step run: step {n} is the output, at "
               f"$\\sigma$ = {sigma[-1]:.2f} Å")
    if a.x == "sigma":
        caption += ("\nx is the noise level, the axis every budget shares, so "
                    "runs of different lengths line up.")
    elif n >= 100:
        caption += ("\nx-axis is position inside this one schedule — not a "
                    "step budget. A 10-step run is a\ndifferent schedule, "
                    "not this curve cut short.")

    x_sigma = a.x == "sigma"
    xs = sigma if x_sigma else steps.astype(float)

    def style_x(ax):
        """Axis scale, direction and labels for whichever quantity is on x."""
        if x_sigma:
            ax.set_xscale("log")
            ax.set_xlim(sigma[0] * 1.6, max(sigma[-1] * 0.6, 1e-3))
            ax.set_xlabel(f"noise level $\\sigma$ (Å, {_sigma.key})  —  the run proceeds "
                          "this way →")
        else:
            ax.set_xlim(0, n)
            ax.set_xlabel("denoising step")
        other = ax.secondary_xaxis("top")
        idx = sorted({1, *(int(round(f * n)) for f in (0.25, 0.5, 0.75, 1.0))})
        idx = [s for s in idx if 1 <= s <= n]
        if x_sigma:
            other.set_xticks([sigma[s - 1] for s in idx])
            other.set_xticklabels([str(s) for s in idx], fontsize=7.5)
            other.set_xlabel(f"denoising step (of {n})", fontsize=8, labelpad=2)
        else:
            other.set_xticks(idx)
            other.set_xticklabels(
                [f"{sigma[s - 1]:,.0f}" if sigma[s - 1] >= 1
                 else f"{sigma[s - 1]:.2f}" for s in idx], fontsize=7.5)
            other.set_xlabel("noise level $\\sigma$ (Å) at that step",
                             fontsize=8, labelpad=2)
        other.tick_params(colors="0.35")
        return other

    def xpos(frac):
        """A point `frac` of the way along the drawn axis, for annotations."""
        if not x_sigma:
            return n * frac
        lo, hi = np.log10(sigma[0] * 1.6), np.log10(max(sigma[-1] * 0.6, 1e-3))
        return 10 ** (lo + frac * (hi - lo))

    def update(k):
        """Draw frame k: one denoising step, as three linked views."""
        i = idx[k]
        est = to_crystal_frame(d["denoised"][i].astype(np.float64))
        r = rows[i]

        ax3d.clear()
        ax3d.plot(*xtal_ca_c.T, lw=0.9, color="0.78")
        ax3d.scatter(*xtal_lig_c.T, s=70, facecolors="none", edgecolors="0.45",
                     linewidths=1.4, depthshade=False, label="crystal")
        ax3d.plot(*est[ca_idx].T, lw=1.2, color="tab:blue")
        ax3d.scatter(*est[lig].T, s=34, color="tab:orange", depthshade=False,
                     label="model")
        ax3d.set_title(f"step {r['step']}/{n} — ligand {r['ligand_rmsd_crystal']:.2f} Å"
                       f" / C$\\alpha$ {r['ca_rmsd_crystal']:.2f} Å from crystal",
                       fontsize=10, pad=2)
        for setter in (ax3d.set_xlim, ax3d.set_ylim, ax3d.set_zlim):
            setter(-lim, lim)
        ax3d.set_box_aspect((1, 1, 1), zoom=1.25)
        ax3d.set_axis_off()
        ax3d.legend(fontsize=8, loc="upper left", frameon=False)

        axc.clear()
        axc.plot(xs, xt, color="tab:orange", lw=2.0,
                 label="ligand, vs the crystal")
        axc.plot(xs, cax, color="tab:blue", lw=2.0,
                 label="protein C$\\alpha$, vs the crystal")
        axc.plot(xs, sf, color="0.55", lw=1.4, ls=(0, (4, 2)),
                 label="ligand, vs the model's own final pose")
        axc.plot([xs[i]], [r["ligand_rmsd_crystal"]], "o",
                 color="tab:orange", ms=8, zorder=5)
        axc.plot([xs[i]], [r["ca_rmsd_crystal"]], "o",
                 color="tab:blue", ms=8, zorder=5)
        axc.axvline(xs[i], color="tab:blue", lw=1, alpha=0.5)
        if floor is not None and ylim[0] < floor < ylim[1]:
            axc.axhline(floor, color="0.3", lw=0.9, ls=":")
            axc.text(xpos(0.02), floor * 1.03,
                     f"{floor:.2f} Å — two samples of the same model",
                     fontsize=7.5, color="0.3", va="bottom")
        axc.set_yscale("log")
        axc.set_ylim(*ylim)
        axc.annotate("dashed curve exits below:\nat the last step it is being\n"
                     "compared with itself",
                     xy=(xpos(0.99), ylim[0] * 1.04), fontsize=7, color="0.45",
                     ha="right", va="bottom")
        axc.set_ylabel("RMSD to the crystal (Å)")
        axc.set_title("how far from the answer?", fontsize=10, loc="left",
                      pad=22)
        style_x(axc)
        axc.grid(alpha=0.3, which="both")
        axc.legend(fontsize=8, loc="upper right", frameon=False)
        for side in ("top", "right"):
            axc.spines[side].set_visible(False)

        axd.clear()
        axd.axhline(0, color="0.3", lw=0.9)
        axd.plot(xs, d_lig, color="tab:orange", lw=2.0, label="ligand")
        axd.plot(xs, d_ca, color="tab:blue", lw=2.0,
                 label="protein C$\\alpha$")
        axd.plot([xs[i]], [d_lig[i]], "o", color="tab:orange", ms=8,
                 zorder=5)
        axd.plot([xs[i]], [d_ca[i]], "o", color="tab:blue", ms=8, zorder=5)
        if floor is not None:
            axd.axhspan(-floor, floor, color="0.85", alpha=0.55, zorder=0)
            axd.text(xpos(0.02), floor * 1.08,
                     f"\u00b1{floor:.2f} \u00c5 \u2014 within sampling noise",
                     fontsize=7.5, color="0.35", va="bottom")
        axd.set_ylim(-dlim, dlim)
        axd.set_ylabel("improvement since step 1 (\u00c5)")
        axd.set_title("what did the extra steps buy?", fontsize=10, loc="left",
                      pad=22)
        style_x(axd)
        axd.text(0.5, -0.195, caption, transform=axd.transAxes, ha="center",
                 va="top", fontsize=7.5, color="0.3")
        axd.grid(alpha=0.3, which="both")
        axd.legend(fontsize=8, loc="lower right", frameon=False)
        for side in ("top", "right"):
            axd.spines[side].set_visible(False)

        ax3d.view_init(elev=18, azim=(k * 3) % 360)
        return []

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    out = pathlib.Path(a.out)
    fig.subplots_adjust(left=0.005, right=0.985, top=0.80, bottom=0.20,
                        wspace=0.26)
    anim.save(out, writer=PillowWriter(fps=a.fps))
    print(f"wrote {out} ({len(idx)} frames, {a.fps} fps)")


if __name__ == "__main__":
    main()
