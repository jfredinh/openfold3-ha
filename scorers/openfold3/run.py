#!/usr/bin/env python3
"""Predict a whole ligand series with OpenFold3 at a chosen number of diffusion steps."""

import argparse
import json
import pathlib
import time


def runner_yaml(path, seed, steps):
    """OpenFold3's settings for one run."""
    path.write_text(
        "experiment_settings:\n"
        f"  seeds: [{seed}]\n"
        "  use_msa_server: false\n"
        "  skip_existing: true\n"
        "data_module_args:\n"
        "  num_workers: 0\n"
        "model_update:\n"
        '  presets: ["predict"]\n'
        "  custom:\n"
        "    architecture:\n"
        "      shared:\n"
        "        diffusion:\n"
        f"          no_full_rollout_steps: {steps}\n"
    )
    return path


def dedup_queries(src: pathlib.Path, dest: pathlib.Path) -> tuple[pathlib.Path, int, int]:
    """Drop queries whose ligand SMILES has already been seen."""
    payload = json.loads(src.read_text())
    queries = payload["queries"]
    seen, kept = set(), {}
    for name, body in queries.items():
        smiles = next((c["smiles"] for c in body.get("chains", [])
                       if c.get("smiles")), None)
        if smiles is not None and smiles in seen:
            continue
        if smiles is not None:
            seen.add(smiles)
        kept[name] = body
    payload["queries"] = kept
    dest.write_text(json.dumps(payload, indent=4))
    return dest, len(queries), len(kept)


def install_trajectory_hook(out_path: pathlib.Path):
    """Record the denoiser's estimate at every step, WITHOUT patching the sampler."""
    import numpy as np
    import torch
    from openfold3.core.model.structure.diffusion_module import DiffusionModule

    snaps: list = []
    meta: dict = {}

    def hook(module, args, kwargs, output):
        if not isinstance(module, DiffusionModule):
            return
        t = kwargs.get("t")
        batch = kwargs.get("batch")
        if t is None or batch is None:        # positional call: not our shape
            return
        if "atom_array" not in meta and "atom_array" in batch:
            meta["atom_array"] = batch["atom_array"][0]
        snaps.append((float(t.reshape(-1)[0]),
                      output[0, 0].detach().cpu().float().numpy()))

    handle = torch.nn.modules.module.register_module_forward_hook(
        hook, with_kwargs=True)

    def write():
        handle.remove()
        if not snaps:
            print("[traj] no denoiser calls were captured -- nothing written")
            return
        arr = meta.get("atom_array")
        if arr is None:
            print("[traj] captured steps but no atom_array; nothing written")
            return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        denoised = np.stack([d for _, d in snaps])
        np.savez_compressed(
            out_path,
            denoised=denoised,
            step=np.arange(len(snaps)),
            sigma_in=np.array([t for t, _ in snaps]),
            final=denoised[-1],
            chain_id=np.asarray(arr.chain_id, dtype="U8"),
            atom_name=np.asarray(arr.atom_name, dtype="U8"),
            res_name=np.asarray(arr.res_name, dtype="U8"),
            res_id=np.asarray(arr.res_id),
            element=np.asarray(arr.element, dtype="U4"),
        )
        print(f"[traj] {len(snaps)} denoiser calls -> {out_path}", flush=True)

    return write


def install_denoiser_timer():
    """Time every DiffusionModule call with CUDA events; returns a function that writes the result.

    The events span the module's slice of the CUDA stream, so CPU launch gaps inside a call are
    included; they do not isolate pure kernel time. Hooks sit on the one module instance (found
    on its first call) rather than on every submodule, and nothing is copied to the host, so
    the run is not perturbed. The first call of a process pays one-off setup, so the summary
    uses the median call times the call count rather than the raw sum.
    """
    import numpy as np
    import torch
    from openfold3.core.model.structure.diffusion_module import DiffusionModule

    state = {"start": None, "pairs": [], "handles": [], "found": False}

    def pre(module, args):
        state["start"] = torch.cuda.Event(enable_timing=True)
        state["start"].record()

    def post(module, args, output):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        if state["start"] is not None:
            state["pairs"].append((state["start"], end))
            state["start"] = None

    def finder(module, args):
        if state["found"] or not isinstance(module, DiffusionModule):
            return
        state["found"] = True
        state["handles"] += [module.register_forward_pre_hook(pre),
                             module.register_forward_hook(post)]
        pre(module, args)   # instance hooks only take effect from the next call
        finder_handle.remove()

    finder_handle = torch.nn.modules.module.register_module_forward_pre_hook(finder)

    def write(path: pathlib.Path):
        for h in state["handles"]:
            h.remove()
        finder_handle.remove()
        torch.cuda.synchronize()
        ms = np.array([s.elapsed_time(e) for s, e in state["pairs"]])
        n = len(ms)
        steady = ms[1:] if n > 1 else ms
        result = {
            "n_calls": n,
            "median_call_ms": float(np.median(steady)) if n else None,
            "rollout_ms_estimate": float(np.median(steady) * n) if n else None,
            "first_call_ms": float(ms[0]) if n else None,
            "per_call_ms": [round(float(v), 4) for v in ms],
        }
        path.write_text(json.dumps(result))
        print(f"[gpu] {n} denoiser calls, median {result['median_call_ms']} ms, "
              f"first {result['first_call_ms']} ms -> {path}", flush=True)

    return write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", required=True, type=pathlib.Path,
                   help="query json with MSAs attached (see the README)")
    p.add_argument("--out", required=True, type=pathlib.Path,
                   help="results directory for this target")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--samples", type=int, default=5,
                   help="diffusion samples per ligand; 5 is the OpenFold3 default")
    p.add_argument("--trajectory", type=pathlib.Path, default=None,
                   help="also record the per-step denoiser estimate to this "
                        "npz, for figures/trajectory.py. Use ONE query and "
                        "ONE sample: the hook keeps the first sample of the "
                        "first batch element, so more is wasted work.")
    p.add_argument("--keep-duplicates", action="store_true",
                   help="do NOT drop repeated ligand SMILES. Only for "
                        "reproducing the pre-dedup mcl1 runs; see "
                        "dedup_queries()")
    p.add_argument("--ckpt", type=pathlib.Path,
                   default=pathlib.Path("data/openfold3_cache/of3-ob-2025-06-30-174k.pt"))
    a = p.parse_args()

    rundir = a.out / f"steps{a.steps}_seed{a.seed}"
    rundir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {rundir}  steps={a.steps} seed={a.seed} samples={a.samples}",
          flush=True)

    queries = a.queries
    if not a.keep_duplicates:
        queries, before, after = dedup_queries(
            a.queries, rundir / "queries_dedup.json")
        if before != after:
            print(f"[run] {before} queries -> {after} distinct ligands "
                  f"({before - after} duplicate SMILES dropped; see "
                  f"dedup_queries)", flush=True)

    from openfold3.run_openfold import predict

    write_trajectory = (install_trajectory_hook(a.trajectory)
                        if a.trajectory else None)
    if a.trajectory:
        print("[run] --trajectory copies every step to the host, so GPU timing is skipped",
              flush=True)
    write_timing = None if a.trajectory else install_denoiser_timer()
    start = time.time()
    predict.main(standalone_mode=False, args=[
        f"--query-json={queries}",
        f"--output-dir={rundir}",
        f"--inference-ckpt-path={a.ckpt}",
        f"--num-diffusion-samples={a.samples}",
        f"--runner-yaml={runner_yaml(rundir / 'runner.yml', a.seed, a.steps)}",
        "--use-msa-server=False",
    ])
    print(f"[run] {rundir} finished in {(time.time() - start) / 60:.1f} min",
          flush=True)
    if write_timing:
        write_timing(rundir / "gpu_timing.json")
    if write_trajectory:
        write_trajectory()


if __name__ == "__main__":
    main()
