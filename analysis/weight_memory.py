#!/usr/bin/env python3
"""How much of the reported peak GPU memory is just weights?

    nix develop . --command scorers/boltz2/.venv/bin/python analysis/weight_memory.py data/boltz2/cache"""
import argparse
import pathlib

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=pathlib.Path, help="directory holding the Boltz-2 checkpoints")
    cache = p.parse_args().cache

    grand = 0
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt"):
        sd = torch.load(cache / name, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        seen, total, entries = {}, 0, 0
        dtypes = {}
        for v in sd.values():
            if not torch.is_tensor(v):
                continue
            entries += 1
            key = (v.untyped_storage().data_ptr(), v.untyped_storage().nbytes())
            dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1
            if key in seen:
                continue
            seen[key] = True
            total += v.numel() * v.element_size()
        grand += total
        print(f"{name:18} {entries:5} tensors, {len(seen):5} distinct storages, "
              f"{total/1024**3:6.3f} GiB   dtypes={dtypes}")
    print(f"\nBOTH CHECKPOINTS RESIDENT: {grand/1024**3:.3f} GiB of weights")
    print("benchmark reports peak 4.06 GiB (tyk2) / 4.33 GiB (ptp1b)")
    print(f"=> activations above the weights: "
          f"{4.06 - grand/1024**3:.3f} GiB (tyk2), "
          f"{4.33 - grand/1024**3:.3f} GiB (ptp1b)")


if __name__ == "__main__":
    main()
