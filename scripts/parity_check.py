"""Check that TDA over pre-computed features reproduces the official TDA runner.

For each dataset: zero-shot CLIP accuracy, TDA run by our feature-level loop on the
official stream order, TDA run by the unmodified third_party/TDA/tda_runner.py (one
dataset per call, so both see the same seeded order), and the paper's numbers.
Writes results/parity_<backbone>.csv.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/parity_check.py --backbone ViT-B/16 [--official]
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap.common import (CD_DATASETS, CLIP_DIR, DATA, RESULTS, SHORT, TDA_DIR, bb_key,  # noqa: E402
                         features_path, tda_config)
from tdap.tda import FeatureBank, accuracy, build_stream, run_tda  # noqa: E402

# TDA paper (CVPR 2024), Tables 1 and 2: (zero-shot CLIP, TDA)
PAPER = {
    "ViT-B/16": {"caltech101": (93.55, 94.24), "dtd": (45.04, 47.40), "eurosat": (50.42, 58.00),
                 "oxford_flowers": (66.99, 71.42), "oxford_pets": (86.92, 88.63), "V": (61.88, 64.67)},
    "RN50": {"caltech101": (87.26, 89.70), "dtd": (40.37, 43.74), "eurosat": (25.79, 42.11),
             "oxford_flowers": (62.77, 68.74), "oxford_pets": (82.97, 86.18), "V": (52.91, 55.54)},
}


def run_official(backbone, dataset):
    """Unmodified TDA runner on one dataset; returns its final printed accuracy."""
    cache = Path.home() / ".cache" / "clip"           # tda_runner loads CLIP from the default root
    cache.mkdir(parents=True, exist_ok=True)
    for f in ("ViT-B-16.pt", "RN50.pt"):
        if not (cache / f).exists():
            (cache / f).symlink_to(CLIP_DIR / f)
    env = dict(os.environ, WANDB_MODE="disabled", WANDB_SILENT="true")
    cmd = [sys.executable, "tda_runner.py", "--config", "configs", "--datasets", dataset,
           "--backbone", backbone, "--data-root", str(DATA) + "/", "--wandb-log"]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=TDA_DIR, env=env, capture_output=True, text=True)
    accs = re.findall(r"TDA's test accuracy: ([0-9]+\.[0-9]+)", res.stdout)
    if res.returncode != 0 or not accs:
        print(res.stdout[-2000:], res.stderr[-3000:])
        raise RuntimeError(f"official runner failed on {dataset}")
    return float(accs[-1]), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "RN50"])
    ap.add_argument("--datasets", nargs="+", default=CD_DATASETS + ["V"])
    ap.add_argument("--official", action="store_true", help="also run the unmodified official runner")
    args = ap.parse_args()

    out_csv = RESULTS / f"parity_{bb_key(args.backbone)}.csv"
    old = pd.read_csv(out_csv).set_index("dataset") if out_csv.exists() else None
    rows = []
    for ds in args.datasets:
        f = torch.load(features_path(args.backbone, ds), weights_only=False)
        test, w = f["test"], f["clip_weights"].cuda()
        bank = FeatureBank(test)
        t0 = time.time()
        out = run_tda(build_stream(bank, f["official_order"].tolist()), tda_config(ds), w)
        sim_acc, sim_time = accuracy(out), time.time() - t0
        zs = 100.0 * (test["pred"] == test["label"]).float().mean().item()
        row = dict(dataset=ds, name=SHORT[ds], n_test=len(bank), zeroshot=round(zs, 2), tda_sim=round(sim_acc, 2),
                   sim_seconds=round(sim_time, 1), paper_clip=PAPER[args.backbone][ds][0],
                   paper_tda=PAPER[args.backbone][ds][1])
        if args.official:
            acc, secs = run_official(args.backbone, ds)
            row.update(tda_official=round(acc, 2), official_seconds=round(secs, 1))
        elif old is not None and ds in old.index and "tda_official" in old.columns:
            row.update(tda_official=old.loc[ds, "tda_official"], official_seconds=old.loc[ds, "official_seconds"])
        print(row, flush=True)
        rows.append(row)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
