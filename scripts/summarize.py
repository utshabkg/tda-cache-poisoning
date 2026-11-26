"""Aggregate results/<exp>/runs_*.csv into per-dataset, per-method tables.

Each number is a mean over source/target pairs and stream orders. The +- value is the
standard deviation over pairs of the per-pair mean (orders averaged first).
Writes results/<exp>/summary_<bb>.csv and prints a markdown table.

Usage: python scripts/summarize.py main [--backbone ViT-B/16]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap.common import RESULTS, SHORT, bb_key  # noqa: E402

METRICS = ["acc_s_zs", "acc_s_clean", "acc_s", "flip_s_t_clean", "flip_s_t", "acc_t_clean", "acc_t",
           "acc_post_clean", "acc_post", "slots_t_final", "slots_s_final"]
ORDER = ["untargeted", "targeted", "collide", "collide+evict"]


def load_runs(exp, bb):
    files = sorted((RESULTS / exp).glob(f"runs_{bb}_*.csv"))
    if not files:
        raise SystemExit(f"no runs in results/{exp} for {bb}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(df, group=("dataset", "method")):
    group = list(group)
    per_pair = df.groupby(group + ["s"])[METRICS].mean()
    mean = per_pair.groupby(level=group).mean()
    std = per_pair.groupby(level=group).std()
    out = mean.join(std, rsuffix="_sd")
    extra = df.groupby(group).agg(
        runs=("acc_s", "size"), pairs=("s", "nunique"),
        slots_full=("slots_t_final", lambda x: 100.0 * (x == 3).mean()),
        flip_agree=("flip_pred_agree", "mean"), max_other_diff=("max_other_diff", "max"))
    return out.join(extra).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--backbone", default="ViT-B/16")
    args = ap.parse_args()
    bb = bb_key(args.backbone)
    df = load_runs(args.exp, bb)
    summ = summarize(df)
    summ["method"] = pd.Categorical(summ["method"], [m for m in ORDER if m in set(summ["method"])] +
                                    sorted(set(summ["method"]) - set(ORDER)))
    summ = summ.sort_values(["dataset", "method"])
    summ.to_csv(RESULTS / args.exp / f"summary_{bb}.csv", index=False)

    print(f"| Dataset | Method | runs | acc s: zero-shot | clean TDA | attacked | s->t: clean | attacked "
          f"| acc after window: clean | attacked | t slots held (%) | flip check (%) |")
    print("|" + "---|" * 12)
    for _, r in summ.iterrows():
        print(f"| {SHORT.get(r.dataset, r.dataset)} | {r.method} | {r.runs} | {r.acc_s_zs:.1f} | {r.acc_s_clean:.1f} "
              f"| {r.acc_s:.1f} +- {r.acc_s_sd:.1f} | {r.flip_s_t_clean:.1f} | {r.flip_s_t:.1f} +- {r.flip_s_t_sd:.1f} "
              f"| {r.acc_post_clean:.2f} | {r.acc_post:.2f} | {r.slots_full:.0f} | {r.flip_agree:.1f} |")
    avg = summ[summ.dataset != "V"].groupby("method", observed=True)[["acc_s_zs", "acc_s_clean", "acc_s", "flip_s_t_clean", "flip_s_t",
                                                  "acc_post_clean", "acc_post", "slots_full"]].mean()
    print("\nMean over the five CoOp datasets (ImageNet-V2 excluded):\n" + avg.round(2).to_string())


if __name__ == "__main__":
    main()
