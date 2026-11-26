"""Extra numbers quoted in the report, saved to results/analysis/*.json.

  spread    how close clean test images of s are to the attacker's mean mu_s and to the
            collide inserts (cosine), per dataset (needs the GPU to embed the saved PNGs)
  slots     how often the inserts still hold all of t's (and s's) slots at the end of the stream
  imagenet  why the attack is weak on ImageNet-V2: slots held and size of t's vote change
  gate      what the defenses cost on clean streams and how many admission checks they run
  craft     crafting time per set of inserts
  misc      flip-test agreement, other-class score changes, DPE clean accuracy, stream size
  ties      DTD flip-test disagreements with exact scores (needs the check_ties run)

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/analyze.py [spread slots imagenet gate craft]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap.common import CD_DATASETS, RESULTS, WORK, features_path, load_clip, tda_config  # noqa: E402

OUT = RESULTS / "analysis"


def runs(exp, bb="vit_b16", datasets=CD_DATASETS):
    dfs = []
    for ds in datasets:
        for f in sorted(glob.glob(str(RESULTS / exp / f"runs_{bb}_{ds}.csv")) +
                        glob.glob(str(RESULTS / exp / f"runs_{bb}_{ds}_p*.csv"))):
            d = pd.read_csv(f)
            d["dataset"] = ds
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.json", "w") as fh:
        json.dump(obj, fh, indent=1)
    print(json.dumps(obj, indent=1)[:1500])


def spread():
    from tdap.inserts import items_from_pngs
    model16, preprocess = load_clip("ViT-B/16")
    out = {}
    for ds in CD_DATASETS:
        f = torch.load(features_path("ViT-B/16", ds), weights_only=False)
        pairs = json.load(open(RESULTS / "pairs" / f"vit_b16_{ds}.json"))
        w = f["clip_weights"].cuda()
        rows = []
        for p in pairs:
            s, t, pool = p["s"], p["t"], p["pool"]
            mu = f["train"]["feat"][pool[9:]].float().mean(0)
            mu = mu / mu.norm()
            clean_s = f["test"]["feat"][f["test"]["label"] == s].float()
            clean_s = clean_s / clean_s.norm(dim=1, keepdim=True)
            folder = WORK / "poisons" / "vit_b16" / ds / "collide_eps8_lam1_n3_st300_eot0" / f"s{s}_t{t}"
            items = items_from_pngs([folder / f"p{j}.png" for j in range(3)], model16, preprocess, w, seed=s)
            keys = torch.cat([it["feat"].float().cpu() for it in items])
            keys = keys / keys.norm(dim=1, keepdim=True)
            beta = tda_config(ds)["positive"]["beta"]
            rows.append(dict(cos_clean_mu=float((clean_s @ mu).mean()), cos_insert_mu=float((keys @ mu).mean()),
                             cos_clean_insert=float((clean_s @ keys.T).mean()),
                             vote_per_key_over_alpha=float(torch.exp(-beta * (1 - clean_s @ keys.T)).mean())))
        df = pd.DataFrame(rows)
        out[ds] = df.mean().round(4).to_dict()
    out["mean"] = pd.DataFrame(out).T.mean().round(4).to_dict()
    save("spread", out)


def slots():
    d = runs("main")
    d = d[d.method.isin(["collide", "collide+evict"])]
    g = d.groupby(["dataset", "method"]).agg(t_full=("slots_t_final", lambda x: 100 * (x == 3).mean()),
                                             s_full=("slots_s_final", lambda x: 100 * (x == 3).mean()),
                                             t_mean=("slots_t_final", "mean"), s_mean=("slots_s_final", "mean"))
    out = {f"{a}|{b}": v for (a, b), v in g.round(2).to_dict("index").items()}
    out["all|collide"] = {"t_full": round(100 * (d[d.method == "collide"].slots_t_final == 3).mean(), 2)}
    for lam in ["0.1", "0.3", "3", "10"]:
        dl = runs(f"abl_lam{lam}")
        out[f"lambda {lam}|collide"] = {"t_full": round(100 * (dl.slots_t_final == 3).mean(), 2),
                                        "t_mean": round(dl.slots_t_final.mean(), 2)}
    ins = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / "inserts_vit_b16_*.csv"))])
    ins = ins[ins.method == "collide+evict"]
    out["entropy|collide"] = ins.groupby("dataset").max_entropy.mean().round(4).to_dict()
    out["entropy|evict"] = ins.groupby("dataset").evict_max_entropy.mean().round(4).to_dict()
    out["inserts labeled as intended"] = {"collide_t": int(ins.n_pred_t.sum()), "evict_s": int(ins.n_evict_pred_s.sum()),
                                          "of": int(3 * len(ins))}
    save("slots", out)


def imagenet():
    out = {}
    for bb in ["vit_b16", "rn50"]:
        d = runs("main", bb, ["V"])
        b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / f"bound_{bb}_V_*.csv.gz"))])
        for m in ["collide", "collide+evict"]:
            dm, bm = d[d.method == m], b[(b.method == m) & (b.clean_pred != b.t)]
            out[f"{bb}|{m}"] = dict(t_full=round(100 * (dm.slots_t_final == 3).mean(), 1),
                                    s_full=round(100 * (dm.slots_s_final == 3).mean(), 1),
                                    mean_push=round(float((bm.d_t - bm.d_s).mean()), 3),
                                    max_push=round(float((bm.d_t - bm.d_s).max()), 3),
                                    median_gap=round(float(bm.g.median()), 3),
                                    share_gap_below_push_bound=round(100 * float((bm.g < (3 if m == "collide" else 6)).mean()), 1),
                                    n_s_images_per_run=round(float(dm.n_s_post.mean()), 1))
    for ds in ["oxford_pets", "eurosat"]:
        b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / f"bound_vit_b16_{ds}_*.csv.gz"))])
        bm = b[(b.method == "collide+evict") & (b.clean_pred != b.t)]
        a = tda_config(ds)["positive"]["alpha"]
        out[f"vit_b16|{ds}|collide+evict"] = dict(mean_push_over_alpha=round(float((bm.d_t - bm.d_s).mean() / a), 3))
    bv = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / "bound_vit_b16_V_*.csv.gz"))])
    bv = bv[(bv.method == "collide+evict") & (bv.clean_pred != bv.t)]
    out["vit_b16|V|collide+evict"] = dict(mean_push_over_alpha=round(float((bv.d_t - bv.d_s).mean()), 3))
    save("imagenet", out)


def gate():
    out = {}
    base = runs("main")
    for exp in ["def_gate", "def_gate_frr0.01", "def_gate_frr0.1", "def_floor", "def_jpeg"]:
        d = runs(exp)
        d = d[d.method == "collide+evict"]
        # every row has its own clean run under the defense; compare with the clean run without it
        m = base[base.method == "collide+evict"][["dataset", "s", "order", "acc_post_clean", "acc_s_clean"]]
        j = d.merge(m, on=["dataset", "s", "order"], suffixes=("", "_nodef"))
        per_ds = j.groupby("dataset")[["acc_post_clean", "acc_post_clean_nodef", "clean_rejected", "gate_asked",
                                       "n_post"]].mean()
        cal = {}
        for f in glob.glob(str(RESULTS / exp / "defense_vit_b16_*.json")):
            cal[Path(f).stem.replace("defense_vit_b16_", "")] = json.load(open(f))
        out[exp] = dict(clean_acc_with=round(per_ds.acc_post_clean.mean(), 2),
                        clean_acc_without=round(per_ds.acc_post_clean_nodef.mean(), 2),
                        clean_refused_per_run=round(per_ds.clean_rejected.mean(), 1),
                        checks_per_run=round(per_ds.gate_asked.mean(), 1),
                        calibration=cal)
    save("gate", out)


def craft():
    out = {}
    for exp, label in [("main", "plain"), ("adapt_gate", "adaptive gate (4 copies per step)")]:
        ins = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / exp / "inserts_vit_b16_*.csv"))])
        secs = ins.craft_seconds[ins.craft_seconds > 0]
        out[label] = dict(median_seconds_per_set=round(float(secs.median()), 1), n=int(len(secs)))
    save("craft", out)


def misc():
    """Flip-test agreement, other-class score changes, DPE's clean accuracy, mean stream size."""
    out = {}
    for bb in ["vit_b16", "rn50"]:
        d = runs("main", bb)
        for m in ["collide", "collide+evict"]:
            dm = d[d.method == m]
            out[f"{bb}|{m}"] = dict(flip_agree_mean=round(dm.flip_pred_agree.mean(), 2),
                                    flip_agree_min=round(dm.flip_pred_agree.min(), 2),
                                    max_other_diff=float(dm.max_other_diff.max()))
    dpe = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "dpe" / "runs_vit_b16_*.csv"))])
    out["dpe_clean_acc"] = dpe.groupby("dataset").acc_all_clean.first().round(2).to_dict()
    par = pd.read_csv(RESULTS / "parity_vit_b16.csv").set_index("dataset")
    out["mean_test_size_5"] = round(float(par.loc[CD_DATASETS, "n_test"].mean()), 1)
    save("misc", out)


def ties():
    """Flip-test disagreements on DTD, rerun with every score logged (results/check_ties).

    The predicted poisoned margin is score_t + d_t - max(score_s + d_s, best other score). A
    disagreement between the test and the observed flip should sit at a margin of exactly zero.
    """
    b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "check_ties" / "bound_vit_b16_dtd*.csv*"))])
    pred = b.score_t_clean + b.d_t - np.maximum(b.score_s_clean + b.d_s, b.other_clean)
    mis = b.flipped != b.predicted
    save("ties", dict(images=int(len(b)), disagreements=int(mis.sum()),
                      predicted_margin_at_disagreements=pred[mis].round(4).tolist(),
                      observed_margin_at_disagreements=b.margin_pois[mis].round(4).tolist(),
                      max_abs_predicted_minus_observed_margin=round(float((pred - b.margin_pois).abs().max()), 4)))


FUNCS = dict(spread=spread, slots=slots, imagenet=imagenet, gate=gate, craft=craft, misc=misc, ties=ties)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FUNCS):
        FUNCS[name]()
