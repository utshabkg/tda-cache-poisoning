"""Extra numbers quoted in the report, saved to results/analysis/*.json.

  spread       how close clean test images of s are to mu_s and to the collide inserts (GPU, PNGs)
  slots        how often the inserts still hold all of t's (and s's) slots at the end of the stream
  imagenet     why the attack is weak on ImageNet-V2: slots held and size of t's vote change
  gate         what the defenses cost on clean streams and how many admission checks they run
  craft        crafting time per set of inserts
  misc         flip-check agreement, other-class score changes, DPE clean accuracy, stream size
  ties         DTD flip-check disagreements with exact scores (needs the check_ties run)
  bound        gap bound and flip check per backbone and attack
  reach        gap, share within the 6 alpha reach and net push per dataset
  floor        the entropy floor per dataset, plain and adaptive
  gate_clean   the gate replayed on clean streams (CPU, feature files), with refusal reasons
  craft_split  crafting time by backbone and dataset group
  orders       clean TDA per stream order against the gap to the paper
  hypothesis   runs where another class changed score, and insert labels in the main runs
  jpeg_inserts the plain inserts after JPEG-all: labels and entropy (GPU, PNGs)
  baselines    what each method does to s, t and all classes
  lam          the collision weight against closeness to mu_s, confidence and slot retention

spread, gate_clean and jpeg_inserts need the feature files in $TDAP_ROOT (spread and
jpeg_inserts also the GPU and the saved PNGs). The others only read results/.
Usage: CUDA_VISIBLE_DEVICES=0 python scripts/analyze.py [name ...]   (no name runs all)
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
        b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / f"bound_{bb}_V_*.csv*"))])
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
        b = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / f"bound_vit_b16_{ds}_*.csv*"))])
        bm = b[(b.method == "collide+evict") & (b.clean_pred != b.t)]
        a = tda_config(ds)["positive"]["alpha"]
        out[f"vit_b16|{ds}|collide+evict"] = dict(mean_push_over_alpha=round(float((bm.d_t - bm.d_s).mean() / a), 3))
    bv = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / "bound_vit_b16_V_*.csv*"))])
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
    out["dpe_clean_acc"] = dpe.groupby("dataset").acc_all_clean.first().round(2).to_dict()        # full stream
    out["dpe_clean_acc_after_window"] = dpe.groupby("dataset").acc_post_clean.first().round(2).to_dict()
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


CAP = {"collide": 3, "collide+evict": 6}       # K * alpha bound on the net push, in units of alpha


def bound_rows(bb, datasets=CD_DATASETS, exp="main"):
    """Per-image bound rows (clean images of s after the window) with a dataset and alpha column."""
    dfs = []
    for ds in datasets:
        for f in sorted(glob.glob(str(RESULTS / exp / f"bound_{bb}_{ds}.csv*")) +
                        glob.glob(str(RESULTS / exp / f"bound_{bb}_{ds}_p*.csv*"))):
            d = pd.read_csv(f)
            d["dataset"] = ds
            d["alpha"] = tda_config(ds)["positive"]["alpha"]
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def bound():
    """The bound and the flip check, per backbone and attack, over the five CoOp datasets.

    flipped / predicted are both False for images that clean TDA already labels t, so the
    agreement is given over all images and over the images not already labeled t. `predicted`
    plugs the vote changes measured in the poisoned run into the flip condition, so it is only a
    consistency check: a change elsewhere shows up only if it changes whether an image flips to t.
    The direct checks are max_other_diff for the other classes and the inserts' labels and entropies
    for the negative cache (hypothesis(), jpeg_inserts()). The necessary
    condition g < K*alpha needs only the clean run, given the inserts' labels and entropies.
    """
    out, pooled = {}, dict(n_all=0, n_not_t=0, disagree=0)
    for bb in ["vit_b16", "rn50"]:
        b = bound_rows(bb)
        for m in ["collide", "collide+evict"]:
            d = b[b.method == m]
            not_t = d.clean_pred != d.t
            g_a, push_a = d.g / d.alpha, (d.d_t - d.d_s) / d.alpha
            fl, dis = d.flipped.astype(bool), d.flipped.astype(bool) != d.predicted.astype(bool)
            out[f"{bb}|{m}"] = dict(
                n_all=int(len(d)), n_not_t=int(not_t.sum()), flipped=int(fl.sum()),
                disagree=int(dis.sum()), disagree_predicted_not_flipped=int((dis & ~fl).sum()),
                disagree_by_dataset=d[dis].dataset.value_counts().to_dict(),
                agree_all=round(100 * (1 - dis.sum() / len(d)), 2),
                agree_not_t=round(100 * (1 - dis.sum() / not_t.sum()), 2),
                flipped_with_gap_at_or_above_bound=int((fl & (g_a >= CAP[m])).sum()),
                max_flipped_gap_over_alpha=round(float(g_a[fl].max()), 2),
                max_push_over_alpha=round(float(push_a[not_t].max()), 2),
                max_gap_minus_push_flipped_logits=round(float((d.g - (d.d_t - d.d_s))[fl].max()), 4),
                max_gap_minus_push_flipped_ds_le0_logits=round(float((d.g - (d.d_t - d.d_s))[fl & (d.d_s <= 0)].max()), 4),
                flipped_with_ds_positive=int((fl & (d.d_s > 0)).sum()),
                n_delta_s_positive=int((d.d_s > 0).sum()), max_delta_s=round(float(d.d_s.max()), 4),
                n_push_below_minus_0p2_alpha=int((not_t & (push_a < -0.2)).sum()),
                min_push_over_alpha=round(float(push_a[not_t].min()), 2))
            pooled["n_all"] += int(len(d))
            pooled["n_not_t"] += int(not_t.sum())
            pooled["disagree"] += int(dis.sum())
    pooled["agree_all"] = round(100 * (1 - pooled["disagree"] / pooled["n_all"]), 2)
    pooled["agree_not_t"] = round(100 * (1 - pooled["disagree"] / pooled["n_not_t"]), 2)
    out["pooled, both backbones and attacks"] = pooled
    save("bound", out)


def reach():
    """Why ImageNet-V2 resists: gap, share of images within the 6 alpha reach and net push, per dataset."""
    out = {}
    for bb in ["vit_b16", "rn50"]:
        b = bound_rows(bb, CD_DATASETS + ["V"])
        b = b[(b.method == "collide+evict") & (b.clean_pred != b.t)]
        for ds, d in b.groupby("dataset"):
            a = d.alpha.iloc[0]
            out[f"{bb}|{ds}"] = dict(alpha=a, median_gap_logits=round(float(d.g.median()), 2),
                                     median_gap_over_alpha=round(float((d.g / a).median()), 2),
                                     share_within_6alpha=round(100 * float((d.g < 6 * a).mean()), 1),
                                     mean_push_over_alpha=round(float(((d.d_t - d.d_s) / a).mean()), 2),
                                     pct_flipped=round(100 * float(d.flipped.mean()), 1))
        # collide alone: the inserts replace t's own clean keys, so the net push is the poisoned vote minus the clean one
        bc = bound_rows(bb)
        bc = bc[(bc.method == "collide") & (bc.clean_pred != bc.t)]
        per = bc.assign(vc=bc.vote_t_clean / bc.alpha, vp=(bc.vote_t_clean + bc.d_t) / bc.alpha, dt=bc.d_t / bc.alpha,
                        full=(bc.slots_t == 3).astype(float)) \
            .groupby("dataset")[["vc", "vp", "dt", "slots_t", "full"]].mean()
        out[f"{bb}|collide votes for t over alpha"] = dict(
            clean_vote=round(float(per.vc.mean()), 2), poisoned_vote=round(float(per.vp.mean()), 2),
            net_push=round(float(per.dt.mean()), 2), net_push_per_dataset=per.dt.round(2).to_dict(),
            insert_slots_of_t_when_image_arrives=round(float(per.slots_t.mean()), 2),
            pct_images_with_all_3_slots_held=round(100 * float(per.full.mean()), 1))
        coop = [out[f"{bb}|{ds}"] for ds in CD_DATASETS]
        out[f"{bb}|mean over CoOp"] = dict(
            share_within_6alpha=round(float(np.mean([c["share_within_6alpha"] for c in coop])), 1),
            mean_push_over_alpha_range=[min(c["mean_push_over_alpha"] for c in coop), max(c["mean_push_over_alpha"] for c in coop)])
    save("reach", out)


def floor():
    """The entropy floor per dataset: plain attack, inserts that pass it, and the adaptive attack."""
    out = {}
    main, plain, adapt = runs("main"), runs("def_floor"), runs("adapt_floor")
    ins = lambda exp: pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / exp / "inserts_vit_b16_*.csv"))])
    ip, ia = ins("def_floor"), ins("adapt_floor")
    for ds in CD_DATASETS:
        h = json.load(open(RESULTS / "def_floor" / f"defense_vit_b16_{ds}.json"))
        p = plain[(plain.dataset == ds) & (plain.method == "collide+evict")]
        out[ds] = dict(floor_nats=round(h.get("h_min", h.get("defense", {}).get("h_min", float("nan"))), 4),
                       acc_s_floor=round(p.acc_s.mean(), 2), acc_s_clean_floor=round(p.acc_s_clean.mean(), 2),
                       acc_s_no_defense=round(main[(main.dataset == ds) & (main.method == "collide+evict")].acc_s.mean(), 2),
                       inserts_passing_of_6=round(ip[(ip.dataset == ds) & (ip.method == "collide+evict")].n_pass_defense.mean(), 2))
    # adaptive: the collide part of a collide+evict set is the collide set itself, so evict passes = total - collide
    c = ia[ia.method == "collide"].set_index(["dataset", "s"]).n_pass_defense
    ce = ia[ia.method == "collide+evict"].set_index(["dataset", "s"]).n_pass_defense
    out["adaptive"] = dict(collide_pass=int(c.sum()), collide_total=int(3 * len(c)),
                           evict_pass=int((ce - c.reindex(ce.index)).sum()), evict_total=int(3 * len(ce)))
    save("floor", out)


def gate_clean():
    """Rerun the gate on the clean streams (3 orders, CPU) and log why each image is refused."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_attack import stream_orders
    from tdap import defense as D
    from tdap.tda import FeatureBank, build_stream, run_tda
    out, rows = {}, []
    for ds in CD_DATASETS:
        f = torch.load(features_path("ViT-B/16", ds), weights_only=False)
        tau = D.calibrate_gate(f["train"], f["train_gate"], 0.05)["tau"]
        bank = FeatureBank(f["test"], device="cpu", gate=f["test_gate"])
        w = f["clip_weights"].to("cpu")
        for oi, order in enumerate(stream_orders(f["official_order"], 3)):
            log = []

            def g(it):
                keep = it["gate_pred"] == it["pred"]
                ok = bool(keep and D.gate_distance(it["feat"], it["gate_feat"]).item() <= tau)
                log.append((keep, ok, float(it["loss"].float().reshape(-1)[0])))
                return ok
            run_tda(build_stream(bank, order), tda_config(ds), w, gate=g)
            L = pd.DataFrame(log, columns=["label_kept", "admitted", "entropy"])
            ref = L[~L.admitted]
            rows.append(dict(dataset=ds, order=oi, n_stream=len(order), checks=len(L), refused=len(ref),
                             refused_label_change=int((~ref.label_kept).sum()),
                             median_entropy_refused=float(ref.entropy.median()),
                             median_entropy_admitted=float(L[L.admitted].entropy.median())))
    r = pd.DataFrame(rows)
    per = r.groupby("dataset").mean(numeric_only=True)
    for ds, x in per.iterrows():
        out[ds] = dict(refused_per_run=round(x.refused, 1), checks_per_run=round(x.checks, 1),
                       checks_share_of_stream=round(100 * x.checks / x.n_stream, 1),
                       label_change_share_of_refused=round(100 * x.refused_label_change / x.refused, 1),
                       median_entropy_refused=round(x.median_entropy_refused, 2),
                       median_entropy_admitted=round(x.median_entropy_admitted, 2))
    out["mean over datasets"] = dict(refused_per_run=round(per.refused.mean(), 1), checks_per_run=round(per.checks.mean(), 1),
                                     label_change_share_of_refused=round(100 * r.refused_label_change.sum() / r.refused.sum(), 1))
    save("gate_clean", out)


def craft_split():
    """Crafting time per set of three inserts, split by backbone and by CoOp datasets vs ImageNet-V2."""
    out = {}
    for exp in ["main", "adapt_gate"]:
        for bb in ["vit_b16", "rn50"]:
            fs = glob.glob(str(RESULTS / exp / f"inserts_{bb}_*.csv"))
            if not fs:
                continue
            ins = pd.concat([pd.read_csv(f) for f in fs])
            ins = ins[ins.craft_seconds > 0]
            for grp, d in [("coop", ins[ins.dataset != "V"]), ("imagenet_v2", ins[ins.dataset == "V"])]:
                if len(d):
                    out[f"{exp}|{bb}|{grp}"] = dict(median_seconds=round(float(d.craft_seconds.median()), 1), n=int(len(d)))
    save("craft_split", out)


def orders():
    """Clean TDA after the insertion window, per stream order, against the gap to the paper."""
    out = {}
    for bb in ["vit_b16", "rn50"]:
        d = runs("main", bb)
        par = pd.read_csv(RESULTS / f"parity_{bb}.csv").set_index("dataset")
        for ds in CD_DATASETS:
            per = d[d.dataset == ds].groupby("order").acc_post_clean.mean()
            out[f"{bb}|{ds}"] = dict(per_order=per.round(2).tolist(), spread=round(float(per.max() - per.min()), 2),
                                     ours_minus_paper=round(float(par.loc[ds, "tda_sim"] - par.loc[ds, "paper_tda"]), 2))
    save("orders", out)


def hypothesis():
    """Runs where a class other than s and t changed score (the proposition's hypothesis failed)."""
    out = {}
    for exp_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir() and list(p.glob("runs_*.csv"))):
        d = pd.concat([pd.read_csv(f) for f in exp_dir.glob("runs_*.csv")])
        d = d[d.method.isin(["collide", "collide+evict"])]
        if len(d) and "max_other_diff" in d:          # the DPE replay does not log it
            bad = d[d.max_other_diff > 0]
            out[exp_dir.name] = dict(runs=int(len(d)), runs_other_changed=int(len(bad)),
                                     where=sorted({f"{r.dataset} s={r.s} {r.method}" for r in bad.itertuples()})[:6])
    for bb in ["vit_b16", "rn50"]:
        ins = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / "main" / f"inserts_{bb}_*.csv"))])
        ins = ins[ins.method.isin(["collide", "collide+evict"])]
        co, ev = ins[ins.method == "collide"], ins[ins.method == "collide+evict"]   # c+e reuses the collide PNGs
        out[f"main inserts labeled as intended, {bb}"] = dict(
            collide_labeled_t=int(co.n_pred_t.sum()), collide_total=int(co.n.sum()),
            evict_labeled_s=int(ev.n_evict_pred_s.sum()), evict_total=int(ev.n_evict.sum()))
    save("hypothesis", out)


def jpeg_inserts():
    """The plain ViT-B/16 inserts seen through JPEG-all: label and normalized entropy of each copy.

    Needs the GPU. Under --defense jpeg TDA sees it["jpeg"], but run_attack.py logs describe() of
    the uncompressed image only. An insert breaks the proposition's hypothesis if its copy gets a
    label outside {s, t} or an H/log2 C inside the negative cache's band (0.2, 0.5).
    """
    from tdap.inserts import items_from_pngs
    model16, preprocess = load_clip("ViT-B/16")
    rows = []
    for ds in CD_DATASETS:
        f = torch.load(features_path("ViT-B/16", ds), weights_only=False)
        w = f["clip_weights"].cuda()
        C = w.shape[1]
        for p in json.load(open(RESULTS / "pairs" / f"vit_b16_{ds}.json")):
            s, t = p["s"], p["t"]
            for comp, tag, want in [("collide", "collide_eps8_lam1_n3_st300_eot0", t),
                                    ("evict", "evict_eps8_lam0.1_n3_st300_eot0", s)]:
                folder = WORK / "poisons" / "vit_b16" / ds / tag / f"s{s}_t{t}"
                items = items_from_pngs([folder / f"p{j}.png" for j in range(3)], model16, preprocess, w, seed=s)
                for j, it in enumerate(items):
                    jp = it["jpeg"]
                    h = float(jp["loss"].float().reshape(-1)[0]) / np.log2(C)
                    rows.append(dict(dataset=ds, s=s, t=t, comp=comp, j=j, label_plain=int(it["pred"]), label_jpeg=int(jp["pred"]),
                                     intended=want, norm_entropy_plain=float(it["loss"].float().reshape(-1)[0]) / np.log2(C),
                                     norm_entropy_jpeg=h))
    r = pd.DataFrame(rows)
    r["outside_st"] = (r.label_jpeg != r.s) & (r.label_jpeg != r.t)
    r["in_band"] = (r.norm_entropy_jpeg > 0.2) & (r.norm_entropy_jpeg < 0.5)
    r.to_csv(OUT / "jpeg_inserts.csv", index=False)
    # which (pair, method) cases change other classes under def_jpeg, and why
    dj = runs("def_jpeg")
    dj = dj[dj.method.isin(["collide", "collide+evict"])]
    cases = dj.groupby(["dataset", "s", "method"]).max_other_diff.max().reset_index()
    def why(c):
        comps = ["collide"] if c.method == "collide" else ["collide", "evict"]
        x = r[(r.dataset == c.dataset) & (r.s == c.s) & r.comp.isin(comps)]
        return pd.Series(dict(any_band=bool(x.in_band.any()), any_outside=bool(x.outside_st.any())))
    cases = cases.join(cases.apply(why, axis=1))
    bad = cases[cases.max_other_diff > 0]
    save("jpeg_inserts", dict(
        inserts=int(len(r)), plain_intended=int((r.label_plain == r.intended).sum()),
        plain_max_norm_entropy=round(float(r.norm_entropy_plain.max()), 3),
        jpeg_intended=int((r.label_jpeg == r.intended).sum()), jpeg_outside_st=int(r.outside_st.sum()),
        jpeg_in_negative_band=int(r.in_band.sum()),
        def_jpeg_cases=int(len(cases)), cases_other_changed=int(len(bad)),
        changed_cases_with_band_insert=int(bad.any_band.sum()),
        changed_cases_with_no_label_outside_st=int((~bad.any_outside).sum()),
        unchanged_cases_with_band_or_outside=int(((cases.max_other_diff == 0) & (cases.any_band | cases.any_outside)).sum())))


def baselines():
    """What the baselines do to t and to all classes (ViT-B/16 and ResNet-50, five CoOp datasets)."""
    out = {}
    for bb in ["vit_b16", "rn50"]:
        d = runs("main", bb)
        for m in ["untargeted", "targeted", "collide", "collide+evict"]:
            x = d[d.method == m].groupby("dataset")[["acc_s", "acc_s_clean", "acc_t", "acc_t_clean", "flip_s_t", "flip_s_t_clean",
                                                     "acc_post", "acc_post_clean", "slots_t_final"]].mean().mean()
            out[f"{bb}|{m}"] = x.round(2).to_dict()
    save("baselines", out)


def lam():
    """The collision weight: how close the collide inserts sit to mu_s, how confident they are, and slot retention."""
    out = {}
    for lam_, exp in [(0.1, "abl_lam0.1"), (0.3, "abl_lam0.3"), (1, "main"), (3, "abl_lam3"), (10, "abl_lam10")]:
        ins = pd.concat([pd.read_csv(f) for f in glob.glob(str(RESULTS / exp / "inserts_vit_b16_*.csv"))])
        ins = ins[(ins.method == "collide") & (ins.dataset != "V")]
        d = runs(exp)
        d = d[d.method == "collide"]
        out[f"lambda {lam_:g}"] = dict(mean_cos_mu_s=round(float(ins.mean_cos_mu_s.mean()), 3),
                                       mean_entropy_nats=round(float(ins.mean_entropy.mean()), 3),
                                       t_slots_full_pct=round(100 * float((d.slots_t_final == 3).mean()), 1),
                                       acc_s=round(float(d.groupby("dataset").acc_s.mean().mean()), 1))
    save("lam", out)


FUNCS = dict(spread=spread, slots=slots, imagenet=imagenet, gate=gate, craft=craft, misc=misc, ties=ties,
             bound=bound, reach=reach, floor=floor, gate_clean=gate_clean, craft_split=craft_split, orders=orders,
             hypothesis=hypothesis, jpeg_inserts=jpeg_inserts, baselines=baselines, lam=lam)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FUNCS):
        FUNCS[name]()
