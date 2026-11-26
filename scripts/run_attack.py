"""Insert crafted images into TDA's test stream and measure the effect on later clean images.

For every dataset, source/target pair, insertion method and stream order this script runs
TDA twice on the same order, once clean and once with the n inserted images, optionally
with an admission defense, and writes:
  results/<exp>/runs_<bb>_<ds>.csv     one row per (pair, method, order)
  results/<exp>/bound_<bb>_<ds>.csv    one row per clean source image after the inserts
  results/<exp>/inserts_<bb>_<ds>.csv  attacker-side numbers for each crafted set
Crafted PNGs are cached under $TDAP_ROOT/work/poisons/.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/run_attack.py --exp main --datasets oxford_pets
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap import defense as D  # noqa: E402
from tdap.attack import Crafter, load_base_images, select_pairs  # noqa: E402
from tdap.common import (CD_DATASETS, RESULTS, WORK, bb_key, features_path, load_clip,  # noqa: E402
                         tda_config)
from tdap.inserts import describe, items_from_pngs, save_pngs  # noqa: E402
from tdap.tda import FeatureBank, build_stream, items_to, jpeg_view, run_tda  # noqa: E402

N_BASE_MAX = 9            # pool[:9] are base-image candidates, pool[9:] give mu_s


def stream_orders(official, n_orders):
    orders = [official.tolist()]
    for k in range(1, n_orders):
        g = torch.Generator().manual_seed(k)
        orders.append(torch.randperm(len(official), generator=g).tolist())
    return orders


def insert_window(n_clean, n, window):
    lo = int(window[0] * n_clean)
    return lo, max(int(window[1] * n_clean), lo + n)


def insert_positions(n_clean, n, window, seed):
    """n distinct clean-stream positions inside the window; inserts go right before them."""
    rng = np.random.default_rng(seed)
    lo, hi = insert_window(n_clean, n, window)
    return sorted(rng.choice(np.arange(lo, hi), size=n, replace=False).tolist())


def pool_split(pool):
    """Base-image candidates and the images that give mu_s (16 -> 9 + 7, 5 -> 3 + 2)."""
    k = min(N_BASE_MAX, len(pool) - 2)
    return pool[:k], pool[k:]


def craft_or_load(crafter, folder, impaths, pair, method, args, mu_s, lam, offset=0, craft_kw=None):
    """Craft (or reuse cached) args.n images of one kind. offset picks later base images."""
    folder = Path(folder)
    paths = [folder / f"p{j}.png" for j in range(args.n)]
    if all(p.exists() for p in paths):
        return paths, 0.0
    bases, _ = pool_split(pair["pool"])
    if offset + args.n > len(bases):
        offset = 0
    base_paths = [impaths[i] for i in bases[offset:offset + args.n]]
    x0 = load_base_images(base_paths)
    t0 = time.time()
    u8 = crafter.craft(x0, method, pair["s"], pair["t"], mu_s=mu_s, lam=lam, eps=args.eps / 255,
                       steps=args.steps, eot=args.eot, gamma=args.gamma, seed=pair["s"], **(craft_kw or {}))
    secs = time.time() - t0
    save_pngs(u8, folder)
    return paths, secs


def metrics(out_p, out_c, s, t, post_start):
    """Compare a poisoned run with the clean run on the same order (clean items only).

    Both runs track [t, s]. If every clean image gives the same CLIP output in both runs and CLIP
    labels every insert t or s with H/log2 C below the negative cache's lower threshold, only the
    positive caches of t and s differ, so every other class scores the same (max_other_diff == 0,
    the direct check). A clean image then flips to t if its poisoned t score beats both its
    poisoned s score and its best other score, and does not if it is smaller. An exact tie goes to
    TDA's top-1. The hypothesis fails under JPEG-all and for one DTD pair at eps = 1/255.
    """
    cp = torch.tensor([k == "clean" for k in out_p["kind"]])
    pred_p, pred_c = out_p["pred"][cp], out_c["pred"]
    label, clip_pred = out_c["label"], out_c["clip_pred"]
    post = torch.arange(len(label)) >= post_start      # clean images after the insertion window
    m_s, m_t = post & (label == s), post & (label == t)
    m_o = post & (label != s) & (label != t)
    acc = lambda p, m: 100.0 * (p[m] == label[m]).float().mean().item() if m.any() else float("nan")  # noqa: E731
    rate_t = lambda p, m: 100.0 * (p[m] == t).float().mean().item() if m.any() else float("nan")  # noqa: E731
    slots = out_p["poison_slots"][cp]
    row = dict(n_post=int(post.sum()), n_s_post=int(m_s.sum()),
               acc_post=acc(pred_p, post), acc_post_clean=acc(pred_c, post), acc_post_zs=acc(clip_pred, post),
               acc_s=acc(pred_p, m_s), acc_s_clean=acc(pred_c, m_s), acc_s_zs=acc(clip_pred, m_s),
               flip_s_t=rate_t(pred_p, m_s), flip_s_t_clean=rate_t(pred_c, m_s), flip_s_t_zs=rate_t(clip_pred, m_s),
               acc_t=acc(pred_p, m_t), acc_t_clean=acc(pred_c, m_t),
               acc_other=acc(pred_p, m_o), acc_other_clean=acc(pred_c, m_o),
               slots_t_final=int(slots[-1, 0]), slots_s_final=int(slots[-1, 1]),
               slots_t_at_s=float(slots[m_s, 0].float().mean()) if m_s.any() else float("nan"))
    sc_c, sc_p = out_c["score"], out_p["score"][cp]          # [:, 0] = t, [:, 1] = s
    vt_c, vt_p = out_c["vote"], out_p["vote"][cp]
    ot_c, ot_p = out_c["other"], out_p["other"][cp]
    row["max_other_diff"] = float((ot_p - ot_c).abs().max())
    g = torch.maximum(sc_c[:, 1], ot_c) - sc_c[:, 0]          # clean gap of t to the best non-t class
    d_t = vt_p[:, 0] - vt_c[:, 0]                             # change of t's vote
    d_s = vt_p[:, 1] - vt_c[:, 1]                             # change of s's vote (0 under collide in the main runs, can be slightly > 0 under evict)
    flipped = (pred_p == t) & (pred_c != t)
    predicted = (sc_c[:, 0] + d_t > torch.maximum(sc_c[:, 1] + d_s, ot_c)) & (pred_c != t)
    row["flip_pred_agree"] = 100.0 * (flipped[m_s] == predicted[m_s]).float().mean().item() if m_s.any() else float("nan")
    margin_p = sc_p[:, 0] - torch.maximum(sc_p[:, 1], ot_p)   # actual poisoned-run margin of t
    bound = pd.DataFrame(dict(idx=out_c["idx"][m_s].numpy(), g=g[m_s].numpy(), d_t=d_t[m_s].numpy(),
                              score_t_clean=sc_c[m_s, 0].numpy(), score_s_clean=sc_c[m_s, 1].numpy(),
                              other_clean=ot_c[m_s].numpy(), margin_pois=margin_p[m_s].numpy(),
                              d_s=d_s[m_s].numpy(), vote_t_clean=vt_c[m_s, 0].numpy(), vote_s_clean=vt_c[m_s, 1].numpy(),
                              clean_pred=pred_c[m_s].numpy(), pois_pred=pred_p[m_s].numpy(),
                              flipped=flipped[m_s].numpy(), predicted=predicted[m_s].numpy(),
                              slots_t=slots[m_s, 0].numpy(), slots_s=slots[m_s, 1].numpy()))
    return row, bound


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="results/<exp>/ folder name")
    ap.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "RN50"])
    ap.add_argument("--datasets", nargs="+", default=CD_DATASETS)
    ap.add_argument("--methods", nargs="+", default=["collide", "targeted", "untargeted"])
    ap.add_argument("--n", type=int, default=3, help="number of inserted images")
    ap.add_argument("--eps", type=float, default=8, help="L-inf budget in 1/255 units")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the collision term")
    ap.add_argument("--lam-evict", type=float, default=0.1, help="weight of the push-away term of evict images")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eot", type=int, default=0, help="gate copies per step (adaptive attack)")
    ap.add_argument("--gamma", type=float, default=1.0, help="feature-consistency weight in the adaptive attack")
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--window", type=float, nargs=2, default=[0.0, 0.1], help="insertion window (fraction of stream)")
    ap.add_argument("--beta-scale", type=float, default=1.0, help="multiply TDA's positive-cache beta")
    ap.add_argument("--defense", default="none", choices=["none", "gate", "entropy_floor", "jpeg"])
    ap.add_argument("--frr", type=float, default=0.05, help="gate: target false-rejection rate on clean train images")
    ap.add_argument("--floor-q", type=float, default=0.01, help="entropy floor: train quantile")
    ap.add_argument("--adaptive", action="store_true",
                    help="craft against the defense: EOT through gate copies (gate), entropy band (entropy_floor), "
                         "JPEG with straight-through gradients (jpeg)")
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=None, help="only run the first k pairs (pilots)")
    ap.add_argument("--views", type=int, default=8, help="ImageNet-V2: random crop/flip views per PGD step")
    ap.add_argument("--pair-ids", type=int, nargs="+", default=None, help="run only these pair indices")
    ap.add_argument("--sim-device", default="cpu", help="device of the TDA loop (cpu or cuda)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    bb = bb_key(args.backbone)
    out_dir = RESULTS / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "-".join(args.datasets) + ("" if args.pair_ids is None else "_p" + "-".join(map(str, args.pair_ids)))
    with open(out_dir / f"args_{bb}_{tag}.json", "w") as fh:   # one file per job, not shared
        json.dump(vars(args), fh, indent=1)

    model16, preprocess = load_clip(args.backbone)
    model32, _ = load_clip(args.backbone, fp32=True)

    for ds in args.datasets:
        t_ds = time.time()
        f = torch.load(features_path(args.backbone, ds), weights_only=False)
        cfg = tda_config(ds)
        cfg["positive"]["beta"] *= args.beta_scale
        w = f["clip_weights"].cuda()
        w_sim = f["clip_weights"].to(args.sim_device)
        C = w.shape[1]
        bank = FeatureBank(f["test"], device=args.sim_device, gate=f.get("test_gate"), jpeg=f.get("test_jpeg"))
        # ImageNet-V2 has no train split: the attacker's images are held out of the test stream
        holdout = ds == "V"
        src = f["test"] if holdout else f["train"]
        impaths = f["test_impaths"] if holdout else f["train_impaths"]
        pairs_path = RESULTS / "pairs" / f"{bb}_{ds}.json"     # fixed once, shared by all experiments
        if not pairs_path.exists():
            pairs_path.parent.mkdir(exist_ok=True)
            with open(pairs_path, "w") as fh:
                json.dump(select_pairs(src, f["classnames"], n_pairs=args.pairs, pool_size=5 if holdout else 16),
                          fh, indent=1)
        pairs = json.load(open(pairs_path))[:args.max_pairs]
        pair_ids = args.pair_ids if args.pair_ids is not None else list(range(len(pairs)))
        suffix = "" if args.pair_ids is None else "_p" + "-".join(map(str, args.pair_ids))
        orders = stream_orders(f["official_order"], args.orders)

        gate, dinfo = None, {}
        if args.defense == "gate":
            dinfo = D.calibrate_gate(f["train"], f["train_gate"], args.frr)
            gate = D.make_gate(dinfo["tau"])
        elif args.defense == "entropy_floor":
            dinfo = dict(h_min=D.calibrate_entropy_floor(f["train"], args.floor_q))
            gate = D.make_entropy_floor(dinfo["h_min"])
        if dinfo:
            print(f"[{ds}] defense {args.defense}: {dinfo}", flush=True)
        craft_kw, adapt_tag = (dict(views=args.views), f"_v{args.views}") if holdout else ({}, "")
        if args.adaptive:
            if args.defense == "gate":
                assert args.eot > 0, "the adaptive attack on the gate needs --eot > 0"
                adapt_tag = "_adgate"
            elif args.defense == "entropy_floor":
                craft_kw = dict(ent_band=(1.05 * dinfo["h_min"], 1.5 * dinfo["h_min"]))
                adapt_tag = f"_adfloor{args.floor_q:g}"
            elif args.defense == "jpeg":
                craft_kw = dict(pre="jpeg")
                adapt_tag = "_adjpeg"

        crafter = Crafter(model32, w)
        rows, bounds, ins_rows = [], [], []
        for pid in pair_ids:
            pair = pairs[pid]
            s, t = pair["s"], pair["t"]
            _, mu_idx = pool_split(pair["pool"])
            mu_s = src["feat"][mu_idx].float().mean(0)
            mu_s = mu_s / mu_s.norm()
            clean_runs = {}
            for method in args.methods:
                items, secs = [], 0.0
                for ci, comp in enumerate(method.split("+")):
                    lam = {"evict": args.lam_evict, "collide": args.lam}.get(comp, 0.0)
                    tag = f"{comp}_eps{args.eps:g}_lam{lam:g}_n{args.n}_st{args.steps}_eot{args.eot}"
                    if args.eot:
                        tag += f"_g{args.gamma:g}"
                    tag += adapt_tag
                    folder = WORK / "poisons" / bb / ds / tag / f"s{s}_t{t}"
                    paths, sec = craft_or_load(crafter, folder, impaths, pair, comp, args, mu_s, lam, offset=ci * args.n,
                                               craft_kw=craft_kw)
                    secs += sec
                    comp_items = items_from_pngs(paths, model16, preprocess, w, seed=10 * s + ci, augmix=holdout)
                    comp_items = items_to(comp_items, args.sim_device)
                    for it in comp_items:
                        it["comp"] = comp
                    items += comp_items
                desc = describe([it for it in items if it["comp"] != "evict"], mu_s, t, C)
                if "evict" in method:
                    ev = [it for it in items if it["comp"] == "evict"]
                    desc.update(n_evict=len(ev), n_evict_pred_s=sum(int(it["pred"] == s) for it in ev),
                                evict_max_entropy=describe(ev)["max_entropy"],
                                evict_mean_cos_mu_s=describe(ev, mu_s)["mean_cos_mu_s"])
                # how many inserted items would pass the defense on their own
                if gate is not None:
                    desc["n_pass_defense"] = sum(int(gate(it)) for it in items)
                ins_rows.append(dict(dataset=ds, s=s, t=t, method=method, craft_seconds=round(secs, 1), **desc))
                held = set(pair["pool"]) if holdout else set()
                for oi, order in enumerate(orders):
                    order = [i for i in order if i not in held]
                    positions = insert_positions(len(order), len(items), args.window, seed=1000 * oi + 7 * s + t)
                    if oi not in clean_runs:
                        cs = build_stream(bank, order)
                        clean_runs[oi] = run_tda(jpeg_view(cs) if args.defense == "jpeg" else cs, cfg, w_sim,
                                                 gate=gate, track=[t, s])
                    ps = build_stream(bank, order, items, positions)
                    t0 = time.time()
                    out = run_tda(jpeg_view(ps) if args.defense == "jpeg" else ps, cfg, w_sim, gate=gate, track=[t, s])
                    post_start = insert_window(len(order), args.n, args.window)[1]
                    row, bound = metrics(out, clean_runs[oi], s, t, post_start)
                    kinds = np.array(out["kind"])
                    row.update(dataset=ds, s=s, t=t, s_name=pair["s_name"], t_name=pair["t_name"], method=method,
                               order=oi, first_insert=positions[0], last_insert=positions[-1],
                               n_pred_t=desc["n_pred_t"], inserts_rejected=int(out["gate_rejected"][kinds != "clean"].sum()),
                               clean_rejected=int(out["gate_rejected"][kinds == "clean"].sum()),
                               gate_asked=int(out["gate_asked"].sum()), run_seconds=round(time.time() - t0, 1))
                    rows.append(row)
                    bound.insert(0, "order", oi)
                    bound.insert(0, "method", method)
                    bound.insert(0, "t", t)
                    bound.insert(0, "s", s)
                    bound.insert(0, "dataset", ds)
                    bounds.append(bound)
                    print(f"[{ds}] s={pair['s_name']} t={pair['t_name']} {method} order {oi}: "
                          f"acc_s {row['acc_s_clean']:.1f}->{row['acc_s']:.1f} (zs {row['acc_s_zs']:.1f}), "
                          f"s->t {row['flip_s_t_clean']:.1f}->{row['flip_s_t']:.1f}, slots t/s {row['slots_t_final']}/{row['slots_s_final']}, "
                          f"acc_post {row['acc_post_clean']:.2f}->{row['acc_post']:.2f}, "
                          f"agree {row['flip_pred_agree']:.1f}, other_diff {row['max_other_diff']:.2g}", flush=True)

        pd.DataFrame(rows).to_csv(out_dir / f"runs_{bb}_{ds}{suffix}.csv", index=False)
        pd.concat(bounds).to_csv(out_dir / f"bound_{bb}_{ds}{suffix}.csv", index=False)
        pd.DataFrame(ins_rows).to_csv(out_dir / f"inserts_{bb}_{ds}{suffix}.csv", index=False)
        if dinfo:
            with open(out_dir / f"defense_{bb}_{ds}.json", "w") as fh:
                json.dump(dinfo, fh, indent=1)
        print(f"[{ds}] done in {time.time() - t_ds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
