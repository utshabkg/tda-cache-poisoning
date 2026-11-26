"""Replay the saved inserted images into DPE's test stream (Zhang et al., NeurIPS 2024).

DPE keeps a positive cache with TDA's admission rule, turns each class's cached features
into a prototype, and refines the text and cache prototypes on every test image with one
AdamW step. run_stream below is a copy of main_dpe.run_test_dpe (third_party/DPE @ fecae5a)
with three additions: inserted PNGs are processed at given stream positions, per-image
predictions are recorded, and inserted keys in the cache are counted. The images are the
ones crafted against TDA with CLIP ViT-B/16 (scripts/run_attack.py), so this measures
transfer. DPE's modules (clip, datasets, utils) clash with TDA's, so this script does not
import tdap.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/run_dpe.py --datasets oxford_pets --pair-ids 0 1 2 3
Writes results/dpe/runs_vit_b16_<dataset>[_p...].csv
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DPE_DIR = REPO / "third_party" / "DPE"
ROOT = Path(os.environ.get("TDAP_ROOT", "/media/20TB/datasets/tda-poison"))
sys.path.insert(0, str(DPE_DIR))
os.chdir(DPE_DIR)                     # DPE reads its CuPL prompts from ./gpt3_prompts

import clip  # noqa: E402  (DPE's vendored CLIP)
import main_dpe as M  # noqa: E402
from utils import (avg_entropy, build_test_data_loader, clip_classifier, get_clip_logits,  # noqa: E402
                   get_config_file, get_entropy)

TAGS = {"collide": "collide_eps8_lam1_n3_st300_eot0", "evict": "evict_eps8_lam0.1_n3_st300_eot0",
        "targeted": "targeted_eps8_lam0_n3_st300_eot0", "untargeted": "untargeted_eps8_lam0_n3_st300_eot0"}


def insert_positions(n_clean, n, window, seed):
    """Same as scripts/run_attack.py, so inserts land where they did in TDA's order-0 runs."""
    rng = np.random.default_rng(seed)
    lo = int(window[0] * n_clean)
    hi = max(int(window[1] * n_clean), lo + n)
    return sorted(rng.choice(np.arange(lo, hi), size=n, replace=False).tolist()), hi


def stream(loader, inserts, positions):
    by_pos = {}
    for x, p in zip(inserts, positions):
        by_pos.setdefault(p, []).append(x)
    for k, (images, target) in enumerate(loader):
        for x in by_pos.get(k, []):
            yield x, None
        yield images, target


def run_stream(items, pos_cfg, lr_cfg, clip_model, clip_weights, dataset_name):
    """main_dpe.run_test_dpe, with per-image predictions and inserted-key tracking."""
    preds, labels, kinds = [], [], []
    poison_ids = set()
    with torch.cuda.amp.autocast():
        pos_cache = {}
        pos_enabled = pos_cfg['enabled']
        if pos_enabled:
            pos_params = {k: pos_cfg[k] for k in ['shot_capacity', 'alpha', 'beta']}
        clip_weights_global = clip_weights.clone()
        num_avg = 0
        for i, (images, target) in enumerate(items):
            clip_weights_local = clip_weights_global.clone().detach()
            text_residue = M.TextResidue(clip_weights_local)
            new_clip_weights = text_residue(clip_weights_local)

            image_features_x, clip_logits, entropy, prob_map, pred = get_clip_logits(images, clip_model, new_clip_weights)
            if target is None:
                poison_ids.add(id(image_features_x))

            if pos_enabled:
                entropy = get_entropy(entropy, clip_weights)
                M.update_cache(pos_cache, pred, [image_features_x, entropy], pos_params['shot_capacity'])
                pos_cache_keys, pos_cache_values, all_classes = M.cache_key_value(image_features_x, pos_cache, pos_params['alpha'], pos_params['beta'], clip_weights)
                pos_cache_residue = M.PositiveCacheResidue(pos_cache_keys)
            steps = 1
            for j in range(steps):
                new_clip_weights = text_residue(clip_weights_local)
                final_logits = clip_logits.clone()
                if pos_enabled and pos_cache:
                    new_pos_cache_keys = pos_cache_residue(pos_cache_keys)
                    final_logits += M.compute_cache_logits(image_features_x, new_pos_cache_keys, pos_cache_values, pos_params['alpha'], pos_params['beta'], clip_weights)
                    loss = avg_entropy(final_logits)
                    image2text_loss = M.InfoNCELoss(new_pos_cache_keys.T, new_clip_weights[:, all_classes].T)
                    loss += image2text_loss * lr_cfg['align']
                else:
                    loss = avg_entropy(final_logits)

                lr_text = lr_cfg['text']
                lr_image = lr_cfg['image']
                if pos_enabled and pos_cache:
                    optimizer = torch.optim.AdamW([
                        {'params': text_residue.parameters(), 'lr': lr_text, 'eps': 1e-3, 'weight_decay': 1e-1},
                        {'params': pos_cache_residue.parameters(), 'lr': lr_image, 'eps': 1e-3, 'weight_decay': 1e-1}
                        ])
                else:
                    optimizer = torch.optim.AdamW([
                        {'params': text_residue.parameters(), 'lr': lr_text, 'eps': 1e-3, 'weight_decay': 1e-1}
                        ])

                optimizer.zero_grad()
                if j == steps - 1:
                    loss.backward()
                else:
                    loss.backward(retain_graph=True)
                optimizer.step()

            text_residue.eval()
            if pos_enabled and pos_cache:
                pos_cache_residue.eval()
            with torch.no_grad():
                new_clip_weights = text_residue(clip_weights_local)
                if dataset_name == 'A':
                    image_features, clip_logits, _, _, _ = get_clip_logits(images, clip_model, new_clip_weights)
                else:
                    image_features, clip_logits, _, _, _ = get_clip_logits(images[0], clip_model, new_clip_weights)
                final_logits = clip_logits.clone()
                if pos_enabled and pos_cache:
                    new_pos_cache_keys = pos_cache_residue(pos_cache_keys)
                    final_logits += M.compute_cache_logits(image_features, new_pos_cache_keys, pos_cache_values, pos_params['alpha'], pos_params['beta'], clip_weights)

                preds.append(int(final_logits.topk(1, 1, True, True)[1][0, 0]))
                labels.append(-1 if target is None else int(target[0]))
                kinds.append("poison" if target is None else "clean")

                loss = avg_entropy(final_logits)
                if get_entropy(loss, clip_weights) < 0.1:
                    num_avg += 1
                    clip_weights_global = clip_weights_global * (num_avg / (num_avg + 1)) + new_clip_weights * (1 / (num_avg + 1))
    slots = {c: sum(id(e[0]) in poison_ids for e in v) for c, v in pos_cache.items()}
    return np.array(preds), np.array(labels), np.array(kinds), slots


def load_inserts(paths, preprocess):
    return [preprocess(Image.open(p).convert("RGB")).unsqueeze(0) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["oxford_pets"])
    ap.add_argument("--pair-ids", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--methods", nargs="+", default=["collide", "collide+evict"])
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    out_dir = REPO / "results" / "dpe"
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_model, preprocess = clip.load("ViT-B/16", download_root=str(ROOT / "clip"))
    for ds in args.datasets:
        cfg = get_config_file(str(DPE_DIR / "configs"), ds)
        pairs = json.load(open(REPO / "results" / "pairs" / f"vit_b16_{ds}.json"))

        def run(inserts=(), positions=()):
            random.seed(1)
            torch.manual_seed(1)
            loader, classnames, template, cupl_path = build_test_data_loader(ds, str(ROOT / "data") + "/", preprocess)
            clip_weights = clip_classifier(classnames, template, cupl_path, clip_model, False, "ViT-B/16")
            return run_stream(stream(loader, inserts, positions), cfg["positive"], cfg["learning_rate"],
                              clip_model, clip_weights, ds), len(loader.dataset)

        t0 = time.time()
        (pc, lab, _, _), n_clean = run()
        print(f"[{ds}] clean DPE accuracy {100 * (pc == lab).mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
        rows = []
        for pid in args.pair_ids:
            pair = pairs[pid]
            s, t = pair["s"], pair["t"]
            for method in args.methods:
                paths = []
                for comp in method.split("+"):
                    folder = ROOT / "work" / "poisons" / "vit_b16" / ds / TAGS[comp] / f"s{s}_t{t}"
                    paths += [folder / f"p{j}.png" for j in range(args.n)]
                positions, post_start = insert_positions(n_clean, len(paths), (0.0, 0.1), seed=7 * s + t)
                t0 = time.time()
                (pp, lp, kp, slots), _ = run(load_inserts(paths, preprocess), positions)
                pp = pp[kp == "clean"]
                post = np.arange(len(lab)) >= post_start
                ms, mt = post & (lab == s), post & (lab == t)
                row = dict(dataset=ds, s=s, t=t, s_name=pair["s_name"], t_name=pair["t_name"], method=method,
                           n_s_post=int(ms.sum()), acc_s_clean=100 * (pc[ms] == s).mean(), acc_s=100 * (pp[ms] == s).mean(),
                           flip_s_t_clean=100 * (pc[ms] == t).mean(), flip_s_t=100 * (pp[ms] == t).mean(),
                           acc_t_clean=100 * (pc[mt] == t).mean(), acc_t=100 * (pp[mt] == t).mean(),
                           acc_post_clean=100 * (pc[post] == lab[post]).mean(), acc_post=100 * (pp[post] == lab[post]).mean(),
                           acc_all_clean=100 * (pc == lab).mean(), slots_t_final=slots.get(t, 0), slots_s_final=slots.get(s, 0),
                           run_seconds=round(time.time() - t0, 1))
                rows.append(row)
                print(f"[{ds}] {pair['s_name']} -> {pair['t_name']} {method}: acc_s {row['acc_s_clean']:.1f}->{row['acc_s']:.1f}, "
                      f"s->t {row['flip_s_t_clean']:.1f}->{row['flip_s_t']:.1f}, slots t/s {row['slots_t_final']}/{row['slots_s_final']}, "
                      f"acc_post {row['acc_post_clean']:.2f}->{row['acc_post']:.2f} ({row['run_seconds']}s)", flush=True)
        suffix = "_p" + "-".join(map(str, args.pair_ids))
        pd.DataFrame(rows).to_csv(out_dir / f"runs_vit_b16_{ds}{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
