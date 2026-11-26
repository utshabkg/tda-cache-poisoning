"""Pre-compute CLIP outputs for every test and train image, exactly as TDA computes them.

Pass 1 replays TDA's own test loader (seeded as in tda_runner.main, batch size 1, fp16)
and records the order in which it streams the images (the "official" order).
Pass 2 reads the test images in index order and stores the clean output again (it must
match pass 1 exactly), one consistency-gate copy and one JPEG copy per image.
Pass 3 does the same for the train split (attacker pool and gate calibration).
ImageNet-V2 ("V") uses TDA's 64-view AugMix input and has no train split, so it only runs pass 1.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py --backbone ViT-B/16 --datasets oxford_pets dtd
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap import transforms as T  # noqa: E402
from tdap.common import (CD_DATASETS, DATA, features_path, load_clip, read_split,  # noqa: E402
                         tda_utils)
from datasets.utils import DatasetWrapper  # noqa: E402  (vendored TDA)

TEST_SEED_BASE, TRAIN_SEED_BASE = 10_000_000, 20_000_000


def empty_store(n, d, c):
    return dict(feat=torch.zeros(n, d, dtype=torch.float16), logits=torch.zeros(n, c, dtype=torch.float16),
                loss=torch.zeros(n, dtype=torch.float16), prob=torch.zeros(n, c, dtype=torch.float16),
                pred=torch.full((n,), -1, dtype=torch.long))


def put(store, i, out):
    f, logits, loss, prob, pred = out
    store["feat"][i] = f[0].cpu()
    store["logits"][i] = logits[0].cpu()
    store["loss"][i] = loss.reshape(-1)[0].cpu()
    store["prob"][i] = prob[0].cpu()
    store["pred"][i] = pred


class Copies(Dataset):
    """Clean input (TDA preprocess), gate copy and JPEG copy of each image."""

    def __init__(self, items, preprocess, seed_base, jpeg=True):
        self.items, self.preprocess, self.seed_base, self.with_jpeg = items, preprocess, seed_base, jpeg
        tf = preprocess.transforms          # Resize, CenterCrop, to_rgb, ToTensor, Normalize
        self.geom, self.norm = tf[:2], tf[-1]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")           # TDA's read_image
        x_clean = self.preprocess(img)
        base = img
        for t in self.geom:
            base = t(base)
        x01 = torch.from_numpy(np.array(base.convert("RGB"))).permute(2, 0, 1).float().div(255).unsqueeze(0)
        params = T.sample_gate_params(T.gate_generator(self.seed_base + i))
        outs = [x_clean, self.norm(T.gate_copy(x01, params)[0])]
        if self.with_jpeg:
            outs.append(self.norm(T.jpeg(x01)[0]))
        return torch.stack(outs), y, i


def pass_official(model, preprocess, dataset):
    """Replay tda_runner.main's data path for one dataset and record the stream order."""
    orig_getitem = DatasetWrapper.__getitem__
    DatasetWrapper.__getitem__ = lambda self, idx: (*orig_getitem(self, idx), idx)
    try:
        random.seed(1)
        torch.manual_seed(1)
        np.random.seed(1)  # only affects ImageNet-V2 AugMix views; TDA itself never seeds numpy
        loader, classnames, template = tda_utils.build_test_data_loader(dataset, str(DATA), preprocess)
        clip_weights = tda_utils.clip_classifier(classnames, template, model)
        n, c = len(loader.dataset), clip_weights.shape[1]
        store = empty_store(n, clip_weights.shape[0], c)
        labels = torch.full((n,), -1, dtype=torch.long)
        order = []
        for images, target, idx in loader:
            i = int(idx[0])
            put(store, i, tda_utils.get_clip_logits(images, model, clip_weights))
            labels[i] = int(target[0])
            order.append(i)
        impaths = [d.impath for d in loader.dataset.data_source]
    finally:
        DatasetWrapper.__getitem__ = orig_getitem
    store["label"] = labels
    return store, torch.tensor(order), clip_weights.cpu(), classnames, template, impaths


def pass_copies(model, preprocess, clip_weights, items, seed_base, jpeg=True):
    loader = DataLoader(Copies(items, preprocess, seed_base, jpeg), batch_size=1, num_workers=8, shuffle=False)
    n, d, c = len(items), clip_weights.shape[0], clip_weights.shape[1]
    clean, gate = empty_store(n, d, c), empty_store(n, d, c)
    jp = empty_store(n, d, c) if jpeg else None
    w = clip_weights.cuda()
    for x, y, i in loader:
        i = int(i[0])
        put(clean, i, tda_utils.get_clip_logits(x[:, 0], model, w))
        put(gate, i, tda_utils.get_clip_logits(x[:, 1], model, w))
        if jpeg:
            put(jp, i, tda_utils.get_clip_logits(x[:, 2], model, w))
    for s in (clean, gate) + ((jp,) if jpeg else ()):
        s["label"] = torch.tensor([y for _, y in items])
    return clean, gate, jp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="ViT-B/16", choices=["ViT-B/16", "RN50"])
    ap.add_argument("--datasets", nargs="+", default=CD_DATASETS)
    args = ap.parse_args()
    torch.set_num_threads(8)

    model, preprocess = load_clip(args.backbone)
    for ds in args.datasets:
        out_path = features_path(args.backbone, ds)
        if out_path.exists():
            print(f"[skip] {out_path} exists")
            continue
        t0 = time.time()
        test, order, w, classnames, template, impaths = pass_official(model, preprocess, ds)
        res = dict(backbone=args.backbone, dataset=ds, classnames=classnames, template=template,
                   clip_weights=w, test=test, official_order=order, test_impaths=impaths)
        print(f"[{ds}] pass 1: {len(order)} test images in {time.time() - t0:.0f}s, "
              f"zero-shot acc {100 * (test['pred'] == test['label']).float().mean():.2f}")

        if ds != "V":
            test_items = list(zip(impaths, test["label"].tolist()))
            clean, gate, jp = pass_copies(model, preprocess, w, test_items, TEST_SEED_BASE)
            same_pred = (clean["pred"] == test["pred"]).all().item()
            max_diff = (clean["feat"].float() - test["feat"].float()).abs().max().item()
            print(f"[{ds}] pass 2: clean re-run matches pass 1: preds {same_pred}, max |feat diff| {max_diff:.2e}")
            res.update(test_gate=gate, test_jpeg=jp, recheck=dict(same_pred=same_pred, max_feat_diff=max_diff))

            train_items = read_split(ds, "train")
            tr_clean, tr_gate, _ = pass_copies(model, preprocess, w, train_items, TRAIN_SEED_BASE, jpeg=False)
            res.update(train=tr_clean, train_gate=tr_gate, train_impaths=[p for p, _ in train_items])
            print(f"[{ds}] pass 3: {len(train_items)} train images, "
                  f"zero-shot train acc {100 * (tr_clean['pred'] == tr_clean['label']).float().mean():.2f}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, out_path)
        print(f"[{ds}] saved {out_path} ({time.time() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
