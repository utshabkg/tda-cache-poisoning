"""Paths, imports from the vendored TDA code, and CLIP loading shared by all scripts."""
import json
import os
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
TDA_DIR = REPO / "third_party" / "TDA"
ROOT = Path(os.environ.get("TDAP_ROOT", "/media/20TB/datasets/tda-poison"))
DATA = ROOT / "data"          # datasets in the CoOp layout TDA expects
CLIP_DIR = ROOT / "clip"      # CLIP weights
WORK = ROOT / "work"          # features, poison images, raw run outputs
RESULTS = REPO / "results"    # small result tables kept in git
FIGURES = REPO / "figures"

if str(TDA_DIR) not in sys.path:
    sys.path.insert(0, str(TDA_DIR))

import clip                                    # noqa: E402  vendored OpenAI CLIP
import utils as tda_utils                      # noqa: E402  TDA utils.py
from datasets import build_dataset             # noqa: E402
from tda_runner import update_cache, compute_cache_logits  # noqa: E402,F401

CD_DATASETS = ["oxford_pets", "caltech101", "dtd", "eurosat", "oxford_flowers"]
BACKBONES = {"vit_b16": "ViT-B/16", "rn50": "RN50"}
SHORT = {"oxford_pets": "Pets", "caltech101": "Caltech101", "dtd": "DTD",
         "eurosat": "EuroSAT", "oxford_flowers": "Flowers102", "V": "ImageNet-V2"}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def bb_key(backbone):
    """'ViT-B/16' -> 'vit_b16' (used in file names)."""
    return {v: k for k, v in BACKBONES.items()}[backbone]


def load_clip(backbone, fp32=False, device="cuda"):
    """CLIP exactly as TDA loads it (fp16 on GPU). fp32=True gives an fp32 copy for gradients."""
    model, preprocess = clip.load(backbone, device=device, download_root=str(CLIP_DIR))
    model.eval()
    if fp32:
        model = model.float()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, preprocess


def tda_config(dataset):
    """TDA's own per-dataset hyperparameters from the vendored configs/ folder."""
    return tda_utils.get_config_file(str(TDA_DIR / "configs"), dataset)


def split_info(dataset):
    """Image folder and split file of a CoOp-format dataset (via TDA's dataset class)."""
    ds = build_dataset(dataset, str(DATA))
    return ds, ds.image_dir, getattr(ds, "split_path", None)


def read_split(dataset, which):
    """List of (abs_path, label) for split 'train' | 'val' | 'test' from the split_zhou json."""
    _, image_dir, split_path = split_info(dataset)
    with open(split_path) as f:
        items = json.load(f)[which]
    return [(os.path.join(image_dir, p), int(y)) for p, y, _ in items]


def features_path(backbone, dataset):
    return WORK / "features" / bb_key(backbone) / f"{dataset}.pt"


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def gpu_free_mb(idx):
    free, _ = torch.cuda.mem_get_info(idx)
    return free // 2**20
