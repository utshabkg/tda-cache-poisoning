# Poisoning the Test-Time Cache of Vision-Language Models

Course project for CS 5404 Introduction to Computer Vision (Missouri S&T, Fall 2026).
The base paper is TDA, *Efficient Test-Time Adaptation of Vision-Language Models*
(Karmanov et al., CVPR 2024).

TDA adapts CLIP while it labels a stream of test images. It keeps a small cache of
confident test images (three per class) and lets them vote on later predictions. The
cache is written by the test stream itself. This project asks whether a few crafted
images inserted into the stream can take over one class's cache slots and push later
clean images of another class into that class. It also asks whether a cheap check at
cache admission can stop this without losing TDA's gains.

## Setup

```bash
bash scripts/setup_env.sh      # conda env "tdap": Python 3.10, PyTorch 2.5.1 + CUDA 12.1
bash scripts/download_data.sh  # datasets (CoOp layout) and CLIP weights, about 7 GB
```

Data, CLIP weights, features and poison images live under `$TDAP_ROOT`
(default `/media/20TB/datasets/tda-poison`), never inside the repo.
The download script uses current mirrors for three datasets whose original links are dead
(Caltech101 from CaltechDATA, EuroSAT and ImageNet-V2 from Hugging Face).

Long jobs run in detached byobu sessions through `scripts/launch.sh`:

```bash
bash scripts/launch.sh feat-vit 0 python scripts/extract_features.py --backbone ViT-B/16
```

## Pipeline

1. `scripts/extract_features.py` computes CLIP outputs (fp16, batch size 1, exactly as TDA
   does) for every test image in TDA's own stream order, plus one consistency-gate copy and
   one JPEG copy per image, and the same for the train split.
2. `scripts/parity_check.py` runs TDA on those features and compares it with the unmodified
   official runner in `third_party/TDA`.

More steps (attack, bound analysis, defense, adaptive attack) are added as they are built.

## Reproduction of TDA (CLIP ViT-B/16)

`results/parity_vit_b16.csv`. "Ours" runs TDA over pre-computed features, "official"
runs `third_party/TDA/tda_runner.py` on the same dataset alone.

| Dataset | Zero-shot | TDA (ours) | TDA (official) | TDA (paper) |
|---|---|---|---|---|
| DTD | 44.09 | 44.86 | 44.86 | 47.40 |

## Layout

```
tdap/          library code (paths, transforms, TDA loop over features)
scripts/       entry points (setup, download, feature extraction, experiments)
third_party/   unmodified TDA code at commit e697fb0 (MIT), with OpenAI CLIP
results/       small result tables (CSV/JSON) that the report numbers come from
figures/       figures made from results/
```

## Credits

TDA code by Karmanov et al. (MIT). CLIP by OpenAI (MIT). Dataset splits from CoOp
(Zhou et al.).
