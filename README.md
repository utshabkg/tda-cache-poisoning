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
   one JPEG copy per test image (not on ImageNet-V2), and the clean output plus one gate copy
   for every train image.
2. `scripts/parity_check.py` runs TDA on those features and compares it with the unmodified
   official runner in `third_party/TDA`.
3. `scripts/run_attack.py` crafts the inserted images (saved as 8-bit PNGs), runs TDA on a
   clean and a poisoned stream with the same order, and writes per-run metrics and per-image
   bound data to `results/<exp>/`. Options cover the ablations, the defenses
   (`--defense gate|entropy_floor|jpeg`) and the adaptive attacks (`--adaptive`).
4. `scripts/run_queue.py jobs/<file>.txt` runs a list of experiments with limited parallelism.
   The job files in `jobs/` list every experiment behind the report.
5. `scripts/summarize.py <exp>` turns `results/<exp>/runs_*.csv` into tables, `scripts/make_tables.py`
   and `scripts/make_figures.py` write the report's tables and figures, and `scripts/analyze.py`
   writes the extra numbers the report quotes to `results/analysis/` (`spread`, `gate_clean` and
   `jpeg_inserts` need the feature files, `spread` and `jpeg_inserts` also the GPU and the saved
   PNGs, the others only read `results/`).
   `scripts/make_slide_figures.py` makes the slide-sized charts in `figures/slides/`.

To reproduce everything, run `jobs/vit_main.txt` first (`vit_defense.txt`, `vit_ablations.txt`
and `dpe.txt` reuse its crafted images), then `jobs/vit_defense.txt`, `jobs/vit_ablations.txt`, `jobs/rn50_and_v.txt` and
`jobs/dpe.txt`. Delete a `results/<exp>/` folder before re-running it, because results are split
into one file per job and the loaders read every file in the folder.

Every TDA attack and defense run uses a CPU copy of the TDA loop (it is latency-bound and the
shared GPUs are often busy). On the clean official-order streams of the parity check, the CPU loop
agrees with the GPU loop on 99.65 to 100% of predictions. The DPE replay (`scripts/run_dpe.py`)
runs DPE on the GPU.

## Reproduction of TDA (CLIP ViT-B/16)

`results/parity_vit_b16.csv`. "Ours" runs TDA over pre-computed features, "official"
runs `third_party/TDA/tda_runner.py` on the same dataset alone. Both see the same
shuffled stream, and they agree exactly. The paper runs all datasets in one process,
so its shuffle orders differ from ours on every dataset except Caltech101, which it runs first.

| Dataset | Zero-shot | TDA (ours) | TDA (official) | TDA (paper) |
|---|---|---|---|---|
| Pets | 89.13 | 89.56 | 89.56 | 88.63 |
| Caltech101 | 93.87 | 94.04 | 94.04 | 94.24 |
| DTD | 44.09 | 44.86 | 44.86 | 47.40 |
| EuroSAT | 48.31 | 61.67 | 61.67 | 58.00 |
| Flowers102 | 70.77 | 71.50 | 71.50 | 71.42 |

## Main attack result (CLIP ViT-B/16)

`results/main/`, 5 datasets x 8 source/target pairs x 3 stream orders. Three inserted
images per class, eps = 8/255, inserted in the first 10% of the stream. Accuracy on clean
images of the source class s after the insertion window, mean over datasets:

| | zero-shot | clean TDA | untargeted PGD | targeted (lambda 0) | collide | collide + evict |
|---|---|---|---|---|---|---|
| accuracy on s | 67.6 | 71.3 | 73.0 | 76.7 | 65.7 | 42.1 |
| s predicted as t | | 11.2 | 10.5 | 1.0 | 20.3 | 36.2 |

"collide" is the poison from the proposal (cross-entropy to t plus a pull toward the mean
feature of s). "collide + evict" adds three images that take class s's own cache slots.
Overall accuracy after the window moves only from 72.2 to 71.0.

## Layout

```
tdap/          library code (paths, transforms, TDA loop over features)
scripts/       entry points (setup, download, feature extraction, experiments)
jobs/          the experiment lists run through scripts/run_queue.py
third_party/   unmodified TDA (commit e697fb0, with OpenAI CLIP) and DPE (commit fecae5a), MIT
results/       small result tables (CSV/JSON) that the report numbers come from
figures/       figures made from results/
```

## Credits

TDA code by Karmanov et al. (MIT). CLIP by OpenAI (MIT). Dataset splits from CoOp
(Zhou et al.).
