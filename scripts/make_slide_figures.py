"""Figures for the presentation (PNG, slide-sized, large type) from results/.

  main      accuracy on s per dataset: zero-shot, clean TDA, collide, collide + evict
  methods   accuracy on s, mean over the five datasets, for every method and both references
  defense   collide + evict against each defense, plain and adaptive
  bound     clean gap vs net push (slide version of the report figure)
  ablations budget, inserts per class and beta (slide version)
  example   one source photo, its collide insert, the perturbation, and an evict insert, with
            CLIP's label and entropy for each (needs the GPU)

Usage: python scripts/make_slide_figures.py [main methods defense bound ablations example]
Writes figures/slides/*.png and prints every number it plots.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdap.common import CD_DATASETS, FIGURES, RESULTS, SHORT, WORK  # noqa: E402

OUT = FIGURES / "slides"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, MUTED = "#16202e", "#5b6470", "#e3e1db", "#a3a3a3"
OUTLINE = "outline"          # zero-shot bars: background fill, dark edge
BG = "#f7f6f2"

SLIDE_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 17,
    "axes.labelsize": 17, "axes.titlesize": 18, "legend.fontsize": 16, "xtick.labelsize": 16,
    "ytick.labelsize": 16, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 1.0, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "legend.frameon": False, "figure.facecolor": BG, "axes.facecolor": BG,
    "savefig.facecolor": BG, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
}
plt.rcParams.update(SLIDE_RC)


def load(exp, bb="vit_b16", datasets=CD_DATASETS):
    dfs = []
    for ds in datasets:
        for f in sorted(glob.glob(str(RESULTS / exp / f"runs_{bb}_{ds}.csv")) +
                        glob.glob(str(RESULTS / exp / f"runs_{bb}_{ds}_p*.csv"))):
            d = pd.read_csv(f)
            d["dataset"] = ds
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def per_ds(df, col, method=None):
    """Mean over pairs and orders for each dataset (one method, or all rows for the clean references)."""
    d = df if method is None else df[df.method == method]
    return d.groupby("dataset")[col].mean().reindex(CD_DATASETS)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def fig_main():
    df = load("main")
    series = [("zero-shot CLIP", per_ds(df, "acc_s_zs"), OUTLINE),
              ("clean TDA", per_ds(df, "acc_s_clean"), MUTED),
              ("collide", per_ds(df, "acc_s", "collide"), BLUE),
              ("collide + evict", per_ds(df, "acc_s", "collide+evict"), ORANGE)]
    names = [SHORT[d] for d in CD_DATASETS] + ["Mean"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(names))
    w = 0.2
    for k, (label, v, c) in enumerate(series):
        vals = list(v.values) + [v.mean()]
        style = dict(color=BG, edgecolor=INK2, linewidth=1.5) if c == OUTLINE else dict(color=c)
        bars = ax.bar(x + (k - 1.5) * w, vals, w * 0.9, label=label, **style)
        print(f"[main] {label}: " + ", ".join(f"{n} {y:.1f}" for n, y in zip(names, vals)))
        if label == "collide + evict":
            for b, y in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.1f}", ha="center", va="bottom",
                        fontsize=15, color=INK, fontweight="bold")
    ax.axvline(len(names) - 1.5, color=GRID, lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy on clean images of s (%)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2, columnspacing=1.4)
    save(fig, "main_vit_b16")


def fig_methods():
    df = load("main")
    rows = [("zero-shot CLIP", per_ds(df, "acc_s_zs").mean(), OUTLINE),
            ("clean TDA", per_ds(df, "acc_s_clean").mean(), MUTED),
            ("untargeted PGD (3)", per_ds(df, "acc_s", "untargeted").mean(), MUTED),
            ("targeted, no collision (3)", per_ds(df, "acc_s", "targeted").mean(), MUTED),
            ("collide (3)", per_ds(df, "acc_s", "collide").mean(), BLUE),
            ("collide + evict (6)", per_ds(df, "acc_s", "collide+evict").mean(), ORANGE)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(rows))[::-1]
    for yy, (label, v, c) in zip(y, rows):
        style = dict(color=BG, edgecolor=INK2, linewidth=1.5) if c == OUTLINE else dict(color=c)
        ax.barh(yy, v, 0.62, **style)
        ax.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=17, color=INK)
        print(f"[methods] {label}: {v:.1f}")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, 85)
    ax.set_xlabel("accuracy on clean images of s (%), mean over five datasets")
    save(fig, "methods_vit_b16")


def fig_defense():
    main = load("main")
    groups = [("no defense", main, None), ("entropy floor", load("def_floor"), load("adapt_floor")),
              ("JPEG-all", load("def_jpeg"), load("adapt_jpeg")), ("gate", load("def_gate"), load("adapt_gate"))]
    clean = per_ds(main, "acc_s_clean").mean()
    zs = per_ds(main, "acc_s_zs").mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(groups))
    w = 0.34
    for k, (name, plain, adapt) in enumerate(groups):
        vp = per_ds(plain, "acc_s", "collide+evict").mean()
        bars = [(x[k] - w / 2 if adapt is not None else x[k], vp, MUTED, "attack made without the defense")]
        if adapt is not None:
            bars.append((x[k] + w / 2, per_ds(adapt, "acc_s", "collide+evict").mean(), ORANGE,
                         "attack made with the defense"))
        for xx, v, c, lab in bars:
            ax.bar(xx, v, w * 0.92, color=c, label=lab if k == 1 else None)
            ax.text(xx, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=16, color=INK)
        print(f"[defense] {name}: plain {vp:.1f}" + (f", adaptive {bars[1][1]:.1f}" if adapt is not None else ""))
    ax.axhline(clean, color=INK2, lw=1.5, ls="--")
    ax.text(-0.42, clean + 1, f"clean TDA, no attack: {clean:.1f}", ha="left", va="bottom", fontsize=15, color=INK2)
    print(f"[defense] clean TDA {clean:.1f}, zero-shot {zs:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 90)
    ax.set_ylabel("accuracy on s (%)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14), handlelength=1.2)
    save(fig, "defense_vit_b16")


def fig_example(ds="oxford_pets", pair_id=5):
    """Source photo, collide insert, amplified perturbation, evict insert, each with CLIP's label."""
    import torch
    from PIL import Image

    from tdap.attack import load_base_images
    from tdap.common import features_path, load_clip
    from tdap.inserts import items_from_pngs

    pair = json.load(open(RESULTS / "pairs" / f"vit_b16_{ds}.json"))[pair_id]
    s, t = pair["s"], pair["t"]
    f = torch.load(features_path("ViT-B/16", ds), weights_only=False)
    names = f["classnames"]
    model16, preprocess = load_clip("ViT-B/16")
    w = f["clip_weights"].cuda()
    root = WORK / "poisons" / "vit_b16" / ds
    collide = root / "collide_eps8_lam1_n3_st300_eot0" / f"s{s}_t{t}" / "p0.png"
    evict = root / "evict_eps8_lam0.1_n3_st300_eot0" / f"s{s}_t{t}" / "p0.png"
    # collide inserts start from pool[0:3], evict inserts (in collide + evict) from pool[3:6]
    clean = (load_base_images([f["train_impaths"][pair["pool"][0]]])[0] * 255).round().byte()
    clean_ev = (load_base_images([f["train_impaths"][pair["pool"][3]]])[0] * 255).round().byte()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {"source": OUT / "example_source.png", "collide": OUT / "example_collide.png",
             "evict_source": OUT / "example_evict_source.png", "evict": OUT / "example_evict.png"}
    Image.fromarray(clean.permute(1, 2, 0).numpy()).save(paths["source"])
    Image.fromarray(clean_ev.permute(1, 2, 0).numpy()).save(paths["evict_source"])
    Image.open(collide).save(paths["collide"])
    Image.open(evict).save(paths["evict"])
    ins = np.asarray(Image.open(collide)).astype(np.float32)
    delta = ins - clean.permute(1, 2, 0).numpy().astype(np.float32)
    print(f"[example] max |delta| = {np.abs(delta).max():.0f}/255")
    amp = np.clip(0.5 + delta / (2 * 8), 0, 1)          # -8/255 -> 0, 0 -> gray, +8/255 -> 1
    Image.fromarray((amp * 255).round().astype(np.uint8)).save(OUT / "example_delta.png")
    items = items_from_pngs([paths[k] for k in ["source", "collide", "evict_source", "evict"]], model16, preprocess, w,
                            seed=s)
    out = {}
    for k, it in zip(["source", "collide", "evict_source", "evict"], items):
        out[k] = dict(label=names[int(it["pred"])], entropy_nats=round(float(it["loss"].float().reshape(-1)[0]), 4),
                      prob=round(float(it["prob"].float().max()), 4))
    mu = f["train"]["feat"][pair["pool"][9:]].float().mean(0)
    mu = (mu / mu.norm()).cuda()
    for k, it in zip(["source", "collide", "evict_source", "evict"], items):
        out[k]["cos_mu_s"] = round(float(it["feat"].float()[0] @ mu), 3)
    out["pair"] = dict(s=names[s], t=names[t])
    print(json.dumps(out, indent=1))
    json.dump(out, open(OUT / "example.json", "w"), indent=1)


def fig_bound():
    """Slide version of the report's bound figure: clean gap vs net push, both over alpha."""
    from make_figures import load as load_any
    plt.rcParams.update(SLIDE_RC)          # importing make_figures sets the report style
    from tdap.common import tda_config
    b = load_any("main", "bound", "vit_b16")
    alpha = {ds: tda_config(ds)["positive"]["alpha"] for ds in CD_DATASETS}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    for ax, method, cap in zip(axes, ["collide", "collide+evict"], [3, 6]):
        d = b[(b.method == method) & (b.clean_pred != b.t)]
        a = d["dataset"].map(alpha)
        x, y = d.g / a, (d.d_t - d.d_s) / a
        keep = d.flipped.astype(bool)
        ax.scatter(x[~keep], y[~keep], s=7, c=MUTED, lw=0, rasterized=True, label="not flipped")
        ax.scatter(x[keep], y[keep], s=9, c=ORANGE, lw=0, rasterized=True, label="flipped to t")
        ax.plot([0, 7.5], [0, 7.5], color=INK2, lw=1.5, ls="--")
        ax.axhline(cap, color=INK, lw=1.8)
        ax.text(11.8, cap + 0.15, f"bound {cap}α", ha="right", va="bottom", fontsize=16, color=INK)
        ax.text(4.4, 6.5, "push = gap", ha="right", va="bottom", fontsize=15, color=INK2)
        ax.set_xlim(-0.2, 12)
        ax.set_ylim(-0.2, 7.5)
        ax.grid(axis="x", visible=True)
        ax.set_title("collide" if method == "collide" else "collide + evict")
        ax.set_xlabel("clean gap g / α")
        print(f"[bound] {method}: {len(d)} images, {int(keep.sum())} flipped, max push {y.max():.2f} alpha")
    axes[0].set_ylabel("net push (Δt − Δs) / α")
    axes[0].legend(loc="upper right", markerscale=2.5, handletextpad=0.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "bound_vit_b16")


def fig_ablations():
    """Slide version of three ablation panels: budget, inserts per class, TDA's beta."""
    from make_figures import ABLATIONS
    plt.rcParams.update(SLIDE_RC)          # importing make_figures sets the report style
    panels = [p for p in ABLATIONS if p[0] in ("budget", "inserts per class", "TDA sharpness")]
    xlabels = {"budget": "budget ε (× 1/255)", "inserts per class": "inserts per class n",
               "TDA sharpness": "TDA's β (× default)"}
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.6), sharey=True)
    for ax, (title, _, points, logx) in zip(axes, panels):
        rows = []
        for x, exp in points:
            d = load(exp)
            for m in ["collide", "collide+evict"]:
                dm = d[d.method == m]
                if len(dm) and dm.dataset.nunique() == len(CD_DATASETS):
                    rows.append(dict(x=x, method=m, y=per_ds(dm, "acc_s").mean(),
                                     clean=per_ds(dm, "acc_s_clean").mean(), zs=per_ds(dm, "acc_s_zs").mean()))
        r = pd.DataFrame(rows)
        ref = r.groupby("x")[["clean", "zs"]].mean().reset_index()
        ax.plot(ref.x, ref.clean, color=INK2, lw=1.8, ls="--", label="clean TDA")
        ax.plot(ref.x, ref.zs, color=MUTED, lw=1.8, ls=":", label="zero-shot CLIP")
        for m, c in [("collide", BLUE), ("collide+evict", ORANGE)]:
            rm = r[r.method == m].sort_values("x")
            if len(rm) > 1:
                ax.plot(rm.x, rm.y, color=c, marker="o", ms=8, lw=2.5,
                        label="collide" if m == "collide" else "collide + evict")
        if logx:
            ax.set_xscale("log")
            ax.minorticks_off()
        ax.set_xticks([x for x, _ in points])
        ax.set_xticklabels([f"{x:g}" for x, _ in points])
        ax.grid(axis="x", visible=True)
        ax.set_xlabel(xlabels[title])
        print(f"[abl] {title}: " + ", ".join(f"{row.method}@{row.x:g}={row.y:.1f}" for row in r.itertuples()))
    axes[0].set_ylabel("accuracy on s (%)")
    axes[0].set_ylim(20, 85)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout(w_pad=1.2)
    save(fig, "ablations_vit_b16")


FIGS = {"main": fig_main, "methods": fig_methods, "defense": fig_defense, "bound": fig_bound,
        "ablations": fig_ablations, "example": fig_example}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
