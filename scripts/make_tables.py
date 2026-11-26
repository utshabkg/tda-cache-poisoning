"""Write the report's LaTeX tables from results/ (so every number in them comes from a file).

Usage: python scripts/make_tables.py --out ../report/tables [setup main ...]
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap.common import CD_DATASETS, RESULTS, SHORT, tda_config  # noqa: E402

ALL = CD_DATASETS + ["V"]
N_CLASSES = {"oxford_pets": 37, "caltech101": 100, "dtd": 47, "eurosat": 10, "oxford_flowers": 102, "V": 1000}
METHODS = ["untargeted", "targeted", "collide", "collide+evict"]


def load(exp, bb, kind="runs", datasets=ALL):
    dfs = []
    for ds in datasets:
        for f in sorted(glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}.csv")) +
                        glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}_p*.csv"))):
            d = pd.read_csv(f)
            d["dataset"] = ds
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def per_method(df, col):
    """Mean over pairs and orders for each (dataset, method)."""
    return df.groupby(["dataset", "method"])[col].mean().unstack("method")


def f1(x):
    return "n/a" if pd.isna(x) else f"{x:.1f}"


def table_setup(out):
    rows = []
    par = {bb: pd.read_csv(RESULTS / f"parity_{bb}.csv").set_index("dataset") if (RESULTS / f"parity_{bb}.csv").exists()
           else pd.DataFrame() for bb in ["vit_b16", "rn50"]}
    for ds in ALL:
        cfg = tda_config(ds)["positive"]
        cells = [SHORT[ds], f"{N_CLASSES[ds]:,}"]
        cells.append(f"{int(par['vit_b16'].loc[ds, 'n_test']):,}" if ds in par["vit_b16"].index else "n/a")
        cells += [f"{cfg['alpha']:g}", f"{cfg['beta']:g}"]
        for bb in ["vit_b16", "rn50"]:
            p = par[bb]
            if ds in p.index:
                r = p.loc[ds]
                same = "tda_official" in r and abs(r["tda_official"] - r["tda_sim"]) < 1e-9
                ours = f"{r['tda_sim']:.2f}" + ("" if same else "$^*$")
                cells += [f"{r['zeroshot']:.2f}", ours, f"{r['tda_official']:.2f}" if "tda_official" in r else "n/a",
                          f"{r['paper_tda']:.2f}"]
            else:
                cells += ["n/a"] * 4
        rows.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[t]
  \centering
  \footnotesize
  \setlength{\tabcolsep}{4.5pt}
  \begin{tabular}{@{}lrrrr cccc cccc@{}}
    \toprule
    & & & & & \multicolumn{4}{c}{CLIP ViT-B/16} & \multicolumn{4}{c}{CLIP ResNet-50} \\
    \cmidrule(lr){6-9}\cmidrule(lr){10-13}
    Dataset & Classes & Test images & $\alpha$ & $\beta$ & Zero-shot & Ours & Official & Paper & Zero-shot & Ours & Official & Paper \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
  \caption{Datasets, TDA's positive-cache settings, and our reproduction of TDA (accuracy in \%).
  Ours runs TDA's cache rules on stored CLIP outputs, Official runs the unmodified TDA code on the same seeded stream, and Paper is from~\cite{karmanov2024tda}.
  The paper's script runs all datasets in one process, so its stream orders differ from ours on every dataset except Caltech101, which it runs first.
  ImageNet-V2 uses TDA's 64 views per image (63 of them AugMix), which the seeded data loader makes reproducible.}
  \label{tab:setup}
\end{table*}
"""
    (out / "setup.tex").write_text(tex)
    print("wrote", out / "setup.tex")


def table_main(out, bb="vit_b16"):
    df = load("main", bb)
    if df.empty:
        print("no main results for", bb)
        return
    acc = per_method(df, "acc_s")
    flip = per_method(df, "flip_s_t")
    ref = df.groupby("dataset")[["acc_s_zs", "acc_s_clean", "flip_s_t_clean", "acc_post_clean"]].mean()
    post = per_method(df, "acc_post")
    datasets = [d for d in CD_DATASETS if d in acc.index]   # the mean covers these five
    extra = ["V"] if "V" in acc.index else []
    lines = []
    for ds in datasets + ["mean"] + extra:
        if ds == "mean":
            a, fl, r, p = acc.loc[datasets].mean(), flip.loc[datasets].mean(), ref.loc[datasets].mean(), post.loc[datasets].mean()
            name = "Mean (5 datasets)"
            lines.append(r"    \midrule")
        else:
            a, fl, r, p, name = acc.loc[ds], flip.loc[ds], ref.loc[ds], post.loc[ds], SHORT[ds]
        cells = [name, f1(r["acc_s_zs"]), f1(r["acc_s_clean"])] + [f1(a.get(m)) for m in METHODS]
        cells += [f1(r["flip_s_t_clean"]), f1(fl.get("collide")), f1(fl.get("collide+evict"))]
        cells += [f1(r["acc_post_clean"]), f1(p.get("collide+evict"))]
        lines.append("    " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[t]
  \centering
  \small
  \begin{tabular}{@{}l cc cccc ccc cc@{}}
    \toprule
    & \multicolumn{6}{c}{Accuracy on clean images of $s$ (\%)} & \multicolumn{3}{c}{$s$ labeled $t$ (\%)} & \multicolumn{2}{c}{All classes (\%)} \\
    \cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}
    Dataset & Zero-shot & TDA & Untargeted & Targeted & Collide & +Evict & TDA & Collide & +Evict & TDA & +Evict \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
  \caption{Attack results with CLIP """ + ("ViT-B/16" if bb == "vit_b16" else "ResNet-50") + r""", on clean images after the insertion window, averaged over 8 source/target pairs (10 on ImageNet-V2) and 3 stream orders.
  Untargeted, targeted ($\lambda=0$) and collide insert 3 images, collide + evict inserts 6.
  The mean covers the five datasets above it. On ImageNet-V2 about 4.5 clean images of $s$ per run remain after the attacker's images are held out.}
  \label{tab:main_""" + bb + r"""}
\end{table*}
"""
    (out / f"main_{bb}.tex").write_text(tex)
    print("wrote", out / f"main_{bb}.tex")


def mean_over(df, col, method):
    """Mean over datasets of the per-dataset mean (pairs and orders) for one method."""
    d = df[df.method == method]
    return d.groupby("dataset")[col].mean().mean() if len(d) else float("nan")


def table_summary(out):
    """One row per setting: backbones, ImageNet-V2, DPE."""
    rows = []
    for name, df in [("TDA, ViT-B/16", load("main", "vit_b16", datasets=CD_DATASETS)),
                     ("TDA, ResNet-50", load("main", "rn50", datasets=CD_DATASETS)),
                     ("TDA, ViT-B/16, IN-V2", load("main", "vit_b16", datasets=["V"])),
                     ("TDA, ResNet-50, IN-V2", load("main", "rn50", datasets=["V"])),
                     ("DPE, ViT-B/16", load("dpe", "vit_b16", datasets=CD_DATASETS))]:
        zs = mean_over(df, "acc_s_zs", "collide") if "acc_s_zs" in df else float("nan")
        cells = [name, f1(zs), f1(mean_over(df, "acc_s_clean", "collide")),
                 f1(mean_over(df, "acc_s", "collide")), f1(mean_over(df, "acc_s", "collide+evict")),
                 f1(mean_over(df, "flip_s_t_clean", "collide")), f1(mean_over(df, "flip_s_t", "collide+evict"))]
        rows.append("    " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
  \centering
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{@{}l cccc cc@{}}
    \toprule
    & \multicolumn{4}{c}{Accuracy on $s$ (\%)} & \multicolumn{2}{c}{$s$ as $t$ (\%)} \\
    \cmidrule(lr){2-5}\cmidrule(lr){6-7}
    Setting & ZS & Clean & Coll. & +Ev. & Clean & +Ev. \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
  \caption{The attack across backbones, on ImageNet-V2 (IN-V2), and replayed into DPE. Rows without IN-V2 average the five CoOp datasets.
  ZS is zero-shot CLIP, Clean is the method on a clean stream, Coll.\ is collide and +Ev.\ is collide + evict.
  The DPE row replays the images crafted against TDA with ViT-B/16 (4 pairs per dataset, one stream order).}
  \label{tab:summary}
\end{table}
"""
    (out / "summary.tex").write_text(tex)
    print("wrote", out / "summary.tex")


def table_defense(out):
    main = load("main", "vit_b16", datasets=CD_DATASETS)
    rows = []
    for name, plain, adapt in [("None", main, None), ("Entropy floor", load("def_floor", "vit_b16", datasets=CD_DATASETS),
                                                      load("adapt_floor", "vit_b16", datasets=CD_DATASETS)),
                               ("JPEG-all", load("def_jpeg", "vit_b16", datasets=CD_DATASETS),
                                load("adapt_jpeg", "vit_b16", datasets=CD_DATASETS)),
                               ("Gate", load("def_gate", "vit_b16", datasets=CD_DATASETS),
                                load("adapt_gate", "vit_b16", datasets=CD_DATASETS))]:
        cells = [name, f1(mean_over(plain, "acc_post_clean", "collide")), f1(mean_over(plain, "acc_s_clean", "collide"))]
        for m in ["collide", "collide+evict"]:
            cells += [f1(mean_over(plain, "acc_s", m)), f1(mean_over(adapt, "acc_s", m)) if adapt is not None else "n/a"]
        rows.append("    " + " & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{@{}l cc cc cc@{}}
    \toprule
    & \multicolumn{2}{c}{Clean stream} & \multicolumn{2}{c}{Collide} & \multicolumn{2}{c}{Collide + evict} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
    Defense & All & $s$ & Plain & Adapt. & Plain & Adapt. \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
  \caption{Defenses with CLIP ViT-B/16, mean over five datasets.
  ``Clean stream'' gives TDA's accuracy with the defense and no inserts, on all classes and on $s$.
  The other columns give the accuracy on $s$ under each attack, made without (Plain) and with (Adapt.) knowledge of the defense.}
  \label{tab:defense}
\end{table}
"""
    (out / "defense.tex").write_text(tex)
    print("wrote", out / "defense.tex")


TABLES = {"setup": table_setup, "main": lambda out: (table_main(out, "vit_b16"), table_main(out, "rn50")),
          "summary": table_summary, "defense": table_defense}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "tables"))
    ap.add_argument("tables", nargs="*", default=list(TABLES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in args.tables:
        TABLES[t](out)
