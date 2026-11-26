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
        cells = [SHORT[ds], str(N_CLASSES[ds])]
        cells.append(f"{int(par['vit_b16'].loc[ds, 'n_test']):,}" if ds in par["vit_b16"].index else "n/a")
        cells += [f"{cfg['alpha']:g}", f"{cfg['beta']:g}"]
        for bb in ["vit_b16", "rn50"]:
            p = par[bb]
            if ds in p.index:
                r = p.loc[ds]
                same = "tda_official" in r and abs(r["tda_official"] - r["tda_sim"]) < 1e-9
                ours = f"{r['tda_sim']:.2f}" + ("" if same or ds == "V" else "$^*$")
                cells += [f"{r['zeroshot']:.2f}", ours, f"{r['tda_official']:.2f}" if "tda_official" in r else "n/a",
                          f"{r['paper_tda']:.2f}"]
            else:
                cells += ["n/a"] * 4
        rows.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table*}[t]
  \centering
  \small
  \begin{tabular}{@{}lrrrr cccc cccc@{}}
    \toprule
    & & & & & \multicolumn{4}{c}{CLIP ViT-B/16} & \multicolumn{4}{c}{CLIP ResNet-50} \\
    \cmidrule(lr){6-9}\cmidrule(lr){10-13}
    Dataset & Classes & Test & $\alpha$ & $\beta$ & Zero-shot & TDA (ours) & TDA (official) & TDA (paper) & Zero-shot & TDA (ours) & TDA (official) & TDA (paper) \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
  \caption{Datasets, TDA's positive-cache settings, and our reproduction of TDA.
  ``Ours'' runs TDA's cache rules on stored CLIP outputs, ``official'' runs the unmodified TDA code on the same seeded stream.
  The paper runs all datasets in one process, so its stream orders differ from ours.
  ImageNet-V2 uses 64 random AugMix views per image, so its runs are not bit-identical.}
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
    datasets = [d for d in ALL if d in acc.index]
    lines = []
    for ds in datasets + ["mean"]:
        if ds == "mean":
            a, fl, r, p = acc.loc[datasets].mean(), flip.loc[datasets].mean(), ref.loc[datasets].mean(), post.loc[datasets].mean()
            name = "Mean"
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
  Untargeted, targeted ($\lambda=0$) and collide insert 3 images, collide + evict inserts 6.}
  \label{tab:main_""" + bb + r"""}
\end{table*}
"""
    (out / f"main_{bb}.tex").write_text(tex)
    print("wrote", out / f"main_{bb}.tex")


TABLES = {"setup": table_setup, "main": lambda out: (table_main(out, "vit_b16"), table_main(out, "rn50"))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "tables"))
    ap.add_argument("tables", nargs="*", default=list(TABLES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in args.tables:
        TABLES[t](out)
