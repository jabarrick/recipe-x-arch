#!/usr/bin/env python3
"""Sixth internal review: window start, head swap on Dreyer2023, full precision for R1 / R1nc, EOG check.
Post hoc; reads result files only. Intervals as in review5_v29 (wild cluster bootstrap, test inversion); clusters are
dataset x fold (10 for Lee2019-MI + Cho2017; the 10 folds of split 0 for Dreyer2023; t(4) for Lee2019-MI alone).
Usage (repository root): python -m analysis.review6_v33 --out docs/review6
"""
from __future__ import annotations
import argparse, json, os, warnings
import numpy as np, pandas as pd
from .review5_v29 import wild_inv
from .revision_v11 import cluster_mean_ci

warnings.filterwarnings("ignore")
M = ["EEGNet", "CSOANet-v2", "EEGNet-GAP", "CSOANet-v2-flat"]


def cells(paths, tmin=None):
    f = pd.concat([pd.read_csv(p) for p in paths])
    if "tmin" not in f: f["tmin"] = 0.0
    f["tmin"] = f.tmin.fillna(0.0).round(2); f["k"] = f.bacc_f32 / 100 * f.n_trials
    g = f.groupby(["subject", "dataset", "fold", "architecture", "recipe", "tmin"]).agg(y=("bacc_f32", "mean"), k=("k", "mean"), n=("n_trials", "first")).reset_index()
    g["yl"] = np.log((g.k + .5) / (g.n - g.k + .5)); g["cluster"] = g.dataset + ":" + g.fold.astype(str)
    return g


def block(g, label):
    """Crop cost by model and window start, the EEGNet - CSOANet-v2 gap effect and the head-swap changes."""
    out = {}
    meta = g.drop_duplicates("subject").set_index("subject")
    for t in sorted(g.tmin.unique()):
        d = g[g.tmin == t]; o = {}
        for v in ("y", "yl"):
            Y = d.pivot_table(index="subject", columns=["architecture", "recipe"], values=v); cl = meta.cluster.reindex(Y.index).to_numpy()
            have = [m for m in M if (m, "R1") in Y and (m, "R1nc") in Y and not Y[(m, "R1")].isna().any() and not Y[(m, "R1nc")].isna().any()]
            cost = {m: (Y[(m, "R1nc")] - Y[(m, "R1")]) for m in have}; r = {"n_subjects": int(len(Y))}
            for m in have:
                r[f"acc R1nc | {m}"] = round(float(Y[(m, "R1nc")].mean()), 2); r[f"acc R1 | {m}"] = round(float(Y[(m, "R1")].mean()), 2)
                r[f"cost | {m}"] = wild_inv(cost[m].to_numpy(), cl)
            pairs = [("gap effect: EEGNet - CSOANet-v2", "EEGNet", "CSOANet-v2"), ("swap: EEGNet-GAP - EEGNet", "EEGNet-GAP", "EEGNet"),
                     ("swap: CSOANet-v2-flat - CSOANet-v2", "CSOANet-v2-flat", "CSOANet-v2"),
                     ("same head (GAP): EEGNet-GAP - CSOANet-v2", "EEGNet-GAP", "CSOANet-v2"), ("same head (flat): EEGNet - CSOANet-v2-flat", "EEGNet", "CSOANet-v2-flat")]
            for name, a, b in pairs:
                if a in cost and b in cost: r[name] = wild_inv((cost[a] - cost[b]).to_numpy(), cl)
            if "EEGNet" in have and "CSOANet-v2" in have:
                r["lead EEGNet - CSOANet-v2 | R1nc"] = wild_inv((Y[("EEGNet", "R1nc")] - Y[("CSOANet-v2", "R1nc")]).to_numpy(), cl)
            o["pct" if v == "y" else "logit"] = r
        out[f"tmin {t:g}"] = o
    # change of the crop cost with the window start (pct)
    Y = g.pivot_table(index="subject", columns=["architecture", "recipe", "tmin"], values="y"); cl = meta.cluster.reindex(Y.index).to_numpy(); ch = {}
    for m in M:
        for t in (0.5, 1.0):
            try:
                x = (Y[(m, "R1nc", t)] - Y[(m, "R1", t)]) - (Y[(m, "R1nc", 0.0)] - Y[(m, "R1", 0.0)])
                acc = Y[(m, "R1nc", t)] - Y[(m, "R1nc", 0.0)]
            except KeyError:
                continue
            if x.isna().any(): continue
            ch[f"cost at {t:g} s minus cost at 0 | {m}"] = wild_inv(x.to_numpy(), cl)
            ch[f"R1nc accuracy at {t:g} s minus at 0 | {m}"] = wild_inv(acc.to_numpy(), cl)
    out["change with window start"] = ch
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--out", required=True)
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True); R = o.res; V = {}; U = ("F1a", "F1b")
    keep = lambda g: g[g.architecture.isin(M) & g.recipe.isin(["R1", "R1nc"])]
    main_g = keep(cells([f"{R}/{d}/{u}_long.csv" for u in U for d in ("confirmatory", "exploratory_r1nocrop", "headswap")] + [f"{R}/review6/window/{u}_long.csv" for u in U]))
    V["window_main"] = block(main_g, "main")
    for ds in sorted(main_g.dataset.unique()):
        d = main_g[main_g.dataset == ds]; t = d.pivot_table(index=["tmin", "architecture"], columns="recipe", values="y"); t["cost"] = t.R1nc - t.R1
        V[f"window_{ds}_means"] = {f"{a}|{b:g}": {k: round(float(x), 2) for k, x in r.items()} for (b, a), r in t.iterrows()}
    ind = cells([f"{R}/independent/split0/IND_long.csv", f"{R}/review6/window/IND_long.csv", f"{R}/review6/headswap_dreyer/IND_long.csv"])
    ind = keep(ind[ind.fold.notna()]); ind["subject"] = ind.subject.astype(str)
    V["window_dreyer"] = block(ind, "dreyer")
    # full precision R1 / R1nc, Lee2019-MI
    amp = keep(cells([f"{R}/confirmatory/F1a_long.csv", f"{R}/exploratory_r1nocrop/F1a_long.csv"])); fp = keep(cells([f"{R}/review6/fp32_r1/F1a_long.csv"]))
    Ya = amp.pivot_table(index="subject", columns=["architecture", "recipe"], values="y"); Yf = fp.pivot_table(index="subject", columns=["architecture", "recipe"], values="y").reindex(Ya.index)
    c5 = amp.drop_duplicates("subject").set_index("subject").fold.reindex(Ya.index).to_numpy(); F = {}
    def ci(x):
        m, lo, hi, _ = cluster_mean_ci(np.asarray(x, float), c5, .95); return dict(mean=round(float(np.mean(x)), 2), t4=[round(float(lo), 2), round(float(hi), 2)])
    for a in ("EEGNet", "CSOANet-v2"):
        for r in ("R1", "R1nc"):
            F[f"{a} {r}"] = dict(amp=round(float(Ya[(a, r)].mean()), 2), fp32=round(float(Yf[(a, r)].mean()), 2), diff=ci(Yf[(a, r)] - Ya[(a, r)]))
        F[f"cost {a}"] = dict(amp=ci(Ya[(a, "R1nc")] - Ya[(a, "R1")]), fp32=ci(Yf[(a, "R1nc")] - Yf[(a, "R1")]),
                              diff=ci((Yf[(a, "R1nc")] - Yf[(a, "R1")]) - (Ya[(a, "R1nc")] - Ya[(a, "R1")])))
    ga = (Ya[("EEGNet", "R1nc")] - Ya[("EEGNet", "R1")]) - (Ya[("CSOANet-v2", "R1nc")] - Ya[("CSOANet-v2", "R1")])
    gf = (Yf[("EEGNet", "R1nc")] - Yf[("EEGNet", "R1")]) - (Yf[("CSOANet-v2", "R1nc")] - Yf[("CSOANet-v2", "R1")])
    F["gap effect"] = dict(amp=ci(ga), fp32=ci(gf), diff=ci(gf - ga)); V["fp32_R1_Lee"] = F
    # EOG / EMG / EEG decoding on Dreyer2023 (shrinkage LDA), difference from chance with the 10 folds as clusters
    e = pd.read_csv(f"{R}/review6/eog/eog_decoding.csv"); E = {}
    for (w, c), d in e.groupby(["window", "channels"], sort=False):
        s = d.groupby(["subject", "fold"]).bacc.mean().reset_index(); r = wild_inv((s.bacc - 50).to_numpy(), s.fold.astype(str).to_numpy())
        E[f"{c} | {w}"] = dict(bacc=round(float(s.bacc.mean()), 2), lo=round(50 + r["lo"], 2), hi=round(50 + r["hi"], 2), p=r["p"])
    V["eog_dreyer"] = E
    json.dump(V, open(f"{o.out}/review6_v33_V1.0.json", "w"), indent=1, default=float)
    def show(b):
        for t, o_ in b.items():
            if t.startswith("tmin"):
                for k, v in o_["pct"].items(): print(f"  {t:9s} {k:45s} {v}")
                for k, v in o_["logit"].items():
                    if k.startswith(("gap", "swap")): print(f"  {t:9s} LOGIT {k:39s} {v}")
            else:
                for k, v in o_.items(): print(f"  {k:60s} {v}")
    print("MAIN"); show(V["window_main"]); print("DREYER"); show(V["window_dreyer"])
    for k in V:
        if k.endswith("_means"): print(k, V[k])
    print("FP32"); [print(" ", k, v) for k, v in F.items()]
    print("EOG"); [print(" ", k, v) for k, v in E.items()]


if __name__ == "__main__":
    main()
