#!/usr/bin/env python3
"""Sixth internal review, last two runs (post hoc): head swap on PhysioNet-MI; within-subject evaluation under R1nc.
PhysioNet-MI: 105 subjects, 5 folds x 2 seeds; t(4) intervals with folds as clusters. Within subjects (Lee2019-MI,
session 1 -> 2): every subject has their own networks, so intervals are over the 54 subjects (t, 53 df).
Usage (repository root): python -m analysis.review6b_v36 --out docs/review6"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
from .revision_v11 import cluster_mean_ci
warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--out", required=True); o = ap.parse_args(); R = o.res; V = {}
    f = pd.concat([pd.read_csv(f"{R}/physionet_r1nc/PN_r1nc_long.csv"), pd.read_csv(f"{R}/review6/headswap_physionet/PN_r1nc_long.csv")])
    runs = f.groupby(["architecture", "recipe", "fold", "seed"]).ngroups; fl = int(f.groupby(["architecture", "recipe", "fold", "seed"]).training_failure.first().sum())
    g = f.groupby(["subject", "fold", "architecture", "recipe"]).bacc_f32.mean().reset_index(name="y"); Y = g.pivot_table(index="subject", columns=["architecture", "recipe"], values="y")
    cl = g.drop_duplicates("subject").set_index("subject").fold.reindex(Y.index).to_numpy()
    def ci(x):
        x = np.asarray(x, float); m, lo, hi, _ = cluster_mean_ci(x, cl, .95); return dict(mean=round(float(x.mean()), 2), lo=round(float(lo), 2), hi=round(float(hi), 2))
    P = {"n_subjects": int(len(Y)), "runs": int(runs), "flagged": fl}; cost = {}
    for a in sorted({c[0] for c in Y.columns}):
        cost[a] = Y[(a, "R1nc")] - Y[(a, "R1")]; P[f"acc R1 | {a}"] = round(float(Y[(a, "R1")].mean()), 2); P[f"acc R1nc | {a}"] = round(float(Y[(a, "R1nc")].mean()), 2); P[f"cost | {a}"] = ci(cost[a])
    for n, a, b in [("gap effect: EEGNet - CSOANet-v2", "EEGNet", "CSOANet-v2"), ("swap: EEGNet-GAP - EEGNet", "EEGNet-GAP", "EEGNet"), ("swap: CSOANet-v2-flat - CSOANet-v2", "CSOANet-v2-flat", "CSOANet-v2"),
                    ("same head (GAP): EEGNet-GAP - CSOANet-v2", "EEGNet-GAP", "CSOANet-v2"), ("same head (flat): EEGNet - CSOANet-v2-flat", "EEGNet", "CSOANet-v2-flat"),
                    ("flatten heads minus global-average heads (mean of two)", None, None)]:
        P[n] = ci(cost[a] - cost[b]) if a else ci((cost["EEGNet"] + cost["CSOANet-v2-flat"]) / 2 - (cost["EEGNet-GAP"] + cost["CSOANet-v2"]) / 2)
    V["physionet_headswap"] = P
    w = pd.concat([pd.read_csv(f"{R}/confirmatory/F2_long.csv"), pd.read_csv(f"{R}/review6/within_r1nc/F2_long.csv")]); w = w[w.architecture.isin(["EEGNet", "CSOANet-v2"]) & w.recipe.isin(["R1", "R1nc", "R4"])]
    W = w.groupby(["subject", "architecture", "recipe"]).bacc_f32.mean().unstack(["architecture", "recipe"]); n = len(W)
    def cs(x):
        x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return dict(mean=round(float(m), 2), lo=round(float(m - h), 2), hi=round(float(m + h), 2), p=round(float(stats.ttest_1samp(x, 0).pvalue), 4))
    q = w[w.recipe == "R1nc"]; S = {"n_subjects": int(n), "runs_R1nc": int(q.groupby(["subject", "architecture", "seed"]).ngroups), "flagged_R1nc": int(q.groupby(["subject", "architecture", "seed"]).training_failure.first().sum())}
    for a in ("EEGNet", "CSOANet-v2"):
        for r in ("R1", "R1nc", "R4"): S[f"acc {r} | {a}"] = round(float(W[(a, r)].mean()), 2)
        S[f"cost (R1nc - R1) | {a}"] = cs(W[(a, "R1nc")] - W[(a, "R1")]); S[f"R1nc - R4 | {a}"] = cs(W[(a, "R1nc")] - W[(a, "R4")])
    S["gap effect: EEGNet - CSOANet-v2 (R1nc - R1)"] = cs((W[("EEGNet", "R1nc")] - W[("EEGNet", "R1")]) - (W[("CSOANet-v2", "R1nc")] - W[("CSOANet-v2", "R1")]))
    S["lead EEGNet - CSOANet-v2 | R1nc"] = cs(W[("EEGNet", "R1nc")] - W[("CSOANet-v2", "R1nc")]); S["lead EEGNet - CSOANet-v2 | R1"] = cs(W[("EEGNet", "R1")] - W[("CSOANet-v2", "R1")])
    V["within_r1nc"] = S; os.makedirs(o.out, exist_ok=True); json.dump(V, open(f"{o.out}/review6b_v36_V1.0.json", "w"), indent=1)
    for k, v in V.items():
        print(k); [print("  ", a, b) for a, b in v.items()]


if __name__ == "__main__":
    main()
