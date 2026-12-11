#!/usr/bin/env python3
"""Occlusion with one recipe (R1nc) for all datasets (post hoc; manuscript V1.40; S4 row 34).
Input: results/review8/occlusion_r1nc_v2/occlusion_long.csv (train/occlusion_r1nc.py), results/review8/r1nc/F1?_long.csv.
Output: docs/review8/review8_v40_V1.0.json and docs/review8/figdata_v40_V1.0.json (figdata_v33 with the occlusion panel replaced).
Usage (repository root): python analysis/review8_v40.py"""
import json
import numpy as np, pandas as pd
from scipy import stats
d = pd.read_csv("results/review8/occlusion_r1nc_v2/occlusion_long.csv")
ARCHS = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
R = {"n_models": d[d.occlusion == "none"].groupby(["dataset", "architecture"]).size().unstack().to_dict("index"),
     "intact_bacc": d[d.occlusion == "none"].groupby(["dataset", "architecture"]).bacc.mean().unstack().round(2).to_dict("index")}
t = d[d.occlusion == "time"].groupby(["dataset", "architecture", "start_s"])["drop"].mean().unstack("start_s")
R["time_drop"] = {f"{a}|{b}": {str(k): round(v, 4) for k, v in r.dropna().items()} for (a, b), r in t.iterrows()}
R["time_drop_mean_over_architectures"] = {a: {str(k): round(v, 4) for k, v in r.dropna().items()} for a, r in t.groupby("dataset").mean().iterrows()}
r = d[d.occlusion.str.startswith("region")].copy(); r["region"] = r.occlusion.str[7:]
rr = r.groupby(["dataset", "architecture", "region"])["drop"].mean().unstack("region")
R["region_drop"] = {f"{a}|{b}": {k: round(v, 4) for k, v in x.dropna().items()} for (a, b), x in rr.iterrows()}
R["region_drop_mean_over_architectures"] = {a: {k: round(v, 4) for k, v in x.dropna().items()} for a, x in rr.groupby("dataset").mean().iterrows()}
new = {}
for u in ("F1a", "F1b"):
    n = pd.read_csv(f"results/review8/r1nc/{u}_long.csv"); o = pd.read_csv(f"results/exploratory_r1nocrop/{u}_long.csv")
    new[u] = dict(runs=int(n.groupby(["architecture", "fold", "seed"]).ngroups), flagged=int(n.groupby(["architecture", "fold", "seed"]).training_failure.max().sum()),
                  cell_mean=n.groupby("architecture").bacc_f32.mean().round(2).to_dict(),
                  cell_mean_follow_up=o[o.architecture.isin(n.architecture.unique())].groupby("architecture").bacc_f32.mean().round(2).to_dict())
R["retrained_R1nc"] = new
json.dump(R, open("docs/review8/review8_v40_V1.0.json", "w"), indent=1)
F = json.load(open("docs/review6/figdata_v33_V1.0.json")); occ = {}
for (ds, a), s in d[d.occlusion == "time"].groupby(["dataset", "architecture"]):
    g = s.groupby("start_s")["drop"]; n = g.count()
    occ[f"{ds}|{a}"] = dict(x=(g.mean().index.values + 0.25).tolist(), m=g.mean().tolist(), h=(stats.t.ppf(.975, n - 1) * g.std() / np.sqrt(n)).tolist(), n=int(n.iloc[0]))
F["occlusion"] = occ
json.dump(F, open("docs/review8/figdata_v40_V1.0.json", "w"))
print(json.dumps({k: R[k] for k in ("time_drop_mean_over_architectures", "region_drop_mean_over_architectures", "retrained_R1nc")}, indent=1))
