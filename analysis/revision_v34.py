#!/usr/bin/env python3
"""Regenerates, from the result files in this repository, the post hoc numbers of the main text that were first
computed for manuscript V1.24 (the scripts of that revision were not committed and are replaced by this one):
  designs      H1/H2 with crossed subject and training-run effects in four versions of the cross-subject design
               (R1 or R1nc; ShallowConvNet unconstrained or with max-norm), with and without R3, percentage and logit
               scale (Table 4); H2b and own-recipe residuals in the registered and corrected designs, also without R3;
  contrasts    every exploratory contrast of revision_v19 and revision_v20, with the wild cluster bootstrap interval
               obtained by inverting the test (review5_v29.wild_inv), so p and interval agree.
Usage (repository root): python -m analysis.revision_v34 --out docs/review6 [--skip-designs]
"""
from __future__ import annotations
import argparse, json, os, warnings
import numpy as np, pandas as pd
from . import revision_v19 as R19
from .review5_v29 import wild_inv
from .home_recipe import interaction_residuals

warnings.filterwarnings("ignore")
R19.wild = lambda x, cl, label="", B=9999: wild_inv(x, cl)
A = R19.A
DES = {"R1 / unconstrained (registered)": (["R1", "R2", "R3", "R4"], "ShallowConvNet"), "R1 / max-norm": (["R1", "R2", "R3", "R4"], "ShallowConvNet-MN"),
       "R1nc / unconstrained": (["R1nc", "R2", "R3", "R4"], "ShallowConvNet"), "R1nc / max-norm (corrected)": (["R1nc", "R2", "R3", "R4"], "ShallowConvNet-MN")}


def load(res="results"):
    f = pd.concat([pd.read_csv(f"{res}/{d}/{u}_long.csv") for u in ("F1a", "F1b") for d in ("confirmatory", "exploratory_r1nocrop", "exploratory_rev6")])
    f["k"] = f.bacc_f32 / 100 * f.n_trials
    g = f.groupby(["subject", "dataset", "fold", "architecture", "recipe"]).agg(y=("bacc_f32", "mean"), k=("k", "mean"), n=("n_trials", "first")).reset_index()
    g["yl"] = np.log((g.k + .5) / (g.n - g.k + .5)); g["cluster"] = g.dataset + ":" + g.fold.astype(str)
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--out", required=True); ap.add_argument("--skip-designs", action="store_true")
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True); g = load(o.res); V = {}
    V["contrasts"] = R19.exploratory(g)
    y = g.pivot_table(index="subject", columns=["architecture", "recipe"], values="y"); cl = g.drop_duplicates("subject").set_index("subject").cluster.reindex(y.index).to_numpy()
    S = "ShallowConvNet-MN"; C4 = ["EEGNet", S, "MI-BMInet", "CSOANet-v2"]; X = {}
    for a in C4:
        X[f"R1nc-R4 | {a}"] = wild_inv((y[(a, "R1nc")] - y[(a, "R4")]).to_numpy(), cl)
        X[f"R3-R4 | {a}"] = wild_inv((y[(a, "R3")] - y[(a, "R4")]).to_numpy(), cl)
    oth = lambda a: [b for b in C4 if b != a]
    X["HB-type: ShallowConvNet-MN (R1nc-R4) minus mean of others"] = wild_inv(((y[(S, "R1nc")] - y[(S, "R4")]) - sum(y[(b, "R1nc")] - y[(b, "R4")] for b in oth(S)) / 3).to_numpy(), cl)
    X["HC-type: CSOANet-v2 (R3-R4) minus mean of others"] = wild_inv(((y[("CSOANet-v2", "R3")] - y[("CSOANet-v2", "R4")]) - sum(y[(b, "R3")] - y[(b, "R4")] for b in oth("CSOANet-v2")) / 3).to_numpy(), cl)
    for b in ("EEGNet", "MI-BMInet"):
        X[f"(R1nc-R4) ShallowConvNet-MN minus {b}"] = wild_inv(((y[(S, "R1nc")] - y[(S, "R4")]) - (y[(b, "R1nc")] - y[(b, "R4")])).to_numpy(), cl)
    V["contrasts_v20"] = X
    D = {}
    if os.path.exists(f"{o.out}/revision_v34_V1.0.json"):          # resumable: the crossed fits take a few minutes
        D = json.load(open(f"{o.out}/revision_v34_V1.0.json")).get("designs", {})
    for name, (recipes, sh) in DES.items():
        for tag, rec in (("with R3", recipes), ("without R3", [r for r in recipes if r != "R3"])):
            if f"{name} | {tag}" in D and "omnibus_pct" in D[f"{name} | {tag}"]:
                continue
            d = R19.design(g, rec, sh); Rn = ["R1" if r == "R1nc" else r for r in rec]; v = {}
            Y = d.pivot_table(index="subject", columns=["architecture", "recipe"], values="y"); Yl = d.pivot_table(index="subject", columns=["architecture", "recipe"], values="yl")
            c = d.drop_duplicates("subject").set_index("subject").cluster.reindex(Y.index).to_numpy()
            did = lambda T: ((T[("EEGNet", "R2")] - T[("CSOANet-v2", "R2")]) - (T[("EEGNet", "R1")] - T[("CSOANet-v2", "R1")])).to_numpy()
            v["H2b"] = wild_inv(did(Y), c); v["H2b_logit"] = wild_inv(did(Yl), c)
            cube = np.array([[Y[(a, r)].to_numpy() for r in Rn] for a in A]).transpose(2, 0, 1); res = interaction_residuals(cube)
            v["own_residual"] = {a: wild_inv(res[:, A.index(a), Rn.index(h)], c) for a, h in R19.HOME.items() if h in Rn}
            v["residuals"] = {f"{a}|{r}": round(float(res[:, i, j].mean()), 2) for i, a in enumerate(A) for j, r in enumerate(Rn)}
            if not o.skip_designs:
                v["omnibus_pct"] = R19.omnibus(d, "y"); v["omnibus_logit"] = R19.omnibus(d, "yl")
            D[f"{name} | {tag}"] = v; print(name, tag, v.get("omnibus_pct"), v.get("omnibus_logit"), v["H2b"], flush=True)
            json.dump(dict(V, designs=D), open(f"{o.out}/revision_v34_V1.0.json", "w"), indent=1, default=float)
    rows = [f"| {k} | {v['mean']:+.2f} | {v['lo']:.2f}, {v['hi']:.2f} | {v['p']:.4f} |" for k, v in {**V["contrasts"], **X}.items()]
    open(f"{o.out}/contrasts_v34_V1.0.md", "w").write("| Contrast | Estimate | 95 % CI (test inversion) | p |\n|---|---:|---|---:|\n" + "\n".join(rows) + "\n")
    print("done")


if __name__ == "__main__":
    main()
