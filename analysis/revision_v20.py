#!/usr/bin/env python3
"""Third-round review of V1.6 (post hoc; S4 row 24). Reads result files only.
(1) Pairwise categories with training-run clusters (random intercept per dataset x fold, t on 9 df, Bonferroni over
    the 6 pairs x recipes) for the registered and corrected designs, cell by cell.
(2) Contrasts naming the non-neutralities that remain in the corrected design (HB, HC as in Amendment 4) and the
    ShallowConvNet-MN difference-in-differences under R1nc, with wild cluster bootstrap intervals (seeds fixed by data).
Usage: python -m analysis.revision_v20 --res data --nc nc --rev6 rev6 --out rev20
"""
from __future__ import annotations
import argparse, itertools, json, os, warnings
import numpy as np
from .revision_v19 import load, design, DESIGNS, A, wild
from .revision_v11 import cluster_mean_ci
from .h3_classify import classify_interval

warnings.filterwarnings("ignore")


def categories(g, name):
    spec = DESIGNS[name]; d = design(g, **spec); R = ["R1" if r == "R1nc" else r for r in spec["recipes"]]
    y = d.pivot_table(index="subject", columns=["architecture", "recipe"], values="y")
    cl = d.drop_duplicates("subject").set_index("subject").cluster.reindex(y.index).to_numpy()
    lev = 1 - 0.05 / (6 * len(R)); out = {}
    for p, q in itertools.combinations(A, 2):
        for r in R:
            m, lo, hi, _ = cluster_mean_ci((y[(p, r)] - y[(q, r)]).to_numpy(), cl, lev)
            out[f"{p} - {q}|{r}"] = dict(mean=round(float(m), 2), lo=round(float(lo), 2), hi=round(float(hi), 2),
                                         category=classify_interval(lo, hi))
    n_def = sum(v["category"] in ("A", "B", "E") for v in out.values())
    changes = 0
    for p, q in itertools.combinations(A, 2):
        cs = [out[f"{p} - {q}|{r}"]["category"] for r in R]
        changes += sum(1 for a, b in itertools.combinations(cs, 2) if a != b and a in "ABE" and b in "ABE")
    n = len(out)
    label = "B1" if (changes == 0 and n_def >= 2 * n / 3) else ("B2" if (changes == 0 and n_def < n / 3) else
            ("intermediate" if changes == 0 else "support"))
    return dict(cells=out, n_definitive=n_def, n_intervals=n, definitive_changes=changes, outcome=label)


def main():
    ap = argparse.ArgumentParser()
    for k in ("res", "nc", "rev6", "out"): ap.add_argument("--" + k, required=True)
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True); g = load(o)
    V = {"categories_t9": {n: categories(g, n) for n in ("registered", "corrected", "corrected_noR3")}}
    d = design(g, **DESIGNS["corrected"])
    y = d.pivot_table(index="subject", columns=["architecture", "recipe"], values="y")
    cl = d.drop_duplicates("subject").set_index("subject").cluster.reindex(y.index).to_numpy()
    oth = lambda a: [x for x in A if x != a]
    C = {}
    C["HB-type: ShallowConvNet-MN (R1nc - R4) minus mean of others"] = wild(
        ((y[("ShallowConvNet", "R1")] - y[("ShallowConvNet", "R4")]) - sum(y[(a, "R1")] - y[(a, "R4")] for a in oth("ShallowConvNet")) / 3).to_numpy(), cl, "")
    C["HC-type: CSOANet-v2 (R3 - R4) minus mean of others"] = wild(
        ((y[("CSOANet-v2", "R3")] - y[("CSOANet-v2", "R4")]) - sum(y[(a, "R3")] - y[(a, "R4")] for a in oth("CSOANet-v2")) / 3).to_numpy(), cl, "")
    for a in A:
        C[f"R1nc - R4 | {a}"] = wild((y[(a, "R1")] - y[(a, "R4")]).to_numpy(), cl, "")
    for b in ("EEGNet", "MI-BMInet"):
        for r in ("R2", "R4"):
            C[f"(ShallowConvNet-MN - {b}) under R1nc minus under {r}"] = wild(
                ((y[("ShallowConvNet", "R1")] - y[(b, "R1")]) - (y[("ShallowConvNet", r)] - y[(b, r)])).to_numpy(), cl, "")
    V["contrasts"] = C
    json.dump(V, open(f"{o.out}/revision_v20.json", "w"), indent=2)
    for n, v in V["categories_t9"].items(): print(n, v["n_definitive"], "/", v["n_intervals"], v["definitive_changes"], v["outcome"])
    for k, v in C.items(): print(f"{k:60s} {v}")


if __name__ == "__main__":
    main()
