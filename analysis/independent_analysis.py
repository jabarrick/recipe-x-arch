#!/usr/bin/env python3
"""Preregistered analysis for the independent test (OSF 8st47, Amendment 4). Frozen before download.

Input: <res>/split0/IND_long.csv, <res>/split1/IND_long.csv, <res>/split2/IND_long.csv
(train/independent_dreyer.py, split seeds 0-2, training seed = split seed).
Unit: per-subject float32 balanced accuracy within a split. Cluster: test fold within a split (10 clusters).

Combination over splits (conservative): for a per-subject contrast d, each split s gives the mean m_s and its
cluster-robust (CR1) standard error se_s over its 10 folds. The estimate is m = mean_s(m_s); its standard error is
SE = mean_s(se_s), which is never smaller than the standard error of m whatever the correlation between splits.
Inference uses t with 9 degrees of freedom.

Primary hypotheses (Holm over HA, HB, HC; alpha = 0.05; two-sided p; direction as predicted):
  HA  crop narrows EEGNet's lead over CSOANet-v2:
      d_A = (EEGNet - CSOANet-v2)[R1nc] - (EEGNet - CSOANet-v2)[R1]                              predicted > 0
  HB  the rest of R1's augmentation disadvantages ShallowConvNet-MN:
      d_B = (ShallowConvNet-MN[R1nc] - ShallowConvNet-MN[R4]) - mean over the other three (a[R1nc] - a[R4])   predicted < 0
  HC  R3 disadvantages CSOANet-v2:
      d_C = (CSOANet-v2[R3] - CSOANet-v2[R4]) - mean over the other three (a[R3] - a[R4])        predicted < 0
  Supported: Holm-adjusted p < 0.05 with the predicted sign. Contradicted: Holm-adjusted p < 0.05 with the
  opposite sign. Otherwise inconclusive.

Neutrality (pre-specified equivalence analysis, reported, no single decision):
  HN  the nine 2 x 2 contrasts among architectures {EEGNet, MI-BMInet, CSOANet-v2} and recipes {R1nc, R2, R4}:
      d = (p - q)[s] - (p - q)[r]. Each is equivalent if its 90 % interval (t9, conservative SE) lies within
      (-2, 2) (TOST at alpha = 0.05 against the 2-point SESOI); it is a difference if its 95 % interval excludes 0.
      Reported: every estimate with its intervals, and the number equivalent, different, and neither.
Secondary (reported): pairwise categories of the corrected design {R1nc, R2, R3, R4} by the registered H3 rule,
with t9 cluster intervals per split; R1nc - R1 and R3 - R4 per architecture; all on the empirical-logit scale too;
flagged runs under the training-failure rule of Amendment 1.
Usage: python -m analysis.independent_analysis --res results/independent --out docs/independent
"""
from __future__ import annotations
import argparse, itertools, json, os
import numpy as np, pandas as pd
from scipy import stats

ARCHS = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
SPLITS = (0, 1, 2)
SESOI = 2.0


def cr1(x, cl):
    ok = ~np.isnan(x); x, cl = x[ok], cl[ok]
    m = x.mean(); u = x - m; G = len(np.unique(cl)); n = len(x)
    s = np.array([u[cl == c].sum() for c in np.unique(cl)])
    return float(m), float(np.sqrt(G / (G - 1) * (s ** 2).sum()) / n), int(G)


def combine(per_split):
    """per_split: list of (mean, se, G). Conservative combination; t on G-1 df."""
    m = float(np.mean([p[0] for p in per_split])); se = float(np.mean([p[1] for p in per_split]))
    df = min(p[2] for p in per_split) - 1
    if se > 0:
        t = m / se; p = float(2 * stats.t.sf(abs(t), df))
    else:  # every subject has the same contrast (e.g. all runs at chance): no sampling variability to test against
        t = 0.0 if m == 0 else float(np.sign(m)) * np.inf; p = 1.0 if m == 0 else 0.0
    ci = lambda lev: [m - stats.t.ppf(1 - (1 - lev) / 2, df) * se, m + stats.t.ppf(1 - (1 - lev) / 2, df) * se]
    return dict(mean=m, se=se, df=df, t=t, p=p, ci95=ci(.95), ci90=ci(.90),
                per_split=[dict(mean=a, se=b, clusters=c) for a, b, c in per_split])


def load(res, scale):
    W = {}
    for s in SPLITS:
        d = pd.read_csv(f"{res}/split{s}/IND_long.csv")
        d["k"] = d.bacc_f32 / 100 * d.n_trials
        a = d.groupby(["subject", "fold", "architecture", "recipe"]).agg(y=("bacc_f32", "mean"), k=("k", "mean"),
                                                                         n=("n_trials", "first")).reset_index()
        a["yl"] = np.log((a.k + .5) / (a.n - a.k + .5))
        w = a.pivot_table(index="subject", columns=["architecture", "recipe"], values=scale)
        cl = a.drop_duplicates("subject").set_index("subject").fold.reindex(w.index).to_numpy()
        W[s] = (w, cl)
    return W


def contrast(W, fn):
    return combine([cr1(fn(w).to_numpy().astype(float), cl) for w, cl in W.values()])


def others(a):
    return [x for x in ARCHS if x != a]


def holm(ps):
    keys = sorted(ps, key=ps.get); out = {}; run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, ps[k] * (len(keys) - i))); out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", required=True)
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True)
    V = {"flagged_runs": {}}
    for s in SPLITS:
        d = pd.read_csv(f"{o.res}/split{s}/IND_long.csv")
        V["flagged_runs"][f"split{s}"] = int(d.groupby(["architecture", "recipe", "fold", "seed"]).training_failure.max().sum())
    for scale in ("y", "yl"):
        W = load(o.res, scale); R = {}
        gap = lambda p, q, r: (lambda w: w[(p, r)] - w[(q, r)])
        R["HA"] = contrast(W, lambda w: gap("EEGNet", "CSOANet-v2", "R1nc")(w) - gap("EEGNet", "CSOANet-v2", "R1")(w))
        R["HB"] = contrast(W, lambda w: (w[("ShallowConvNet-MN", "R1nc")] - w[("ShallowConvNet-MN", "R4")])
                           - sum(w[(a, "R1nc")] - w[(a, "R4")] for a in others("ShallowConvNet-MN")) / 3)
        R["HC"] = contrast(W, lambda w: (w[("CSOANet-v2", "R3")] - w[("CSOANet-v2", "R4")])
                           - sum(w[(a, "R3")] - w[(a, "R4")] for a in others("CSOANet-v2")) / 3)
        for p, q in itertools.combinations(["EEGNet", "MI-BMInet", "CSOANet-v2"], 2):
            for r, s_ in itertools.combinations(["R1nc", "R2", "R4"], 2):
                R[f"HN {p} - {q}: {s_} minus {r}"] = contrast(W, lambda w, p=p, q=q, r=r, s_=s_: gap(p, q, s_)(w) - gap(p, q, r)(w))
        for a in ARCHS:
            R[f"R1nc - R1 | {a}"] = contrast(W, lambda w, a=a: w[(a, "R1nc")] - w[(a, "R1")])
            R[f"R3 - R4 | {a}"] = contrast(W, lambda w, a=a: w[(a, "R3")] - w[(a, "R4")])
        V["percentage" if scale == "y" else "logit"] = R
    P = V["percentage"]
    adj = holm({h: P[h]["p"] for h in ("HA", "HB", "HC")}); pred = {"HA": 1, "HB": -1, "HC": -1}; V["decision"] = {}
    for h in ("HA", "HB", "HC"):
        sgn = np.sign(P[h]["mean"])
        dec = ("supported" if sgn == pred[h] else "contradicted") if adj[h] < .05 else "inconclusive"
        V["decision"][h] = dict(p_holm=adj[h], decision=dec)
    hn = {k: v for k, v in P.items() if k.startswith("HN")}
    eq = [k for k, v in hn.items() if -SESOI < v["ci90"][0] and v["ci90"][1] < SESOI]
    df_ = [k for k, v in hn.items() if v["ci95"][0] > 0 or v["ci95"][1] < 0]
    V["neutrality"] = dict(n=len(hn), equivalent=len(eq), different=len(df_), neither=len(hn) - len(set(eq) | set(df_)),
                           equivalent_contrasts=eq, different_contrasts=df_)
    # secondary: pairwise categories per split, corrected design, t9 cluster intervals, Bonferroni over 24
    from .h3_classify import classify_interval
    Wy = load(o.res, "y"); lev = 1 - .05 / 24; cats = {}
    for s, (w, cl) in Wy.items():
        for p, q in itertools.combinations(ARCHS, 2):
            for r in ("R1nc", "R2", "R3", "R4"):
                m, se, G = cr1((w[(p, r)] - w[(q, r)]).to_numpy().astype(float), cl)
                h = stats.t.ppf(1 - (1 - lev) / 2, G - 1) * se
                cats[f"split{s} | {p} - {q} | {r}"] = classify_interval(m - h, m + h)
    V["secondary_categories"] = cats
    json.dump(V, open(f"{o.out}/independent_results.json", "w"), indent=2, default=float)
    print(json.dumps({"decision": V["decision"], "neutrality": {k: V["neutrality"][k] for k in ("n", "equivalent", "different", "neither")}}, indent=1))


if __name__ == "__main__":
    main()
