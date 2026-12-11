#!/usr/bin/env python3
"""Fifth review, last runs (post hoc; manuscript V1.29). Reads result files only.
(1) R5, the recipe published with EEG Conformer, on the corrected architectures (Lee2019-MI and Cho2017, 120 runs):
    cell means, R5 - R4 per architecture, each architecture's R5 - R4 against the mean of the others, the
    EEGNet - CSOANet-v2 gap, pairwise categories under R5, run failures.
(2) Full-precision checks on Lee2019-MI: R4 for the four corrected architectures (60 runs) and R3 for CSOANet-v2
    (15 runs), against the mixed-precision runs with the same folds and seeds.
Intervals: wild cluster bootstrap (Webb weights, 9,999 draws, dataset x fold clusters), p from the restricted test
and the interval by inverting that test, as in revision_v24. Where the cluster-robust SE is below the subject-level
SE, the interval with the subject-level SE and t(G-1) is given beside it.
Usage (repository root): python -m analysis.review5_v29 --out docs/review5
"""
from __future__ import annotations
import argparse, itertools, json, os, warnings, zlib
import numpy as np, pandas as pd
from scipy import stats
from .revision_v17 import WEBB
from .revision_v11 import cluster_mean_ci
from .h3_classify import classify_interval

warnings.filterwarnings("ignore")
BASE_SEED = 20261128
A = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
FAIL = 55.0


def wild_inv(x, cl, B=9999, alpha=0.05):
    """Mean with CR1 SE; WCR p against 0; interval = values not rejected by the WCR test (same weight draws)."""
    x = np.asarray(x, float); ok = ~np.isnan(x); x, cl = x[ok], np.asarray(cl)[ok]
    rng = np.random.default_rng(BASE_SEED + zlib.crc32(np.round(x, 6).tobytes()) % 100000)
    cls, idx = np.unique(cl, return_inverse=True); G, n = len(cls), len(x)
    ng = np.bincount(idx).astype(float); S = np.bincount(idx, x); m = x.mean()
    se = np.sqrt(G / (G - 1) * ((S - ng * m) ** 2).sum()) / n
    W = rng.choice(WEBB, (B, G))

    def p(theta):
        s = S - ng * theta; t = (m - theta) / se
        ms = (W * s).sum(1) / n; r = W * s - np.outer(ms, ng)
        ts = ms / (np.sqrt(G / (G - 1) * (r ** 2).sum(1)) / n)
        return float((np.abs(ts) >= abs(t) - 1e-12).mean())

    def edge(sign):
        a, b = m, m + sign * 12 * se
        for _ in range(40):
            c = (a + b) / 2
            if p(c) > alpha: a = c
            else: b = c
        return (a + b) / 2
    sd = x.std(ddof=1) / np.sqrt(n); out = dict(mean=round(float(m), 2), lo=round(edge(-1), 2), hi=round(edge(1), 2),
                                                 p=round(p(0.0), 4), se_cluster=round(float(se), 3), se_subject=round(float(sd), 3))
    if se < sd:
        tc = stats.t.ppf(.975, G - 1); out["subject_se_t"] = [round(float(m - tc * sd), 2), round(float(m + tc * sd), 2)]
    return out


def holm(d, keys):
    p = np.array([d[k]["p"] for k in keys]); o = np.argsort(p); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); d[keys[i]]["p_holm"] = round(min(run, 1.0), 4)


def cells(paths):
    f = pd.concat([pd.read_csv(p) for p in paths])
    return f.groupby(["subject", "dataset", "fold", "architecture", "recipe"]).bacc_f32.mean().reset_index(name="y")


def runs(path):
    f = pd.read_csv(path)
    return f.groupby(["architecture", "recipe", "fold", "seed"]).agg(test=("bacc_f32", "mean"), train=("train_acc", "first"),
                                                                    flag=("training_failure", "first")).reset_index()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results"); ap.add_argument("--out", required=True)
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True); R = o.res; V = {}
    U = ("F1a", "F1b")
    g = cells([f"{R}/confirmatory/{u}_long.csv" for u in U] + [f"{R}/exploratory_r1nocrop/{u}_long.csv" for u in U] +
              [f"{R}/exploratory_rev6/{u}_long.csv" for u in U] + [f"{R}/indep_recipe_amp/{u}_long.csv" for u in U])
    g = g[g.architecture.isin(A) & g.recipe.isin(["R1nc", "R2", "R3", "R4", "R5"])]
    g["cluster"] = g.dataset + ":" + g.fold.astype(str)
    y = g.pivot_table(index="subject", columns=["architecture", "recipe"], values="y")
    meta = g.drop_duplicates("subject").set_index("subject").reindex(y.index); cl = meta.cluster.to_numpy()
    assert len(y) == 106 and not y.isna().any().any()
    r5 = {}
    r5["cell_means"] = {a: {r: round(float(y[(a, r)].mean()), 2) for r in ["R1nc", "R2", "R3", "R4", "R5"]} for a in A}
    r5["cell_means_by_dataset"] = {ds: {a: round(float(y[(a, "R5")][(meta.dataset == ds).to_numpy()].mean()), 2) for a in A}
                                   for ds in sorted(meta.dataset.unique())}
    C = {}; d54 = {a: y[(a, "R5")] - y[(a, "R4")] for a in A}
    k1 = [f"R5 - R4 | {a}" for a in A]; k2 = [f"(R5 - R4) {a} minus mean of others" for a in A]
    for a in A:
        C[f"R5 - R4 | {a}"] = wild_inv(d54[a].to_numpy(), cl)
        C[f"(R5 - R4) {a} minus mean of others"] = wild_inv((d54[a] - sum(d54[b] for b in A if b != a) / 3).to_numpy(), cl)
    holm(C, k1); holm(C, k2)
    gap = lambda r: y[("EEGNet", r)] - y[("CSOANet-v2", r)]
    for r in ["R1nc", "R2", "R4", "R5"]: C[f"EEGNet - CSOANet-v2 | {r}"] = wild_inv(gap(r).to_numpy(), cl)
    for r in ["R1nc", "R2", "R4"]: C[f"gap EEGNet - CSOANet-v2: R5 minus {r}"] = wild_inv((gap("R5") - gap(r)).to_numpy(), cl)
    r5["contrasts"] = C
    lev = 1 - 0.05 / 24; P = {}
    for p_, q in itertools.combinations(A, 2):
        x = (y[(p_, "R5")] - y[(q, "R5")]).to_numpy(); n = len(x)
        tc = stats.t.ppf(1 - (1 - lev) / 2, n - 1); s = x.std(ddof=1) / np.sqrt(n)
        m, lo, hi, _ = cluster_mean_ci(x, cl, lev)
        P[f"{p_} - {q}"] = dict(mean=round(float(x.mean()), 2), subject=[round(float(x.mean() - tc * s), 2), round(float(x.mean() + tc * s), 2)],
                                subject_cat=classify_interval(x.mean() - tc * s, x.mean() + tc * s),
                                cluster=[round(float(lo), 2), round(float(hi), 2)], cluster_cat=classify_interval(lo, hi))
    r5["pairwise_R5_bonferroni24"] = P
    rr = pd.concat([runs(f"{R}/indep_recipe_amp/{u}_long.csv").assign(unit=u) for u in U])
    r5["runs"] = dict(n=int(len(rr)), failed_test_le_55=int((rr.test <= FAIL).sum()), flagged=int(rr.flag.sum()),
                      min_test=round(float(rr.test.min()), 1), train_range=[round(float(rr.train.min()), 1), round(float(rr.train.max()), 1)])
    V["R5"] = r5

    # ---- full precision, Lee2019-MI
    amp = cells([f"{R}/confirmatory/F1a_long.csv", f"{R}/exploratory_rev6/F1a_long.csv"])
    amp = amp[amp.architecture.isin(A) & (amp.recipe == "R4")]
    fp = cells([f"{R}/fp32_check/F1a_long.csv"])
    ya = amp.pivot_table(index="subject", columns="architecture", values="y"); yf = fp.pivot_table(index="subject", columns="architecture", values="y").reindex(ya.index)
    c5 = amp.drop_duplicates("subject").set_index("subject").fold.reindex(ya.index).to_numpy()
    F = {}
    ra = pd.concat([runs(f"{R}/confirmatory/F1a_long.csv"), runs(f"{R}/exploratory_rev6/F1a_long.csv")]); ra = ra[ra.architecture.isin(A) & (ra.recipe == "R4")]
    rf = runs(f"{R}/fp32_check/F1a_long.csv"); mrg = ra.merge(rf, on=["architecture", "fold", "seed"], suffixes=("_amp", "_fp32"))
    for a in A:
        x = (yf[a] - ya[a]).to_numpy(); m, lo, hi, _ = cluster_mean_ci(x, c5, .95); q = mrg[mrg.architecture == a]
        F[a] = dict(amp=round(float(ya[a].mean()), 2), fp32=round(float(yf[a].mean()), 2), diff=round(float(x.mean()), 2),
                    t4=[round(float(lo), 2), round(float(hi), 2)], runs=int(len(q)),
                    run_diff_max_abs=round(float((q.test_fp32 - q.test_amp).abs().max()), 2),
                    failed_fp32=int((q.test_fp32 <= FAIL).sum()))
    x = ((yf["EEGNet"] - yf["CSOANet-v2"]) - (ya["EEGNet"] - ya["CSOANet-v2"])).to_numpy(); m, lo, hi, _ = cluster_mean_ci(x, c5, .95)
    V["fp32_R4"] = dict(cells=F, gap_EEGNet_minus_CSOANet=dict(amp=round(float((ya["EEGNet"] - ya["CSOANet-v2"]).mean()), 2),
                        fp32=round(float((yf["EEGNet"] - yf["CSOANet-v2"]).mean()), 2), diff=round(float(x.mean()), 2), t4=[round(float(lo), 2), round(float(hi), 2)]))
    src = {"amp_confirmatory": f"{R}/confirmatory/F1a_long.csv", "amp_rerun": f"{R}/diag_r3/F1a_long.csv", "fp32": f"{R}/fp32_check_r3/F1a_long.csv"}
    T = None; S = {}
    for k, p_ in src.items():
        q = runs(p_); q = q[(q.architecture == "CSOANet-v2") & (q.recipe == "R3")][["fold", "seed", "test", "flag"]]
        S[k] = dict(runs=int(len(q)), failed_test_le_55=int((q.test <= FAIL).sum()), partial_55_to_61=int(((q.test > FAIL) & (q.test <= 61)).sum()),
                    flagged=int(q.flag.sum()), cell_mean=round(float(cells([p_]).query("architecture=='CSOANet-v2' and recipe=='R3'").y.mean()), 2))
        q = q.rename(columns={"test": k, "flag": k + "_flag"}); T = q if T is None else T.merge(q, on=["fold", "seed"])
    S["same_outcome_fp32_vs_confirmatory"] = int(((T.fp32 <= FAIL) == (T.amp_confirmatory <= FAIL)).sum())
    S["same_outcome_fp32_vs_rerun"] = int(((T.fp32 <= FAIL) == (T.amp_rerun <= FAIL)).sum())
    S["same_outcome_rerun_vs_confirmatory"] = int(((T.amp_rerun <= FAIL) == (T.amp_confirmatory <= FAIL)).sum())
    S["runs_table"] = T.round(1).to_dict("records")
    V["fp32_R3_CSOANet"] = S
    json.dump(V, open(f"{o.out}/review5_v29_V1.0.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in V.items()}, indent=1))


if __name__ == "__main__":
    main()
