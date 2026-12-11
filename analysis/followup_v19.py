#!/usr/bin/env python3
"""Analysis of the follow-up runs announced in manuscript V1.19 (post hoc, descriptive; V1.22 Sections 4.1, 4.2, 4.4, 5.2;
Supplementary S9.17; S4 row 27). No new training; reads the outputs of tools/run_followup_v19.ps1.

  A  BN re-estimation (train/bn_reestimate.py): bnre - orig per architecture x recipe, test subjects; intervals with
     the 10 dataset x fold clusters (t9).
  B  PhysioNet-MI, R1 and R1nc (train/physionet_r1nc.py): R1nc - R1 per architecture and the change in the
     EEGNet - CSOANet-v2 gap; subjects averaged over seeds; 5 fold clusters (t4).
  C  CSOANet-v2 under R3 with one change each, and the R3 rerun (train/diag_r3.py): per dataset, runs at or below 55 %
     test accuracy, flagged runs, mean accuracies; per-epoch logs: runs whose validation accuracy never exceeded 55 %
     and whose training loss stayed at ln 2; concordance of the rerun with the registered runs (same seeds).
  F  ShallowConvNet under R3 in full precision (Lee2019-MI): non-finite runs, accuracies, and the paired difference
     to the registered (mixed-precision) runs; 5 fold clusters (t4).
Usage (repository root):
  python -m analysis.followup_v19 --res results --out docs/followup_v19
"""
from __future__ import annotations
import argparse, glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats

ARCHS = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
LN2 = math.log(2)


def cl_t(x, cl):
    """Mean, cluster-robust (CR1) SE, t interval with G-1 df, p."""
    x = np.asarray(x, float); cl = np.asarray(cl); ok = ~np.isnan(x); x, cl = x[ok], cl[ok]
    m = x.mean(); u = x - m; g = np.unique(cl); G = len(g)
    se = math.sqrt(G / (G - 1) * sum(u[cl == c].sum() ** 2 for c in g)) / len(x)
    h = stats.t.ppf(.975, G - 1) * se
    p = float(2 * stats.t.sf(abs(m / se), G - 1)) if se > 0 else float("nan")
    return dict(mean=round(m, 3), lo=round(m - h, 3), hi=round(m + h, 3), se=round(se, 3), p=round(p, 4), clusters=G, n=int(len(x)))


def runs(d):
    return d.groupby(["architecture", "recipe", "fold", "seed"]).agg(
        train=("train_acc", "first"), test=("bacc_f32", "mean"), flagged=("training_failure", "max"),
        retried=("retried", "max"), epochs=("epochs", "first"), best_epoch=("best_epoch", "first")).reset_index()


def epochlog(path):
    L = json.load(open(path))
    vb = [e["val_bacc"] for e in L if e.get("val_bacc") is not None]
    tl = [e["train_loss"] for e in L if e.get("train_loss") is not None]
    gm = [e["grad_norm_max"] for e in L if e.get("grad_norm_max") is not None]
    return dict(epochs=len(L), nonfinite=any(e.get("nonfinite") for e in L),
                never_above_55=bool(vb) and max(vb) <= 55.0,
                loss_flat_ln2=bool(tl) and all(abs(v - LN2) < 0.02 for v in tl[-10:]) and max(vb or [0]) <= 55.0,
                max_val=max(vb) if vb else None, grad_norm_max=max(gm) if gm else None)


def part_a(res):
    b = pd.read_csv(f"{res}/bn_reestimate/bn_reestimate_long.csv")
    b["d"] = b.bacc_bnre - b.bacc_orig; b["cl"] = b.unit + "-" + b.fold.astype(str)
    out = {}
    for (g, a, r), x in b.groupby(["group", "architecture", "recipe"]):
        s = x.groupby(["subject", "cl"]).d.mean().reset_index()        # subject: mean over seeds
        out[f"{a} | {r}"] = dict(group=g, orig=round(x.bacc_orig.mean(), 2), bnre=round(x.bacc_bnre.mean(), 2),
                                 delta=cl_t(s.d, s.cl), max_abs_orig_minus_logged=round(float((x.bacc_orig - x.bacc_f32_logged).abs().max()), 3))
    return out


def part_b(res):
    p = pd.read_csv(f"{res}/physionet_r1nc/PN_r1nc_long.csv")
    s = p.groupby(["subject", "fold", "architecture", "recipe"]).bacc_f32.mean().unstack(["architecture", "recipe"])
    fold = s.index.get_level_values("fold")
    eff = {a: s[(a, "R1nc")] - s[(a, "R1")] for a in ARCHS}
    out = {"cell_means": p.pivot_table(index="architecture", columns="recipe", values="bacc_f32").round(2).to_dict(),
           "flagged_runs": int(runs(p).flagged.sum())}
    for a in ARCHS:
        out[f"R1nc - R1 | {a}"] = cl_t(eff[a], fold)
    out["EEGNet - CSOANet-v2 gap: R1nc minus R1"] = cl_t(eff["EEGNet"] - eff["CSOANet-v2"], fold)
    return out


def part_c(res):
    out = {}
    for u in ("F1a", "F1b"):
        reg = runs(pd.read_csv(f"{res}/confirmatory/{u}_long.csv"))
        dg = runs(pd.read_csv(f"{res}/diag_r3/{u}_long.csv"))
        rows = {}
        for tag, x in [("registered CSOANet-v2 | R3", reg[(reg.architecture == "CSOANet-v2") & (reg.recipe == "R3")]),
                       ("registered CSOANet-v2 | R4", reg[(reg.architecture == "CSOANet-v2") & (reg.recipe == "R4")])] + \
                      [(f"{a} | {r}", x) for (a, r), x in dg.groupby(["architecture", "recipe"])]:
            rows[tag] = dict(runs=int(len(x)), test_le_55=int((x.test <= 55).sum()), flagged=int(x.flagged.sum()),
                             mean_test=round(x.test.mean(), 2), mean_train=round(x.train.mean(), 2))
        for (a, r), x in dg.groupby(["architecture", "recipe"]):
            logs = [epochlog(f) for f in sorted(glob.glob(f"{res}/diag_r3/epochlogs/{u}_{a}_{r}_*_s*.json")) if not f.endswith("_retry.json")]
            rows[f"{a} | {r}"].update(never_above_55=sum(l["never_above_55"] for l in logs),
                                      loss_flat_at_ln2=sum(l["loss_flat_ln2"] for l in logs),
                                      median_max_grad_norm=round(float(np.median([l["grad_norm_max"] for l in logs])), 2))
        a = reg[(reg.architecture == "CSOANet-v2") & (reg.recipe == "R3")].set_index(["fold", "seed"]).test <= 55
        b = dg[(dg.architecture == "CSOANet-v2") & (dg.recipe == "R3")].set_index(["fold", "seed"]).test <= 55
        j = pd.concat([a.rename("registered"), b.rename("rerun")], axis=1)
        rows["rerun concordance (test <= 55)"] = dict(both=int((j.registered & j.rerun).sum()), registered_only=int((j.registered & ~j.rerun).sum()),
                                                      rerun_only=int((~j.registered & j.rerun).sum()), neither=int((~j.registered & ~j.rerun).sum()))
        out[u] = rows
    return out


def part_f(res):
    reg = runs(pd.read_csv(f"{res}/confirmatory/F1a_long.csv"))
    reg = reg[(reg.architecture == "ShallowConvNet") & (reg.recipe == "R3")].set_index(["fold", "seed"])
    fp = runs(pd.read_csv(f"{res}/diag_shallow_fp32/F1a_long.csv")).set_index(["fold", "seed"])
    logs = [epochlog(f) for f in sorted(glob.glob(f"{res}/diag_shallow_fp32/epochlogs/*.json"))]
    d = (fp.test - reg.test.reindex(fp.index))
    return dict(mixed_precision=dict(runs=int(len(reg)), non_finite_after_retry=int(reg.flagged.sum()), retried=int(reg.retried.sum()),
                                     epochs_run=[int(reg.epochs.min()), int(reg.epochs.max())], mean_train=round(reg.train.mean(), 2), mean_test=round(reg.test.mean(), 2)),
                full_precision=dict(runs=int(len(fp)), non_finite=int(sum(l["nonfinite"] for l in logs)), retried=int(fp.retried.sum()),
                                    epochs_run=[int(fp.epochs.min()), int(fp.epochs.max())], mean_train=round(fp.train.mean(), 2), mean_test=round(fp.test.mean(), 2),
                                    median_max_grad_norm=round(float(np.median([l["grad_norm_max"] for l in logs])), 2)),
                run_level_difference_full_minus_mixed=cl_t(d.to_numpy(), d.index.get_level_values("fold")))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", required=True); o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    V = dict(A_bn_reestimation=part_a(o.res), B_physionet_r1nc=part_b(o.res), C_csoanet_r3=part_c(o.res), F_shallow_full_precision=part_f(o.res))
    json.dump(V, open(f"{o.out}/followup_v19_V1.0.json", "w"), indent=1, default=float)
    print(json.dumps(V, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
