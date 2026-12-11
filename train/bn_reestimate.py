#!/usr/bin/env python3
"""Batch-normalisation re-estimation on the retained F1 models (post hoc; manuscript V1.19, Section 5.2; S4 row 26).
No training.

Question: does part of the crop's harm come from the batch-normalisation statistics, which were
accumulated on augmented, partly zero-filled training batches but are applied to clean test windows?
For every model saved by train/explore_rev6.py (results/exploratory_rev6/models), the test subjects are
scored twice:
  orig   the model as trained (running statistics from training, momentum as in the architecture);
  bnre   the same weights, with every BatchNorm layer's running mean and variance replaced by the exact
         average over the fold's training trials, un-augmented and with the recipe's test-time transform
         (R1ct: the fixed middle crop), computed in one pass with dropout off.
Only the statistics change; no weight changes and no test data are used for the statistics.

Groups (by recipe):
  crop-trained         R1ct, R1ns (four architectures); R1 (ShallowConvNet-MN)
  augmented, no crop   R1nc (ShallowConvNet-MN)
  not augmented        R2va (four architectures), R2, R3, R4 (ShallowConvNet-MN): negative controls,
                       where bnre should differ from orig only by the momentum average
Output: <out>/bn_reestimate_long.csv (one row per model x test subject) and a printed summary.

Usage (repository root; the confirmatory data cache in results/confirmatory is required):
  python -m train.bn_reestimate --csoanet-root ..\\csoanet2026_v2_deploy --out results\\bn_reestimate
"""
from __future__ import annotations
import argparse, copy, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train import explore_rev6 as E          # K.build with ShallowConvNet-MN, crop_fixed, confirmatory cache
from train import confirmatory as K
from train import configurable as C
from train.pilot_binary import load_deploy

ARCHS = ["ShallowConvNet-MN", "ShallowConvNet", "EEGNet", "MI-BMInet", "CSOANet-v2"]   # longest first for parsing
PAT = re.compile(r"^(F1a|F1b)_(" + "|".join(re.escape(a) for a in ARCHS) + r")_(\w+?)_(\d+)_s(\d+)$")
GROUP = {"R1ct": "crop-trained", "R1ns": "crop-trained", "R1": "crop-trained", "R1nc": "augmented, no crop",
         "R2va": "not augmented", "R2": "not augmented", "R3": "not augmented", "R4": "not augmented"}


def _ident(x):
    return x


@torch.no_grad()
def predict(model, X, dev, transform=_ident, bs=256):
    model.eval()
    return torch.cat([model(transform(X[i:i + bs]).to(dev)).float().argmax(1).cpu()
                      for i in range(0, len(X), bs)]).numpy()


@torch.no_grad()
def reestimate(model, X, dev, transform=_ident, bs=256):
    m = copy.deepcopy(model).to(dev).eval()
    bns = [b for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None; b.train()     # cumulative average over all batches
    for i in range(0, len(X), bs):
        m(transform(X[i:i + bs]).to(dev))
    m.eval()
    return m, len(bns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True)
    ap.add_argument("--models", default="results/exploratory_rev6/models")
    ap.add_argument("--rev6-long", default="results/exploratory_rev6", help="folder with F1a_long.csv / F1b_long.csv")
    ap.add_argument("--out", default="results/bn_reestimate")
    ap.add_argument("--units", nargs="+", default=["F1a", "F1b"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    long_csv = out / "bn_reestimate_long.csv"
    rows = pd.read_csv(long_csv).to_dict("records") if long_csv.exists() else []
    done = {r["model"] for r in rows}
    files = sorted(Path(a.models).glob("*.pt"))
    parsed = [(f, PAT.match(f.stem)) for f in files]
    bad = [f.name for f, m in parsed if m is None]
    if bad:
        print(f"skipped {len(bad)} files with unexpected names, e.g. {bad[:3]}")

    for unit in a.units:
        todo = [(f, m) for f, m in parsed if m and m.group(1) == unit and f.stem not in done]
        if not todo:
            continue
        dataset, protocol = K.UNITS[unit]
        X, y, g, sess, _ = K.load_unit(dataset, None)               # redirected to results/confirmatory
        Y = torch.from_numpy(y)
        ref = pd.read_csv(Path(a.rev6_long) / f"{unit}_long.csv")
        ref = ref.set_index(["architecture", "recipe", "fold", "seed", "subject"]).bacc_f32
        for key, tr, va, te, te_s in K.folds(g, sess, protocol, 0.1):
            mine = [(f, m) for f, m in todo if int(m.group(4)) == key]
            if not mine:
                continue
            Xn = torch.from_numpy(K.gain_normalise(X, tr)).unsqueeze(1)
            Xtr, Xte = Xn[tr], Xn[te]
            for f, m in mine:
                arch, rec, seed = m.group(2), m.group(3), int(m.group(5))
                model = K.build(arch, X.shape[1], X.shape[2], False, deps)
                model.load_state_dict(torch.load(f, map_location="cpu"))
                model = model.to(dev).eval()
                tf = E.crop_fixed if rec == "R1ct" else _ident        # R1ct: crop at test, as when it was scored
                p0 = predict(model, Xte, dev, tf)
                m2, nbn = reestimate(model, Xtr, dev, tf)
                p1 = predict(m2, Xte, dev, tf)
                for s in te_s:
                    k = g[te] == s
                    subj = f"{unit}-S{int(s):03d}"
                    rows.append(dict(model=f.stem, unit=unit, fold=key, architecture=arch, recipe=rec, seed=seed,
                                     group=GROUP.get(rec, "other"), subject=subj, n_bn_layers=nbn,
                                     bacc_orig=C.bacc(y[te][k], p0[k], 2), bacc_bnre=C.bacc(y[te][k], p1[k], 2),
                                     bacc_f32_logged=float(ref.get((arch, rec, key, seed, subj), np.nan)),
                                     n_trials=int(k.sum())))
                pd.DataFrame(rows).to_csv(long_csv, index=False)
                r = pd.DataFrame(rows[-len(te_s):])
                print(f"{f.stem:<32} orig {r.bacc_orig.mean():5.1f}  bnre {r.bacc_bnre.mean():5.1f}  "
                      f"(logged {r.bacc_f32_logged.mean():5.1f}; {nbn} BN layers)")
        del X
    summarise(pd.DataFrame(rows))


def summarise(df):
    if df.empty:
        return
    s = df.groupby(["group", "architecture", "recipe", "subject"])[["bacc_orig", "bacc_bnre", "bacc_f32_logged"]].mean()
    s["delta"] = s.bacc_bnre - s.bacc_orig
    s["check"] = s.bacc_orig - s.bacc_f32_logged
    t = s.groupby(["group", "architecture", "recipe"]).agg(orig=("bacc_orig", "mean"), bnre=("bacc_bnre", "mean"),
                                                           delta=("delta", "mean"), max_abs_check=("check", lambda v: v.abs().max()))
    print("\nBN re-estimation (subject means over seeds; points). max_abs_check: orig vs the logged ONNX float32 score\n")
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
