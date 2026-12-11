#!/usr/bin/env python3
"""The occlusion analysis of train/occlusion.py with one recipe for every dataset and architecture: R1nc (post hoc;
manuscript V1.40; S4 row 34). The earlier analysis used R4 in Dreyer2023, R2va (R4 for ShallowConvNet-MN) in Lee2019-MI
and Cho2017, and R1nc in PhysioNet-MI, because those were the retained models without the crop. Here:
  Dreyer2023     results/independent/split0/models   IND_<arch>_R1nc_<fold>_s0.pt        (retained; no training)
  Lee2019-MI     results/review8/r1nc/models         F1a_<arch>_R1nc_t000_<fold>_s<seed>.pt  (EEGNet, MI-BMInet, CSOANet-v2;
  Cho2017          as for Lee2019-MI, F1b_...          retrained with train/review6.py, registered folds and seeds)
                 results/exploratory_rev6/models     F1a_/F1b_ShallowConvNet-MN_R1nc_<fold>_s<seed>.pt (retained)
  PhysioNet-MI   results/physionet_r1nc/models       PN_<arch>_R1nc_<fold>_s<seed>.pt    (retained; as before)
Occlusion, scoring and output columns are those of train/occlusion.py (its functions are used unchanged).

Correction (11 Dec 2026). train/occlusion.py took the folds of Lee2019-MI and Cho2017 from K.folds, but importing
train/independent_dreyer.py replaces K.folds by the 10-fold split of the independent test. The models of these two
datasets (trained on 5 folds) were therefore scored on subjects that four of the five folds had used for training or
validation. Dreyer2023 and PhysioNet-MI were not affected. This script uses the registered 5-fold split (folds5) and
checks every model's accuracy on the intact window against the accuracy recorded when it was trained.
Usage (repository root):
  python -m train.occlusion_r1nc --csoanet-root ..\\csoanet2026_v2_deploy --out results\\review8\\occlusion_r1nc
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from train import occlusion as O
from train.occlusion import E, K, D, PN, load_deploy

ARCHS = ["ShallowConvNet-MN", "EEGNet", "MI-BMInet", "CSOANet-v2"]


def files(folder, pat):
    out = []
    for f in sorted(Path(folder).glob("*.pt")) if Path(folder).exists() else []:
        m = re.match(pat, f.stem)
        if m:
            out.append((f, m.group("arch"), "R1nc", int(m.group("fold")), int(m.group("seed"))))
    return out


def folds5(g, val_frac=0.1, split_seed=0):
    """The registered cross-subject split (train/confirmatory.py: folds, before any module replaces it)."""
    subs = np.unique(g); rng = np.random.default_rng(split_seed); rng.shuffle(subs)
    for k, test in enumerate(np.array_split(subs, 5)):
        rest = np.setdiff1d(subs, test); rest = rest[rng.permutation(len(rest))]
        n_val = max(1, int(round(len(rest) * val_frac)))
        yield k, np.flatnonzero(np.isin(g, rest[n_val:])), np.flatnonzero(np.isin(g, test)), test


def check(df, tag, csvs):
    """Accuracy on the intact window against the accuracy recorded at training (mean over the fold's test subjects)."""
    ref = pd.concat([pd.read_csv(c) for c in csvs if Path(c).exists()])
    ref = ref[ref.recipe == "R1nc"].groupby(["architecture", "fold", "seed"]).bacc_f32.mean().rename("recorded")
    got = df[(df.dataset == tag) & (df.occlusion == "none")].set_index(["architecture", "fold", "seed"]).bacc.rename("here")
    m = pd.concat([ref, got], axis=1).dropna(); d = (m.here - m.recorded).abs()
    print(f"  check {tag}: {len(m)} of {len(got)} models matched to a training record; largest difference {d.max():.3f} points")
    if len(m) and d.max() > 2.0:
        raise SystemExit(f"{tag}: the retained models do not reproduce their recorded test accuracy; folds or data differ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True); ap.add_argument("--out", default="results/review8/occlusion_r1nc_v2")
    ap.add_argument("--new-models", default="results/review8/r1nc/models")
    ap.add_argument("--sets", nargs="+", default=["Dreyer2023", "Lee2019-MI", "Cho2017", "PhysioNet-MI"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, names_all, counts = [], {}, {}
    A = "|".join(re.escape(x) for x in ARCHS)
    gn = lambda X, tr: K.gain_normalise(X, tr)
    kb = lambda ar, ch, t: K.build(ar, ch, t, False, deps)

    def count(tag, mf):
        c = pd.Series([x[1] for x in mf]).value_counts().to_dict() if mf else {}
        counts[tag] = c; print(f"{tag}: models per architecture {c}")
        missing = [x for x in ARCHS if x not in c]
        if missing:
            print(f"  WARNING {tag}: no R1nc models for {missing}")

    if "Dreyer2023" in a.sets:
        X, y, g, sess, _ = E._load("Dreyer2023", Path("results/independent/split0"))
        fl = [(k, tr, te, ts) for k, tr, va, te, ts in D.folds(g, sess, "cross-subject", 0.1, split_seed=0)]
        names = O.channel_names("Dreyer2023"); names_all["Dreyer2023"] = names
        mf = files("results/independent/split0/models", rf"^IND_(?P<arch>{A})_R1nc_(?P<fold>\d+)_s(?P<seed>\d+)$"); count("Dreyer2023", mf)
        O.run_set("Dreyer2023", X, y, g, fl, gn, kb, mf, 250.0, names, dev, rows); del X
        check(pd.DataFrame(rows), "Dreyer2023", ["results/independent/split0/IND_long.csv"])
    for unit, tag, ds in (("F1a", "Lee2019-MI", "Lee2019_MI"), ("F1b", "Cho2017", "Cho2017")):
        if tag not in a.sets:
            continue
        mf = files(a.new_models, rf"^{unit}_(?P<arch>{A})_R1nc_t000_(?P<fold>\d+)_s(?P<seed>\d+)$")
        mf += files("results/exploratory_rev6/models", rf"^{unit}_(?P<arch>ShallowConvNet-MN)_R1nc_(?P<fold>\d+)_s(?P<seed>\d+)$")
        count(tag, mf)
        if not mf:
            continue
        X, y, g, sess, _ = E._load(ds, Path("results/confirmatory"))
        fl = list(folds5(g))
        names = O.channel_names(ds); names_all[tag] = names
        O.run_set(tag, X, y, g, fl, gn, kb, mf, 250.0, names, dev, rows); del X
        check(pd.DataFrame(rows), tag, [f"results/review8/r1nc/{unit}_long.csv", f"results/exploratory_rev6/{unit}_long.csv"])
    if "PhysioNet-MI" in a.sets:
        tp = deps[0]; d = np.load("results/pilot_binary/cache_lr_1-40Hz_0-4s.npz"); X, y, g = d["X"], d["y"], d["g"]
        sess = np.zeros(len(y), np.int64)
        fl = [(k, tr, te, ts) for k, (tr, va, te, ts) in enumerate(tp.make_folds(g, sess, "cross-subject", 5, 0.1, 0))]
        mf = files("results/physionet_r1nc/models", rf"^PN_(?P<arch>{A})_R1nc_(?P<fold>\d+)_s(?P<seed>\d+)$"); count("PhysioNet-MI", mf)
        O.run_set("PhysioNet-MI", X, y, g, fl, lambda X_, tr: tp.normalise(X_, tr, "fixed").astype(np.float32),
                  lambda ar, ch, t: PN.build(ar, ch, t, tp.SFREQ, deps), mf, tp.SFREQ, None, dev, rows)
    df = pd.DataFrame(rows); df.to_csv(out / "occlusion_long.csv", index=False)
    (out / "channel_names.json").write_text(json.dumps(names_all, indent=1))
    (out / "model_counts.json").write_text(json.dumps(counts, indent=1))
    b = df[df.occlusion == "none"].groupby(["dataset", "architecture"]).bacc.mean().unstack("architecture").round(1)
    print("\nBalanced accuracy on the intact window (%), R1nc\n", b.to_string())
    t = df[df.occlusion == "time"].groupby(["dataset", "architecture", "start_s"]).drop.mean().unstack("start_s").round(1)
    print("\nDrop in balanced accuracy when a 0.5-s segment is set to zero (points; columns: segment start, s)\n", t.to_string())
    r = df[df.occlusion.str.startswith("region")].groupby(["dataset", "architecture", "occlusion"]).drop.mean().unstack("occlusion").round(1)
    print("\nDrop when a scalp region is set to zero (points)\n", r.to_string())


if __name__ == "__main__":
    main()
