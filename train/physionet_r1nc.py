#!/usr/bin/env python3
"""R1 with and without the crop on PhysioNet-MI (post hoc; manuscript V1.19, Sections 3.4 and 5.2; S4 row 26).

The binary pilot (train/pilot_binary.py, one seed) did not show the crop's asymmetry clearly on
PhysioNet-MI, but its interval was wide. This rerun asks the same question as the F1 crop family
(R1nc - R1 per architecture, and the change in the EEGNet - CSOANet-v2 gap) on the pilot data.

Fixed as in the pilot: PhysioNet-MI left vs right (runs 4/8/12, S088/S092/S100/S104 excluded; the pilot
cache results/pilot_binary/cache_lr_1-40Hz_0-4s.npz), 160 Hz, 1-40 Hz, 0-4 s, cross-subject 5 folds with
split seed 0 and 10 % validation subjects, fixed per-channel gain from the training subjects,
100 epochs, training seed = seed * 1000 + fold, retry once with +100 after a non-finite loss,
failure flag at training balanced accuracy <= 55 %.
Changed from the pilot:
  - architectures: EEGNet, ShallowConvNet-MN (the corrected design), MI-BMInet, CSOANet-v2;
  - recipes R1 and R1nc, both through train/configurable.py (the pilot's R1 used the copy of the same
    augmentation in the CSOANet repository), so the two differ only in the crop;
  - seeds 0 and 1 (pilot: 0);
  - every trained model is saved under <out>/models/.
80 runs (4 architectures x 2 recipes x 5 folds x 2 seeds). Output <out>/PN_r1nc_long.csv.

Usage (repository root):
  python -m train.physionet_r1nc --csoanet-root ..\\csoanet2026_v2_deploy --out results\\physionet_r1nc
  smoke test:  add --synthetic --epochs 2 --max-subjects 10
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from train import configurable as C
from train import pilot_binary as P
from train.baseline_repro import moabb_maxnorm

ARCHS = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
RECIPES = {"R1": dict(C.REGISTERED["R1"]), "R1nc": dict(C.REGISTERED["R1"], crop=False)}


def build(arch, ch, t, fs, deps):
    if arch == "ShallowConvNet-MN":
        from train.shallow import ShallowConvNet
        return ShallowConvNet(ch, t, 2)
    return P.build_model(arch, ch, t, 2, fs, deps)


def constrain(arch, m, deps):
    if arch == "ShallowConvNet-MN":
        return moabb_maxnorm(m)
    return P.constrain(arch, m, deps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True)
    ap.add_argument("--out", default="results/physionet_r1nc")
    ap.add_argument("--cache", default="results/pilot_binary/cache_lr_1-40Hz_0-4s.npz")
    ap.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--recipes", nargs="+", default=list(RECIPES), choices=list(RECIPES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-subjects", type=int, default=None, help="smoke tests only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="smoke test on synthetic data")
    a = ap.parse_args()

    deps = P.load_deploy(a.csoanet_root); tp = deps[0]; fs = tp.SFREQ
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "models").mkdir(exist_ok=True)
    if a.synthetic:
        X, y, g, _ = tp.load_synthetic(2, n_subjects=a.max_subjects or 20)
    else:
        if not Path(a.cache).exists():
            raise SystemExit(f"{a.cache} not found: run train/pilot_binary.py once to build the pilot cache")
        d = np.load(a.cache); X, y, g = d["X"], d["y"], d["g"]
        if a.max_subjects:
            k = np.isin(g, np.unique(g)[:a.max_subjects]); X, y, g = X[k], y[k], g[k]
    sess = np.zeros(len(y), np.int64)
    tag = "PN_SMOKE" if (a.synthetic or a.max_subjects) else "PN"
    print(f"{tag}: {len(y)} trials, {len(np.unique(g))} subjects, {X.shape[1]} ch x {X.shape[2]} | {dev}")
    (out / f"{tag}_settings.json").write_text(json.dumps(vars(a), indent=1, default=str))

    long_csv = out / f"{tag}_r1nc_long.csv"
    rows = pd.read_csv(long_csv).to_dict("records") if long_csv.exists() else []
    done = {(r["architecture"], r["recipe"], r["fold"], r["seed"]) for r in rows}
    Y = torch.from_numpy(y)
    for fold, (tr, va, te, te_s) in enumerate(tp.make_folds(g, sess, "cross-subject", 5, 0.1, 0)):
        Xn = torch.from_numpy(tp.normalise(X, tr, "fixed").astype(np.float32)).unsqueeze(1)
        for arch in a.archs:
            for rec in a.recipes:
                for seed in a.seeds:
                    if (arch, rec, fold, seed) in done:
                        continue
                    t0 = time.time(); run_seed = seed * 1000 + fold; retried = False
                    cfg = RECIPES[rec]

                    def fit(s):
                        m = build(arch, X.shape[1], X.shape[2], fs, deps)
                        return C.train_cfg(m, lambda mm: constrain(arch, mm, deps), cfg, Xn[tr], Y[tr], Xn[va], Y[va],
                                           2, a.epochs, dev, seed=s, amp=not a.no_amp, patience=15)
                    model, info = fit(run_seed)
                    if info["nonfinite"]:
                        model, info = fit(run_seed + 100); retried = True
                    failure = int(info["nonfinite"] or (not math.isnan(info["train_bacc"]) and info["train_bacc"] <= 55.0))
                    name = f"{tag}_{arch}_{rec}_{fold}_s{seed}"
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "models" / f"{name}.pt")
                    pred = C.logits_of(model, Xn[te], dev).argmax(1).numpy()
                    for s in te_s:
                        k = g[te] == s
                        rows.append(dict(subject=f"PN-S{int(s):03d}", dataset="PhysioNet-MI", fold=fold, architecture=arch,
                                         recipe=rec, seed=seed, bacc_f32=C.bacc(y[te][k], pred[k], 2), n_trials=int(k.sum()),
                                         train_acc=info["train_bacc"], val_acc=info["val_bacc"], best_epoch=info["best_epoch"],
                                         epochs=info["epochs_run"], training_failure=failure, retried=int(retried)))
                    pd.DataFrame(rows).to_csv(long_csv, index=False)
                    print(f"fold {fold} {arch:<17} {rec:<5} seed {seed}: train {info['train_bacc']:.1f} "
                          f"test {C.bacc(y[te], pred, 2):.1f} | {info['epochs_run']} ep"
                          f"{' FAIL' if failure else ''}{' retried' if retried else ''} | {time.time() - t0:.0f}s")
    summarise(pd.DataFrame(rows), a.archs)


def summarise(df, archs):
    """Descriptive only (the analysis with clustered intervals is in analysis/followup_v19.py)."""
    if not {"R1", "R1nc"} <= set(df.recipe):
        return
    s = df.groupby(["subject", "architecture", "recipe"]).bacc_f32.mean().unstack("recipe")
    eff = (s["R1nc"] - s["R1"]).unstack("architecture").reindex(columns=archs)
    print("\nCell means (%):\n", df.pivot_table(index="architecture", columns="recipe", values="bacc_f32").round(2))
    print("\nR1nc - R1 (subject mean, points):\n", eff.mean().round(2).to_string())
    if {"EEGNet", "CSOANet-v2"} <= set(eff.columns):
        print(f"EEGNet - CSOANet-v2 gap, R1nc minus R1: {(eff['EEGNet'] - eff['CSOANet-v2']).mean():+.2f}")
    print(f"training failures: {int(df.groupby(['architecture', 'recipe', 'fold', 'seed']).training_failure.first().sum())} runs")


if __name__ == "__main__":
    main()
