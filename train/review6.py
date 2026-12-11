#!/usr/bin/env python3
"""Runs requested by the sixth internal review of the manuscript (V1.31). Post hoc, exploratory; S4 row 31.

One driver for three questions, all cross-subject with the confirmatory folds, seeds, gain normalisation, failure
flag and retry; every model is retained; no int8 export.
  A  window start: the trial window starts --tmin seconds after the cue (0.5 or 1.0 s) instead of 0. Does the cost of
     R1's crop (R1nc - R1), and its asymmetry between heads, survive without the first second?
  C  dose-response of a plain time shift: R4 plus a translation of every training window by a random offset, uniform
     in [-p, +p] of the window length, zero-filled (one offset per batch; not applied to validation or test).
     Recipes R4ts025, R4ts050, R4ts100 and R4ts200 (p = 2.5, 5, 10 and 20 %); p = 0 is R4.
  D  full precision (--no-amp) for R1 and R1nc.
Architectures: EEGNet, CSOANet-v2, MI-BMInet, ShallowConvNet-MN (own constraints) and the two swapped heads of
train/headswap.py (EEGNet-GAP, CSOANet-v2-flat).
Units: F1a (Lee2019-MI), F1b (Cho2017): 5 folds x seeds 0, 1, 2, as registered. IND (Dreyer2023): the 10 folds of
split 0 of the independent test, training seed 0 (pass --seeds 0), read from the cache of that test.
Output: <out>/<unit>_long.csv (columns as in the other drivers, plus tmin and amp) and <out>/models/.
Usage (repository root), e.g.:
  python -m train.review6 --csoanet-root ..\\csoanet2026_v2_deploy --out results\\review6\\window ^
         --units F1a F1b --archs EEGNet CSOANet-v2 --recipes R1 R1nc --tmin 0.5 1.0
"""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from train import explore_rev6 as E          # R1nc, ShallowConvNet-MN (patches K.build / K.constrain)
from train import confirmatory as K
from train import configurable as C
from train import headswap as H
from train.pilot_binary import load_deploy

SWAPPED = ("EEGNet-GAP", "CSOANet-v2-flat")
ARCHS = ["EEGNet", "CSOANet-v2", "MI-BMInet", "ShallowConvNet-MN", *SWAPPED]
DOSES = {"R4ts025": 0.025, "R4ts050": 0.05, "R4ts100": 0.10, "R4ts200": 0.20}
for _k, _p in DOSES.items():
    C.REGISTERED[_k] = dict(C.REGISTERED["R4"], tshift=_p)
C.AUGS = tuple(C.AUGS) + ("tshift",)          # so that train_cfg calls augment() for the dose recipes
CACHE = {"F1a": ("Lee2019_MI", "results/confirmatory", 5), "F1b": ("Cho2017", "results/confirmatory", 5),
         "IND": ("Dreyer2023", "results/independent/split0", 10)}

_aug = C.augment                              # explore_rev6's wrapper around the R1 package


def translate(X, s):
    """Move the window by s samples (s > 0: later), zero-filling what is uncovered."""
    if s == 0:
        return X
    T = X.shape[-1]; out = torch.zeros_like(X)
    if s > 0:
        out[..., s:] = X[..., :T - s]
    else:
        out[..., :T + s] = X[..., -s:]
    return out


def augment(X, Y, nc, cfg, *args, **kw):
    p = cfg.get("tshift", 0.0)
    if p:
        m = int(round(p * X.shape[-1]))
        X = translate(X, int(torch.randint(-m, m + 1, (1,))))
    return _aug(X, Y, nc, cfg, *args, **kw)


C.augment = augment


def load_band(ds, y_ref, g_ref, fmin, fmax):
    """The unit's trials band-passed fmin-fmax Hz instead of 1-40 Hz (MOABB 1.7.2, otherwise the study's preprocessing).
    Built once per dataset into results/review6/cache_band; the trials are checked against the 1-40 Hz cache."""
    cache = Path("results/review6/cache_band") / f"cache_{ds}_{fmin:g}-{fmax:g}Hz_250Hz.npz"
    if cache.exists():
        return np.load(cache)["X"]
    K._check_moabb()
    import mne
    import moabb.datasets as MD
    from moabb.paradigms import LeftRightImagery
    mne.set_log_level("ERROR")
    d = getattr(MD, ds)(); par = LeftRightImagery(fmin=fmin, fmax=fmax, resample=K.FS); Xs = []
    for s in np.unique(g_ref):
        Xi, labels, _ = par.get_data(dataset=d, subjects=[int(s)])
        yi = (np.asarray(labels) == "right_hand").astype(np.int64)
        if not np.array_equal(yi, y_ref[g_ref == s]):
            raise RuntimeError(f"{ds} S{int(s)}: trials differ from the 1-40 Hz cache")
        Xi = Xi.astype(np.float32); Xi -= Xi.mean(axis=1, keepdims=True); Xs.append(Xi)
        print(f"  {ds} S{int(s):02d}: {len(yi)} trials at {fmin:g}-{fmax:g} Hz", flush=True)
    T = min(x.shape[2] for x in Xs); X = np.concatenate([x[:, :, :T] for x in Xs])
    cache.parent.mkdir(parents=True, exist_ok=True); np.savez(cache, X=X)
    return X


def aux_input(mode, X, y, g):
    """Dreyer2023 only. 'eog': the three EOG channels instead of the EEG. 'eeg_minus_eog': the EEG after the EOG
    channels have been regressed out of every EEG channel, per subject (least squares over all trials and samples)."""
    d = np.load("results/review6/eog/aux_cache.npz", allow_pickle=True); A, names, keep = d["X"], [str(n) for n in d["names"]], d["keep"]
    eog = [i for i, n in enumerate(names) if n.upper().startswith("EOG")]
    X, y, g = X[keep], y[keep], g[keep]; T = min(X.shape[2], A.shape[2]); X, A = X[:, :, :T], A[:, eog, :T].astype(np.float32)
    if mode == "eog":
        return A, y, g
    out = np.empty_like(X)
    for s in np.unique(g):
        k = g == s
        Ef = A[k].transpose(1, 0, 2).reshape(len(eog), -1).astype(np.float64); Ef -= Ef.mean(1, keepdims=True)
        Bf = X[k].transpose(1, 0, 2).reshape(X.shape[1], -1).astype(np.float64)
        coef = Bf @ Ef.T @ np.linalg.pinv(Ef @ Ef.T)
        out[k] = (Bf - coef @ Ef).reshape(X.shape[1], int(k.sum()), T).transpose(1, 0, 2)
    return out, y, g


def folds(g, n_folds, val_frac=0.1, split_seed=0):
    """K.folds (n_folds = 5) and the folds of train/independent_dreyer.py (n_folds = 10), same random stream."""
    subs = np.unique(g); rng = np.random.default_rng(split_seed); rng.shuffle(subs)
    for k, test in enumerate(np.array_split(subs, n_folds)):
        rest = np.setdiff1d(subs, test); rest = rest[rng.permutation(len(rest))]
        n_val = max(1, int(round(len(rest) * val_frac)))
        tr_s, va_s = rest[n_val:], rest[:n_val]
        yield k, *(np.flatnonzero(np.isin(g, x)) for x in (tr_s, va_s, test)), test


def build(arch, ch, t, deps):
    return H.build(arch, ch, t, deps) if arch in SWAPPED else K.build(arch, ch, t, False, deps)


def constrain(arch, m, deps):
    return H.constrain(arch, m, deps) if arch in SWAPPED else K.constrain(arch, m, deps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--units", nargs="+", default=["F1a", "F1b"], choices=list(CACHE))
    ap.add_argument("--archs", nargs="+", required=True, choices=ARCHS)
    ap.add_argument("--recipes", nargs="+", required=True)
    ap.add_argument("--tmin", nargs="+", type=float, default=[0.0], help="window start(s) in seconds after the cue")
    ap.add_argument("--tlen", type=float, default=None, help="window length in seconds (default: to the end of the trial window)")
    ap.add_argument("--band", nargs=2, type=float, default=None, help="band-pass in Hz instead of 1-40 (rebuilds the data cache)")
    ap.add_argument("--input", choices=["eeg", "eog", "eeg_minus_eog"], default="eeg", help="Dreyer2023 only")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-folds", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    for r in a.recipes:
        if r not in C.REGISTERED:
            raise SystemExit(f"unknown recipe {r}; known: {sorted(C.REGISTERED)}")
    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True)
    amp = not a.no_amp
    for unit in a.units:
        ds, cache_dir, n_folds = CACHE[unit]
        X0, y, g, sess, _ = E._load(ds, Path(cache_dir))
        if a.band:
            X0 = load_band(ds, y, g, *a.band)
        if a.input != "eeg":
            assert unit == "IND", "--input eog / eeg_minus_eog is for Dreyer2023 only"
            X0, y, g = aux_input(a.input, X0, y, g)
        Y = torch.from_numpy(y)
        long_csv = out / f"{unit}_long.csv"
        rows = pd.read_csv(long_csv).to_dict("records") if long_csv.exists() else []
        done = {(r["architecture"], r["recipe"], int(r["fold"]), int(r["seed"]), round(float(r["tmin"]), 2)) for r in rows}
        for tmin in a.tmin:
            n0 = int(round(tmin * K.FS)); X = X0[:, :, n0:] if a.tlen is None else X0[:, :, n0:n0 + int(round(a.tlen * K.FS))]
            print(f"{unit} {ds}: window from {tmin:g} s, {X.shape[1]} ch x {X.shape[2]} samples, amp={amp}")
            for key, tr, va, te, te_s in folds(g, n_folds):
                if a.max_folds is not None and key >= a.max_folds:
                    break
                todo = [(arch, rec, seed) for arch in a.archs for rec in a.recipes for seed in a.seeds
                        if (arch, rec, int(key), seed, round(tmin, 2)) not in done]
                if not todo:
                    continue
                Xn = torch.from_numpy(K.gain_normalise(X, tr)).unsqueeze(1)
                for arch, rec, seed in todo:
                    t0 = time.time(); cfg = K.recipe_cfg(rec, False); cfg.setdefault("tshift", 0.0)
                    s0 = seed * 1000 + int(key); retried = False

                    def fit(s):
                        m = build(arch, X.shape[1], X.shape[2], deps)
                        return C.train_cfg(m, lambda mm: constrain(arch, mm, deps), cfg, Xn[tr], Y[tr], Xn[va], Y[va],
                                           2, a.epochs, dev, seed=s, amp=amp, patience=15)
                    model, info = fit(s0)
                    if info["nonfinite"]:
                        model, info = fit(s0 + 100); retried = True
                    fail = int(info["nonfinite"] or (not math.isnan(info["train_bacc"]) and info["train_bacc"] <= 55.0))
                    name = f"{unit}_{arch}_{rec}_t{int(round(tmin * 100)):03d}_{key}_s{seed}"
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "models" / f"{name}.pt")
                    pred = C.logits_of(model, Xn[te], dev).argmax(1).numpy()
                    for s in te_s:
                        k = g[te] == s
                        rows.append(dict(subject=f"{unit}-S{int(s):03d}", dataset=ds, fold=key, architecture=arch, recipe=rec,
                                         seed=seed, tmin=tmin, tlen=a.tlen, band="1-40" if not a.band else f"{a.band[0]:g}-{a.band[1]:g}", input=a.input, amp=int(amp), bacc_f32=C.bacc(y[te][k], pred[k], 2),
                                         n_trials=int(k.sum()), train_acc=info["train_bacc"], val_acc=info["val_bacc"],
                                         best_epoch=info["best_epoch"], epochs=info["epochs_run"], training_failure=fail,
                                         retried=int(retried)))
                    pd.DataFrame(rows).to_csv(long_csv, index=False)
                    print(f"{unit} t{tmin:g} {key} {arch:<17} {rec:<8} seed {seed}: train {info['train_bacc']:.1f} "
                          f"test {C.bacc(y[te], pred, 2):.1f} | {info['epochs_run']} ep{' FAIL' if fail else ''} | {time.time() - t0:.0f}s")
                del Xn
        del X0
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
