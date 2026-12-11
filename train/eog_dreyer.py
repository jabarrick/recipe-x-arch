#!/usr/bin/env python3
"""Is the early, cue-locked information in Dreyer2023 ocular or muscular? (sixth internal review; post hoc; S4 row 31)

Dreyer2023 was recorded with three EOG and two EMG channels, which the study did not use. This script decodes left
against right from them, segment by segment, with the folds of split 0 of the independent test, and does the same
for the 27 EEG channels with the same simple classifier, so the three are comparable.
  data      EOG/EMG channels are loaded through MOABB 1.7.2 with the study's preprocessing (1-40 Hz, 250 Hz, 0-5 s
            after the cue; no common-average reference). The channels are re-typed as EEG before MOABB filters and
            epochs them, so events, filter and epoching are MOABB's. Trials are checked against the study's cache.
  features  per 0.5-s segment: each channel's mean in five 0.1-s bins and its log-variance; for EOG and EMG also
            the pairwise differences of channels. Standardised on the training subjects.
  model     shrinkage LDA, trained on the training and validation subjects of each fold, tested on the test subjects.
  output    <out>/eog_decoding.csv   balanced accuracy per channel set x window x test subject
            <out>/erp_right_minus_left.csv   grand-average class difference per channel and time (mean, sem over subjects)
            <out>/aux_cache.npz      the epoched EOG/EMG trials
No GPU. Usage (repository root):  python -m train.eog_dreyer --out results\\review6\\eog
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd

FS, SEG = 250, 125
CACHE = Path("results/independent/split0/cache_Dreyer2023_1-40Hz_250Hz.npz")


def load_aux(g_ref, y_ref, cache):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], list(d["names"]), d["keep"]
    import mne, moabb
    import moabb.datasets as MD
    from moabb.paradigms import LeftRightImagery
    assert moabb.__version__ == "1.7.2", moabb.__version__
    mne.set_log_level("ERROR")
    found = {}

    class DreyerAux(MD.Dreyer2023):
        def _get_single_subject_data(self, subject):
            data = super()._get_single_subject_data(subject)
            for sess in data.values():
                for raw in sess.values():
                    aux = [c for c in raw.ch_names if c.upper().startswith(("EOG", "EMG"))]
                    if aux:
                        raw.set_channel_types({c: "eeg" for c in aux}, on_unit_change="ignore")
                    found["names"] = aux; found["all"] = list(raw.ch_names)
            return data

    ds = DreyerAux()
    ds._get_single_subject_data(int(np.unique(g_ref)[0]))
    names = found.get("names") or []
    print("channels in the raw files:", found.get("all"))
    if not names:
        raise SystemExit("MOABB's Dreyer2023 loader exposes no EOG/EMG channel; send this output back.")
    print("auxiliary channels:", names)
    par = LeftRightImagery(fmin=1.0, fmax=40.0, resample=float(FS), channels=names)
    T = None; Xs = []; keep = np.zeros(len(y_ref), bool)
    for s in np.unique(g_ref):
        idx = np.flatnonzero(g_ref == s)
        try:
            Xi, labels, _ = par.get_data(dataset=ds, subjects=[int(s)])
        except Exception as e:
            print(f"  S{int(s):02d}: skipped ({type(e).__name__}: {e})"[:200]); continue
        yi = (np.asarray(labels) == "right_hand").astype(np.int64)
        if len(yi) != len(idx) or not np.array_equal(yi, y_ref[idx]):
            print(f"  S{int(s):02d}: skipped, trials do not match the study cache ({len(yi)} vs {len(idx)})"); continue
        Xs.append(Xi.astype(np.float32)); keep[idx] = True
        T = Xi.shape[2] if T is None else min(T, Xi.shape[2])
        print(f"  S{int(s):02d}: {len(yi)} trials, {Xi.shape[1]} ch x {Xi.shape[2]}")
    X = np.concatenate([x[:, :, :T] for x in Xs])
    np.savez(cache, X=X, names=np.array(names), keep=keep)
    return X, names, keep


def with_diffs(X, names):
    pairs = list(itertools.combinations(range(X.shape[1]), 2))
    D = np.stack([X[:, i] - X[:, j] for i, j in pairs], 1) if pairs else X[:, :0]
    return np.concatenate([X, D], 1), list(names) + [f"{names[i]}-{names[j]}" for i, j in pairs]


def feats(X, a, b):
    """Windows [a, b) in samples, as consecutive 0.5-s segments: binned means and log-variance per channel."""
    out = []
    for s in range(a, b - SEG + 1, SEG):
        x = X[:, :, s:s + SEG]
        out.append(x.reshape(x.shape[0], x.shape[1], 5, SEG // 5).mean(-1).reshape(len(x), -1))
        out.append(np.log(x.var(-1) + 1e-12))
    return np.concatenate(out, 1)


def folds(g, n_folds=10, val_frac=0.1, split_seed=0):
    subs = np.unique(g); rng = np.random.default_rng(split_seed); rng.shuffle(subs)
    for k, test in enumerate(np.array_split(subs, n_folds)):
        rest = np.setdiff1d(subs, test); rest = rest[rng.permutation(len(rest))]     # same stream as the study
        yield k, np.flatnonzero(np.isin(g, rest)), np.flatnonzero(np.isin(g, test)), test


def bacc(y, p):
    return 100.0 * float(np.mean([(p[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


def main():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/review6/eog"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE, allow_pickle=True); Xe, y, g = d["X"], d["y"], d["g"]
    Xa, names, keep = load_aux(g, y, out / "aux_cache.npz")
    Xe, y, g = Xe[keep], y[keep], g[keep]
    T = min(Xe.shape[2], Xa.shape[2]); Xe, Xa = Xe[:, :, :T], Xa[:, :, :T]
    print(f"{len(np.unique(g))} subjects, {len(y)} trials, {T} samples; auxiliary channels {names}")
    eog = [i for i, n in enumerate(names) if n.upper().startswith("EOG")]
    emg = [i for i, n in enumerate(names) if n.upper().startswith("EMG")]
    try:
        eeg_names = json.loads(Path("results/occlusion/channel_names.json").read_text())["Dreyer2023"]
    except Exception:
        eeg_names = [f"EEG{i}" for i in range(Xe.shape[1])]
    sets = {"EEG": (Xe, eeg_names)}
    if eog: sets["EOG"] = with_diffs(Xa[:, eog], [names[i] for i in eog])
    if emg: sets["EMG"] = with_diffs(Xa[:, emg], [names[i] for i in emg])
    n_seg = T // SEG
    windows = {f"{k * 0.5:g}-{k * 0.5 + 0.5:g} s": (k * SEG, (k + 1) * SEG) for k in range(n_seg)}
    windows.update({"whole window": (0, n_seg * SEG), "from 0.5 s": (SEG, n_seg * SEG), "from 1 s": (2 * SEG, n_seg * SEG)})
    rows = []
    for sname, (X, _) in sets.items():
        for wname, (w0, w1) in windows.items():
            F = feats(X, w0, w1)
            for k, tr, te, te_s in folds(g):
                clf = make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")).fit(F[tr], y[tr])
                p = clf.predict(F[te])
                for s in te_s:
                    m = g[te] == s
                    rows.append(dict(channels=sname, window=wname, fold=k, subject=int(s), bacc=bacc(y[te][m], p[m]), n_trials=int(m.sum())))
            print(f"{sname:4s} {wname:13s} {np.mean([r['bacc'] for r in rows if r['channels'] == sname and r['window'] == wname]):5.1f}")
    df = pd.DataFrame(rows); df.to_csv(out / "eog_decoding.csv", index=False)
    print(df.groupby(["window", "channels"], sort=False).bacc.mean().unstack("channels").round(1).to_string())
    erp = []
    for sname, (X, chn) in sets.items():
        per = np.stack([X[(g == s) & (y == 1)].mean(0) - X[(g == s) & (y == 0)].mean(0) for s in np.unique(g)])   # subj x ch x T
        mean, sem = per.mean(0), per.std(0, ddof=1) / np.sqrt(len(per))
        for c, n in enumerate(chn):
            erp.append(pd.DataFrame(dict(channels=sname, channel=n, time_s=np.arange(T) / FS, mean=mean[c], sem=sem[c])))
    pd.concat(erp).to_csv(out / "erp_right_minus_left.csv", index=False)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
