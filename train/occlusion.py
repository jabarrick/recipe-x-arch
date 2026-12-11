#!/usr/bin/env python3
"""NOTE (11 Dec 2026): for Lee2019-MI and Cho2017 this script scored models on the wrong subjects (K.folds is replaced
by the 10-fold split when train/independent_dreyer.py is imported). Superseded by train/occlusion_r1nc.py.

Where in the window and on which channels do the trained models find their information? (post hoc; manuscript V1.24;
S4 row 28). No training: occlusion on retained models.

For every retained model of a recipe without augmentation (or without the crop), the test subjects of its fold are
scored on the intact window and then with one part of the input set to zero (after gain normalisation, i.e. to the
channel's mean level): each 0.5-s time segment in turn, and each scalp region in turn. The drop in balanced accuracy
shows how much the model relies on that part.

Model sets (the recipe was chosen so that every architecture has retained models without the crop):
  Dreyer2023     results/independent/split0/models  IND_<arch>_R4_<fold>_s0.pt      (10 folds, 4 architectures)
  Lee2019-MI     results/exploratory_rev6/models     F1a_<arch>_R2va_<fold>_s<seed>.pt and F1a_ShallowConvNet-MN_R4_*
  Cho2017        results/exploratory_rev6/models     F1b_... as for Lee2019-MI
  PhysioNet-MI   results/physionet_r1nc/models       PN_<arch>_R1nc_<fold>_s<seed>.pt (time segments only)
Dreyer2023 shows a feedback bar from 1.25 s after the cue to the end of the 5-s window; if the models used visual or
ocular activity evoked by the bar, occluding frontal channels and late segments would matter most there.

Output: <out>/occlusion_long.csv (one row per model x occlusion), <out>/channel_names.json, printed summaries.
Usage (repository root):
  python -m train.occlusion --csoanet-root ..\\csoanet2026_v2_deploy --out results\\occlusion
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from train import explore_rev6 as E          # ShallowConvNet-MN, confirmatory cache redirect
from train import confirmatory as K
from train import configurable as C
from train import independent_dreyer as D   # IND unit and its folds (split seed 0 by default)
from train import physionet_r1nc as PN
from train.pilot_binary import load_deploy

SEG_S = 0.5
ARCHS = ["ShallowConvNet-MN", "ShallowConvNet", "EEGNet", "MI-BMInet", "CSOANet-v2"]
REGIONS = [("prefrontal", r"^(Fp|AF)"), ("frontal", r"^F(?!C|T|p)"), ("fronto-central", r"^(FC|FT)"),
           ("central/temporal", r"^(C(?!P)|T(?!P))"), ("centro-parietal", r"^(CP|TP)"), ("parietal", r"^P(?!O)"),
           ("parieto-occipital/occipital", r"^(PO|O|I)")]


@torch.no_grad()
def predict(model, X, dev, bs=256):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(dev)).float().argmax(1).cpu() for i in range(0, len(X), bs)]).numpy()


def subj_bacc(y, p, g):
    return float(np.mean([C.bacc(y[g == s], p[g == s], 2) for s in np.unique(g)]))


def channel_names(dataset_name):
    try:
        import mne
        from moabb.paradigms import LeftRightImagery
        import moabb.datasets as MD
        mne.set_log_level("ERROR")
        ds = getattr(MD, dataset_name)()
        ep, _, _ = LeftRightImagery(fmin=1.0, fmax=40.0, resample=250.0).get_data(dataset=ds, subjects=[ds.subject_list[0]], return_epochs=True)
        return list(ep.ch_names)
    except Exception as e:                       # names unavailable: regions are skipped for this dataset
        print(f"  channel names for {dataset_name} unavailable ({type(e).__name__}: {e})")
        return None


def regions(names):
    out = {}
    for r, pat in REGIONS:
        idx = [i for i, n in enumerate(names) if re.match(pat, n)]
        if idx:
            out[r] = idx
    return out


def run_set(tag, X, y, g, fold_list, normalise, build, model_files, fs, names, dev, rows):
    T = X.shape[-1]; L = int(round(SEG_S * fs)); segs = [(a, min(a + L, T)) for a in range(0, T, L)]
    reg = regions(names) if names else {}
    for key, tr, te, te_s in fold_list:
        mine = [(f, a, r, s) for f, a, r, k, s in model_files if k == key]
        if not mine:
            continue
        Xn = normalise(X, tr); Xte = torch.from_numpy(Xn[te]).unsqueeze(1); yte, gte = y[te], g[te]
        for f, arch, rec, seed in mine:
            m = build(arch, X.shape[1], T).to(dev)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            base = subj_bacc(yte, predict(m, Xte, dev), gte)
            rows.append(dict(dataset=tag, architecture=arch, recipe=rec, fold=key, seed=seed, occlusion="none", start_s=np.nan, bacc=base, drop=0.0))
            for a, b in segs:
                Z = Xte.clone(); Z[..., a:b] = 0
                v = subj_bacc(yte, predict(m, Z, dev), gte)
                rows.append(dict(dataset=tag, architecture=arch, recipe=rec, fold=key, seed=seed, occlusion="time", start_s=a / fs, bacc=v, drop=base - v))
            for r, idx in reg.items():
                Z = Xte.clone(); Z[:, :, idx, :] = 0
                v = subj_bacc(yte, predict(m, Z, dev), gte)
                rows.append(dict(dataset=tag, architecture=arch, recipe=rec, fold=key, seed=seed, occlusion="region:" + r, start_s=np.nan, bacc=v, drop=base - v))
        print(f"  {tag} fold {key}: {len(mine)} models")


def files(folder, pat):
    out = []
    for f in sorted(Path(folder).glob("*.pt")):
        m = re.match(pat, f.stem)
        if m:
            out.append((f, m.group("arch"), m.group("rec"), int(m.group("fold")), int(m.group("seed"))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True); ap.add_argument("--out", default="results/occlusion")
    ap.add_argument("--sets", nargs="+", default=["Dreyer2023", "Lee2019-MI", "Cho2017", "PhysioNet-MI"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, names_all = [], {}
    A = "|".join(re.escape(x) for x in ARCHS)
    gn = lambda X, tr: K.gain_normalise(X, tr)

    if "Dreyer2023" in a.sets:
        X, y, g, sess, _ = E._load("Dreyer2023", Path("results/independent/split0"))
        fl = [(k, tr, te, ts) for k, tr, va, te, ts in D.folds(g, sess, "cross-subject", 0.1, split_seed=0)]
        names = channel_names("Dreyer2023"); names_all["Dreyer2023"] = names
        mf = files("results/independent/split0/models", rf"^IND_(?P<arch>{A})_(?P<rec>R4)_(?P<fold>\d+)_s(?P<seed>\d+)$")
        run_set("Dreyer2023", X, y, g, fl, gn, lambda ar, ch, t: K.build(ar, ch, t, False, deps), mf, 250.0, names, dev, rows); del X
    for unit, tag, ds in (("F1a", "Lee2019-MI", "Lee2019_MI"), ("F1b", "Cho2017", "Cho2017")):
        if tag not in a.sets:
            continue
        X, y, g, sess, _ = E._load(ds, Path("results/confirmatory"))
        fl = [(k, tr, te, ts) for k, tr, va, te, ts in K.folds(g, sess, "cross-subject", 0.1)]
        names = channel_names(ds); names_all[tag] = names
        mf = files("results/exploratory_rev6/models", rf"^{unit}_(?P<arch>{A})_(?P<rec>R2va|R4)_(?P<fold>\d+)_s(?P<seed>\d+)$")
        mf = [x for x in mf if x[2] == "R2va" or x[1] == "ShallowConvNet-MN"]
        run_set(tag, X, y, g, fl, gn, lambda ar, ch, t: K.build(ar, ch, t, False, deps), mf, 250.0, names, dev, rows); del X
    if "PhysioNet-MI" in a.sets:
        tp = deps[0]; d = np.load("results/pilot_binary/cache_lr_1-40Hz_0-4s.npz"); X, y, g = d["X"], d["y"], d["g"]
        sess = np.zeros(len(y), np.int64)
        fl = [(k, tr, te, ts) for k, (tr, va, te, ts) in enumerate(tp.make_folds(g, sess, "cross-subject", 5, 0.1, 0))]
        mf = files("results/physionet_r1nc/models", rf"^PN_(?P<arch>{A})_(?P<rec>R1nc)_(?P<fold>\d+)_s(?P<seed>\d+)$")
        run_set("PhysioNet-MI", X, y, g, fl, lambda X_, tr: tp.normalise(X_, tr, "fixed").astype(np.float32),
                lambda ar, ch, t: PN.build(ar, ch, t, tp.SFREQ, deps), mf, tp.SFREQ, None, dev, rows)
    df = pd.DataFrame(rows); df.to_csv(out / "occlusion_long.csv", index=False)
    (out / "channel_names.json").write_text(json.dumps(names_all, indent=1))
    t = df[df.occlusion == "time"].groupby(["dataset", "architecture", "start_s"]).drop.mean().unstack("start_s").round(1)
    print("\nDrop in balanced accuracy when a 0.5-s segment is set to zero (points; columns: segment start, s)\n", t.to_string())
    r = df[df.occlusion.str.startswith("region")].groupby(["dataset", "architecture", "occlusion"]).drop.mean().unstack("occlusion").round(1)
    print("\nDrop when a scalp region is set to zero (points)\n", r.to_string())


if __name__ == "__main__":
    main()
