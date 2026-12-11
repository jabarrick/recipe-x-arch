#!/usr/bin/env python3
"""A shared recipe developed independently of all four compared models (post hoc, exploratory; manuscript V1.24;
S4 row 28).

R5 is the training recipe published with EEG Conformer (Song et al., 2023, IEEE TNSRE 31:710-719; released code
conformer_BCIIV2b.py, the two-class script), a model that is not among the four compared here:
  Adam, learning rate 2e-4, betas (0.5, 0.999); cross-entropy; batch of 100 real trials plus 100 trials made by
  segmentation and reconstruction (S&R): each synthetic trial of a class is assembled from 8 equal time segments,
  segment j taken from position j of a randomly chosen training trial of the same class (time order kept, so training
  and test windows are aligned); 50 synthetic trials per class per step.
Adaptations, stated in the paper: 100 epochs instead of 2000 (as for every recipe here); the released code reports the
best test accuracy over epochs, which we do not use: we keep the weights of the last epoch, as the released code saves
them; mixed precision, as for R1-R4 (a first attempt in full precision took about 100 GPU hours and was stopped
after 15 runs; those runs are kept in results/indep_recipe_fp32_partial). Validation accuracy is logged but not used for selection.
Architectures EEGNet, ShallowConvNet-MN, MI-BMInet, CSOANet-v2 with their own weight constraints; Lee2019-MI and
Cho2017 cross-subject with the confirmatory folds and seeds; 4 x 2 x 5 x 3 = 120 runs; models retained.
Usage (repository root):
  python -m train.indep_recipe --csoanet-root ..\\csoanet2026_v2_deploy --out results\\indep_recipe_amp
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train import explore_rev6 as E          # ShallowConvNet-MN in K.build / K.constrain
from train import confirmatory as K
from train import configurable as C
from train.pilot_binary import load_deploy

ARCHS = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
LR, BETAS, BATCH, N_SEG = 2e-4, (0.5, 0.999), 100, 8


def sr_batch(Xtr, Ytr, n_per_class, rng):
    """Segmentation and reconstruction: n_per_class synthetic trials per class from same-class training trials."""
    T = Xtr.shape[-1]; edges = np.linspace(0, T, N_SEG + 1).astype(int); xs, ys = [], []
    for c in (0, 1):
        idx = np.flatnonzero(Ytr == c)
        out = np.empty((n_per_class,) + Xtr.shape[1:], dtype=np.float32)
        for j in range(N_SEG):
            pick = rng.choice(idx, n_per_class)
            out[..., edges[j]:edges[j + 1]] = Xtr[..., edges[j]:edges[j + 1]][pick]      # copies the segment only
        xs.append(out); ys.append(np.full(n_per_class, c))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


def train_r5(model, constrain_fn, Xtr, Ytr, Xva, Yva, epochs, dev, seed, amp=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = model.to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
    use_amp = dev.type == "cuda" and amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    Xtr_np, Ytr_np = Xtr.numpy(), Ytr.numpy(); log = []; nonfinite = False
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Ytr)); losses = []
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < 2:
                continue
            xa, ya = sr_batch(Xtr_np, Ytr_np, BATCH // 2, rng)
            xb = torch.cat([Xtr[idx], xa]).to(dev); yb = torch.cat([Ytr[idx], ya]).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(xb).float(), yb)
            if not torch.isfinite(loss):
                nonfinite = True; break
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); constrain_fn(model); losses.append(float(loss))
        if nonfinite:
            break
        lg = C.logits_of(model, Xva, dev)
        log.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), val_loss=float(F.cross_entropy(lg, Yva)),
                        val_bacc=C.bacc(Yva.numpy(), lg.argmax(1).numpy(), 2)))
    step = max(1, len(Ytr) // 2000)
    tb = C.bacc(Ytr[::step].numpy(), C.logits_of(model, Xtr[::step], dev).argmax(1).numpy(), 2) if not nonfinite else float("nan")
    return model, dict(train_bacc=tb, val_bacc=log[-1]["val_bacc"] if log else float("nan"), epochs_run=len(log), nonfinite=nonfinite), log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True); ap.add_argument("--out", default="results/indep_recipe_amp")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--units", nargs="+", default=["F1a", "F1b"]); ap.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True); (out / "epochlogs").mkdir(exist_ok=True)
    for unit in a.units:
        ds, protocol = K.UNITS[unit]
        X, y, g, sess, _ = E._load(ds, Path("results/confirmatory"))
        Y = torch.from_numpy(y)
        long_csv = out / f"{unit}_long.csv"
        rows = pd.read_csv(long_csv).to_dict("records") if long_csv.exists() else []
        done = {(r["architecture"], r["fold"], r["seed"]) for r in rows}
        for key, tr, va, te, te_s in K.folds(g, sess, protocol, 0.1):
            Xn = torch.from_numpy(K.gain_normalise(X, tr)).unsqueeze(1)
            for arch in a.archs:
                for seed in a.seeds:
                    if (arch, key, seed) in done:
                        continue
                    t0 = time.time(); s0 = seed * 1000 + int(key); retried = False

                    def fit(s):
                        m = K.build(arch, X.shape[1], X.shape[2], False, deps)
                        return train_r5(m, lambda mm: K.constrain(arch, mm, deps), Xn[tr], Y[tr], Xn[va], Y[va], a.epochs, dev, s, amp=not a.no_amp)
                    model, info, log = fit(s0)
                    if info["nonfinite"]:
                        model, info, log = fit(s0 + 100); retried = True
                    fail = int(info["nonfinite"] or (not math.isnan(info["train_bacc"]) and info["train_bacc"] <= 55.0))
                    name = f"{unit}_{arch}_R5_{key}_s{seed}"
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "models" / f"{name}.pt")
                    (out / "epochlogs" / f"{name}.json").write_text(json.dumps(log))
                    pred = C.logits_of(model, Xn[te], dev).argmax(1).numpy()
                    for s in te_s:
                        k = g[te] == s
                        rows.append(dict(subject=f"{unit}-S{int(s):03d}", dataset=ds, fold=key, architecture=arch, recipe="R5",
                                         seed=seed, bacc_f32=C.bacc(y[te][k], pred[k], 2), n_trials=int(k.sum()),
                                         train_acc=info["train_bacc"], val_acc=info["val_bacc"], best_epoch=info["epochs_run"],
                                         epochs=info["epochs_run"], training_failure=fail, retried=int(retried)))
                    pd.DataFrame(rows).to_csv(long_csv, index=False)
                    print(f"{unit} {key} {arch:<17} R5 seed {seed}: train {info['train_bacc']:.1f} test {C.bacc(y[te], pred, 2):.1f}"
                          f" | {info['epochs_run']} ep{' FAIL' if fail else ''} | {time.time() - t0:.0f}s")
        del X


if __name__ == "__main__":
    main()
