#!/usr/bin/env python3
"""Head-swap test of the crop mechanism (post hoc, exploratory; manuscript V1.24; S4 row 28).

Hypothesis from the main analysis: R1's crop, which shifts the kept segment by up to 0.4 s in training only, harms
architectures whose classifier weights depend on the time position and spares one that averages over time first.
Test: swap the heads and see whether the crop sensitivity follows the head.
  EEGNet-GAP        EEGNet-8,2 with its flatten + dense head replaced by a global average over time and space and a
                    dense layer on the F2 = 16 features (max-norm 1 on the spatial filters and 0.25 on the dense layer,
                    as in EEGNet)
  CSOANet-v2-flat   CSOANet-v2 with its global average replaced by flatten + dense over all remaining time steps
                    (CSOANet-v2's own max-norm 0.25 on every filter and on the dense layer)
Recipes R1 and R1nc; Lee2019-MI and Cho2017 cross-subject (folds, seeds, gain normalisation, failure flag and retry of
the confirmatory driver; mixed precision as in the registered runs); 2 x 2 x 2 x 5 x 3 = 120 runs; models retained.
The original heads are the registered R1 runs and the R1nc follow-up runs.
Output: <out>/<unit>_long.csv.
Usage (repository root):
  python -m train.headswap --csoanet-root ..\\csoanet2026_v2_deploy --out results\\headswap
"""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from train import explore_rev6 as E          # registers R1nc
from train import confirmatory as K
from train import configurable as C
from train.pilot_binary import load_deploy

ARCHS = ["EEGNet-GAP", "CSOANet-v2-flat"]


class _FlatHead(nn.Module):
    """CSOANet-v2 forward with flatten + dense instead of the global average."""

    def __init__(self, base, ch, t):
        super().__init__()
        self.base = base
        with torch.no_grad():
            n = self._features(torch.zeros(1, 1, ch, t)).numel()
        self.fc_flat = nn.Linear(n, base.fc.out_features)
        nn.init.xavier_uniform_(self.fc_flat.weight); nn.init.zeros_(self.fc_flat.bias)
        base.fc = nn.Identity()                       # unused

    def _features(self, x):
        b = self.base
        x = b.stage1(x)
        terms = b._terms(x); w = b._weights(terms)
        fused = sum(w[i] * terms[i] for i in range(6)) if w.dim() == 1 else sum(w[:, i, None, None, None] * terms[i] for i in range(6))
        x = b.act2(b.bn2(fused + x))
        return b.drop3(b.pool3(b.act3(b.bn3(b.pw3(b.dw3(x))))))

    def forward(self, x):
        return self.fc_flat(self._features(x).flatten(1))


def build(arch, ch, t, deps):
    if arch == "EEGNet-GAP":
        m = K.build("EEGNet", ch, t, False, deps)
        f2 = m.block2[1].out_channels
        m.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(f2, 2))
        nn.init.xavier_uniform_(m.classifier[2].weight); nn.init.zeros_(m.classifier[2].bias)
        return m
    if arch == "CSOANet-v2-flat":
        return _FlatHead(K.build("CSOANet-v2", ch, t, False, deps), ch, t)
    raise ValueError(arch)


@torch.no_grad()
def constrain(arch, m, deps):
    if arch == "EEGNet-GAP":
        w = m.block1[2].weight; w.copy_(torch.renorm(w, 2, 0, 1.0))
        w = m.classifier[2].weight; w.copy_(torch.renorm(w, 2, 0, 0.25))
    else:
        deps[3].CSOANetV2.max_norm(m, v=0.25)         # every weight with >= 2 dims, including fc_flat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csoanet-root", required=True); ap.add_argument("--out", default="results/headswap")
    ap.add_argument("--units", nargs="+", default=["F1a", "F1b"]); ap.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--recipes", nargs="+", default=["R1", "R1nc"]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    deps = load_deploy(a.csoanet_root)
    dev = torch.device("cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu")
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True)
    for unit in a.units:
        ds, protocol = K.UNITS[unit]
        X, y, g, sess, _ = E._load(ds, Path("results/confirmatory"))
        Y = torch.from_numpy(y)
        long_csv = out / f"{unit}_long.csv"
        rows = pd.read_csv(long_csv).to_dict("records") if long_csv.exists() else []
        done = {(r["architecture"], r["recipe"], r["fold"], r["seed"]) for r in rows}
        for key, tr, va, te, te_s in K.folds(g, sess, protocol, 0.1):
            Xn = torch.from_numpy(K.gain_normalise(X, tr)).unsqueeze(1)
            for arch in a.archs:
                for rec in a.recipes:
                    for seed in a.seeds:
                        if (arch, rec, key, seed) in done:
                            continue
                        t0 = time.time(); cfg = K.recipe_cfg(rec, False); s0 = seed * 1000 + int(key); retried = False

                        def fit(s):
                            m = build(arch, X.shape[1], X.shape[2], deps)
                            return C.train_cfg(m, lambda mm: constrain(arch, mm, deps), cfg, Xn[tr], Y[tr], Xn[va], Y[va],
                                               2, a.epochs, dev, seed=s, amp=True, patience=15)
                        model, info = fit(s0)
                        if info["nonfinite"]:
                            model, info = fit(s0 + 100); retried = True
                        fail = int(info["nonfinite"] or (not math.isnan(info["train_bacc"]) and info["train_bacc"] <= 55.0))
                        name = f"{unit}_{arch}_{rec}_{key}_s{seed}"
                        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "models" / f"{name}.pt")
                        pred = C.logits_of(model, Xn[te], dev).argmax(1).numpy()
                        for s in te_s:
                            k = g[te] == s
                            rows.append(dict(subject=f"{unit}-S{int(s):03d}", dataset=ds, fold=key, architecture=arch, recipe=rec,
                                             seed=seed, bacc_f32=C.bacc(y[te][k], pred[k], 2), n_trials=int(k.sum()),
                                             train_acc=info["train_bacc"], val_acc=info["val_bacc"], best_epoch=info["best_epoch"],
                                             epochs=info["epochs_run"], training_failure=fail, retried=int(retried)))
                        pd.DataFrame(rows).to_csv(long_csv, index=False)
                        print(f"{unit} {key} {arch:<16} {rec:<5} seed {seed}: train {info['train_bacc']:.1f} test {C.bacc(y[te], pred, 2):.1f}"
                              f" | {info['epochs_run']} ep{' FAIL' if fail else ''} | {time.time() - t0:.0f}s")
        del X


if __name__ == "__main__":
    main()
