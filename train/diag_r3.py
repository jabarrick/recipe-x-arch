#!/usr/bin/env python3
"""Diagnostic runs for CSOANet-v2 under R3 (post hoc; manuscript V1.19, Section 4.4; S4 row 26). F1 only.

Under R3 (Adam 1e-2, eps 1e-7, step schedule, batch 16, no augmentation, lowest validation loss),
CSOANet-v2 stayed at or below 55 % training accuracy in 14 of 30 F1 runs. Each variant below changes
ONE component of R3 and keeps everything else, so that the share of failed runs can be compared
with R3 itself:

  R3lr    learning rate 3e-3 instead of 1e-2 (the step schedule scales with it)
  R3wu    linear warm-up of the learning rate over the first 5 epochs (from 1e-3 to 1e-2), then R3's steps
  R3b64   batch 64 instead of 16
  R3      R3 unchanged (rerun: shows how often a failure recurs with the same seeds on the same GPU)
Architecture variant:
  CSOANet-v2-mn1   CSOANet-v2 with its max-norm constraint relaxed from 0.25 to 1.0 (all filters and
                   the classifier rows), trained with R3 unchanged

Everything else is the frozen confirmatory driver (same folds, seeds, gain normalisation, failure rule,
int8 export), through train/explore_rev6.py (confirmatory cache, model saving). In addition, every run
writes a per-epoch log to <out>/epochlogs/<run>.json: mean training loss, gradient norm before the
optimiser step (median and maximum over batches), validation loss and balanced accuracy, learning rate.

Usage (repository root):
  python -m train.diag_r3 --csoanet-root ..\\csoanet2026_v2_deploy --unit F1a --out results\\diag_r3 ^
         --archs CSOANet-v2 --recipes R3lr R3wu R3b64
  python -m train.diag_r3 ... --archs CSOANet-v2-mn1 --recipes R3
  python -m train.diag_r3 ... --archs CSOANet-v2 --recipes R3
Dry run (PhysioNet pilot cache):  add --pilot-dryrun --max-subjects 10 --epochs 2
"""
from __future__ import annotations
import json, math
import numpy as np
import torch
import torch.nn.functional as F
from train import explore_rev6 as E          # recipes R1nc/R1ct/R1ns/R2va, ShallowConvNet-MN, model saving, cache
from train import configurable as C
from train import confirmatory as K

WARMUP_EPOCHS = 5
WARMUP_START = 0.1                            # warm-up starts at 0.1 x lr

# ------------------------------------------------------------------ recipes and architecture variant
C.REGISTERED["R3lr"] = dict(C.REGISTERED["R3"], lr=3e-3)
C.REGISTERED["R3wu"] = dict(C.REGISTERED["R3"], warmup_epochs=WARMUP_EPOCHS)
C.REGISTERED["R3b64"] = dict(C.REGISTERED["R3"], batch=64)
K.RECIPES = list(K.RECIPES) + ["R3lr", "R3wu", "R3b64"]
K.ARCHS = list(K.ARCHS) + ["CSOANet-v2-mn1"]

_build, _constrain = K.build, K.constrain    # already wrapped by explore_rev6


def build(arch, ch, t, within, deps):
    return _build("CSOANet-v2" if arch == "CSOANet-v2-mn1" else arch, ch, t, within, deps)


def constrain(arch, m, deps):
    if arch == "CSOANet-v2-mn1":
        return deps[3].CSOANetV2.max_norm(m, v=1.0)
    return _constrain(arch, m, deps)


K.build, K.constrain = build, constrain


# ------------------------------------------------------------------ training loop with an epoch log
class _Schedule:
    """R3's step schedule, optionally preceded by a linear warm-up; stepped once per epoch."""

    def __init__(self, opt, cfg, epochs):
        self.opt, self.lr, self.ep = opt, cfg["lr"], 0
        self.warm = int(cfg.get("warmup_epochs", 0))
        self.kind = cfg["schedule"]
        self.miles = [int(0.4 * epochs), int(0.8 * epochs)]
        self.T, self.eta = epochs, cfg["lr"] * 0.01
        self._set()

    def factor(self, ep):
        f = 1.0
        if self.kind == "step":
            f = 0.1 ** sum(ep >= m for m in self.miles)
        elif self.kind == "cosine":
            return (self.eta + (self.lr - self.eta) * (1 + math.cos(math.pi * ep / self.T)) / 2) / self.lr
        if ep < self.warm:
            f *= WARMUP_START + (1 - WARMUP_START) * ep / self.warm
        return f

    def _set(self):
        for gr in self.opt.param_groups:
            gr["lr"] = self.lr * self.factor(self.ep)

    def step(self):
        self.ep += 1; self._set()


def train_cfg_logged(model, constrain_fn, cfg, Xtr, Ytr, Xva, Yva, nc, epochs, dev, seed, amp=True, patience=15):
    """configurable.train_cfg, unchanged in what it trains and selects, plus a per-epoch log.
    The only additions are scaler.unscale_ before the step (to read the gradient norm; no clipping)
    and the warm-up option of the schedule."""
    torch.manual_seed(seed); np.random.seed(seed % 2**32)
    model = model.to(dev)
    opt, sch = C.make_optim(cfg, model.parameters(), epochs)
    if cfg.get("warmup_epochs"):
        sch = _Schedule(opt, cfg, epochs)
    any_aug = any(cfg[a] for a in C.AUGS) or cfg["label_smoothing"] > 0
    use_amp = dev.type == "cuda" and amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    by_acc = cfg["select"] == "val_acc_es"
    best_metric = -math.inf if by_acc else math.inf
    best_state, best_info, wait, nonfinite = None, None, 0, False
    yva = Yva.numpy(); log = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Ytr)); losses, gnorms = [], []
        lr_now = opt.param_groups[0]["lr"]
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            if len(idx) < 2:
                continue
            xb, yb = Xtr[idx].to(dev), Ytr[idx].to(dev)
            if any_aug:
                xb, yb = C.augment(xb, yb, nc, cfg)
            else:
                yb = F.one_hot(yb, nc).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = -(yb * F.log_softmax(model(xb).float(), 1)).sum(1).mean()
            if not torch.isfinite(loss):
                nonfinite = True
                break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            scaler.step(opt); scaler.update()
            constrain_fn(model)
            losses.append(float(loss)); gnorms.append(float(gn))
        if nonfinite:
            log.append(dict(epoch=ep + 1, nonfinite=True)); break
        if sch is not None:
            sch.step()
        lg = C.logits_of(model, Xva, dev)
        v_loss = float(F.cross_entropy(lg, Yva))
        v_bacc = C.bacc(yva, lg.argmax(1).numpy(), nc)
        g = np.array([x for x in gnorms if math.isfinite(x)]) if gnorms else np.array([np.nan])
        log.append(dict(epoch=ep + 1, lr=lr_now, train_loss=float(np.mean(losses)) if losses else None,
                        grad_norm_median=float(np.median(g)) if g.size else None,
                        grad_norm_max=float(np.max(g)) if g.size else None,
                        val_loss=v_loss, val_bacc=v_bacc))
        improved = (v_bacc > best_metric) if by_acc else (v_loss < best_metric)
        if improved:
            best_metric, wait = (v_bacc if by_acc else v_loss), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_info = dict(val_bacc=v_bacc, val_loss=v_loss, best_epoch=ep + 1)
        else:
            wait += 1
            if by_acc and wait >= patience:
                break
    _write_log(log)
    if best_state is None:
        return model, dict(val_bacc=float("nan"), val_loss=float("nan"), best_epoch=0, epochs_run=ep + 1,
                           train_bacc=float("nan"), nonfinite=True)
    model.load_state_dict(best_state)
    step = max(1, len(Ytr) // 2000)
    tb = C.bacc(Ytr[::step].numpy(), C.logits_of(model, Xtr[::step], dev).argmax(1).numpy(), nc)
    return model, dict(**best_info, epochs_run=ep + 1, train_bacc=tb, nonfinite=nonfinite)


def _write_log(log):
    name, d = E.STATE.get("name"), E.STATE.get("dir")
    if not (name and d):
        return
    p = d.parent / "epochlogs"; p.mkdir(exist_ok=True)
    f = p / f"{name}.json"
    if f.exists():                                   # registered retry after a non-finite loss: keep both
        f = p / f"{name}_retry.json"
    f.write_text(json.dumps(log))


E._train = train_cfg_logged                          # explore_rev6.train_cfg calls _train, then saves the model

if __name__ == "__main__":
    import sys
    if "--stage" not in sys.argv:
        sys.argv += ["--stage", "recipes"]
    K.main()
