#!/usr/bin/env python3
"""Head swap on PhysioNet-MI (sixth internal review; post hoc; S4 row 31).
train/physionet_r1nc.py unchanged, with the two swapped heads of train/headswap.py added as architectures:
EEGNet-GAP and CSOANet-v2-flat, R1 and R1nc, 5 folds x seeds 0, 1 (40 runs). The original heads are the runs in
results/physionet_r1nc. Usage (repository root):
  python -m train.review6b --csoanet-root ..\\csoanet2026_v2_deploy --out results\\review6\\headswap_physionet
"""
import torch.nn as nn
from train import physionet_r1nc as PN
from train import pilot_binary as P
from train import headswap as H

SW = ["EEGNet-GAP", "CSOANet-v2-flat"]
PN.ARCHS = SW
_build, _constrain = PN.build, PN.constrain


def build(arch, ch, t, fs, deps):
    if arch == "EEGNet-GAP":
        m = P.build_model("EEGNet", ch, t, 2, fs, deps); f2 = m.block2[1].out_channels
        m.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(f2, 2))
        nn.init.xavier_uniform_(m.classifier[2].weight); nn.init.zeros_(m.classifier[2].bias)
        return m
    if arch == "CSOANet-v2-flat":
        return H._FlatHead(P.build_model("CSOANet-v2", ch, t, 2, fs, deps), ch, t)
    return _build(arch, ch, t, fs, deps)


def constrain(arch, m, deps):
    return H.constrain(arch, m, deps) if arch in SW else _constrain(arch, m, deps)


PN.build, PN.constrain = build, constrain

if __name__ == "__main__":
    PN.main()
