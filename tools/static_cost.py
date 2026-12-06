#!/usr/bin/env python3
"""Supplementary S5 and Table S10.1: static cost of the four architectures per dataset input shape.

Theoretical quantities only, read off the exported ONNX graph of the deployed form (tp.deploy_form:
BN folded; each architecture in the form it was trained and quantised in, EEGNet temporal-first) by the
CSOANet2026 repository's profiler (deploy/profile_model.py, V1.1 or later: tensor sizes from a run of the
graph; V1.0 undercounted MI-BMInet, see S5 and S4 row 28). The lower-cost equivalent export forms of EEGNet
and ShallowConvNet listed in S5 are computed in the Study C3 code (c3_phase1/c3_forms_V1_0.py), not here:
  params      weights stored in the graph after BN folding
  flash_kB    the same weights as int8 (biases as int32)
  MMACs       multiply-accumulates of Conv / Gemm plus element-wise tensor products
  peak_kB     largest set of activations alive at once, int8, liveness over the graph
  stream_kB   the same without the raw input window
No runtime, latency or energy is measured. Models are untrained; costs do not depend
on the weights or on the recipe.

Usage (repository root, same environment as the confirmatory runs):
  python -m tools.static_cost --csoanet-root ..\\csoanet2026_v2_deploy --out docs\\static_cost_V1.2.csv
(V1.0 and V1.1 were made with profiler V1.0 and are kept as records; V1.2 is the corrected table.)
"""
from __future__ import annotations
import argparse
import pandas as pd
import torch
from train.pilot_binary import ARCHS, load_deploy
from train.confirmatory import build

SHAPES = {"Lee2019_MI (F1a, F2)": (62, 1000), "Cho2017 (F1b)": (64, 750)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csoanet-root", required=True)
    ap.add_argument("--out", default="docs/static_cost_V1.2.csv")
    a = ap.parse_args()
    deps = load_deploy(a.csoanet_root)
    tp = deps[0]
    from deploy import profile_model as PM                # importable once load_deploy set sys.path
    if not hasattr(PM, "runtime_sizes"):
        raise SystemExit("deploy/profile_model.py is V1.0 (undercounts MI-BMInet); update it to V1.1 first")
    profile_model = PM.profile_model
    rows = []
    for ds, (ch, t) in SHAPES.items():
        for arch in ARCHS:
            torch.manual_seed(0)
            m = build(arch, ch, t, False, deps).cpu().eval()
            p_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
            prof = profile_model(tp.deploy_form(m), torch.zeros(1, 1, ch, t))
            rows.append(dict(dataset=ds, architecture=arch, channels=ch, samples=t,
                             params_train=p_train, params_deployed=int(prof["params"]),
                             flash_kB=round(prof["flash_bytes"] / 1024, 1),
                             MMACs=round(prof["macs"] / 1e6, 3),
                             peak_kB=round(prof["peak_ram_bytes"] / 1024, 1),
                             stream_kB=round(prof["peak_ram_stream_bytes"] / 1024, 1),
                             peak_at=prof["peak_at"]))
            print({k: v for k, v in rows[-1].items() if k != "peak_at"})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
