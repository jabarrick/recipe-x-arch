#!/usr/bin/env python3
"""Seventh internal review (post hoc): EEGNet on the EOG channels and on the EEG with the EOG regressed out
(Dreyer2023); windows of equal length that differ in content; 8-32 Hz band. Intervals as in review5_v29.
Usage (repository root): python -m analysis.review7_v38 --out docs/review7"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from .review5_v29 import wild_inv
warnings.filterwarnings("ignore")
R = "results"; W = lambda x, cl: {k: v for k, v in wild_inv(np.asarray(x, float), cl).items() if k in ("mean", "lo", "hi", "p")}


def piv(paths, extra=None):
    f = pd.concat([pd.read_csv(p) for p in paths]); f["tmin"] = f.get("tmin", 0.0); f["tmin"] = f.tmin.fillna(0.0).round(2)
    g = f.groupby(["subject", "dataset", "fold", "architecture", "recipe", "tmin"]).bacc_f32.mean().reset_index(name="y"); g["cluster"] = g.dataset + ":" + g.fold.astype(str); return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); o = ap.parse_args(); os.makedirs(o.out, exist_ok=True); V = {}
    ref = piv([f"{R}/independent/split0/IND_long.csv"]); ref = ref[ref.architecture == "EEGNet"]
    # ---- E
    E = {}
    for tag, path in (("EOG channels only", f"{R}/review6/eog_cnn/IND_long.csv"), ("EEG with EOG regressed out", f"{R}/review6/eeg_minus_eog/IND_long.csv")):
        g = piv([path]); Y = g.pivot_table(index="subject", columns="recipe", values="y"); cl = g.drop_duplicates("subject").set_index("subject").cluster.reindex(Y.index).to_numpy()
        Y0 = ref.pivot_table(index="subject", columns="recipe", values="y").reindex(Y.index); e = {"n_subjects": int(len(Y))}
        for r in Y.columns:
            c = W(Y[r] - 50, cl); e[f"accuracy {r}"] = dict(mean=round(float(Y[r].mean()), 2), lo=round(50 + c["lo"], 2), hi=round(50 + c["hi"], 2), p_vs_chance=c["p"])
            e[f"{r}: minus EEGNet on the EEG"] = W(Y[r] - Y0[r], cl)
        if "R1" in Y and "R1nc" in Y:
            e["crop cost (R1nc - R1)"] = W(Y["R1nc"] - Y["R1"], cl); e["crop cost, original EEG"] = W(Y0["R1nc"] - Y0["R1"], cl)
        E[tag] = e
    V["eog"] = E
    # ---- L
    L = {}
    for tag, paths in (("Lee2019-MI + Cho2017", [f"{R}/review6/window_len/F1a_long.csv", f"{R}/review6/window_len/F1b_long.csv"]), ("Dreyer2023", [f"{R}/review6/window_len/IND_long.csv"])):
        g = piv(paths); Y = g.pivot_table(index="subject", columns=["architecture", "recipe", "tmin"], values="y"); cl = g.drop_duplicates("subject").set_index("subject").cluster.reindex(Y.index).to_numpy()
        cost = lambda a, t: Y[(a, "R1nc", t)] - Y[(a, "R1", t)]; b = {"n_subjects": int(len(Y))}
        for t in (0.0, 1.0):
            for a in ("EEGNet", "CSOANet-v2"):
                b[f"start {t:g} s | acc R1nc {a}"] = round(float(Y[(a, "R1nc", t)].mean()), 2); b[f"start {t:g} s | cost {a}"] = W(cost(a, t), cl)
            b[f"start {t:g} s | gap effect"] = W(cost("EEGNet", t) - cost("CSOANet-v2", t), cl)
        for a in ("EEGNet", "CSOANet-v2"):
            b[f"cost {a}: start 1 s minus start 0"] = W(cost(a, 1.0) - cost(a, 0.0), cl); b[f"acc R1nc {a}: start 1 s minus start 0"] = W(Y[(a, "R1nc", 1.0)] - Y[(a, "R1nc", 0.0)], cl)
        b["gap effect: start 1 s minus start 0"] = W((cost("EEGNet", 1.0) - cost("CSOANet-v2", 1.0)) - (cost("EEGNet", 0.0) - cost("CSOANet-v2", 0.0)), cl); L[tag] = b
    V["equal_length"] = L
    # ---- N (whatever is complete)
    N = {}
    for tag, new, old in (("Dreyer2023", [f"{R}/review6/band_8_32/IND_long.csv"], [f"{R}/independent/split0/IND_long.csv"]),
                          ("Lee2019-MI + Cho2017", [f"{R}/review6/band_8_32/{u}_long.csv" for u in ("F1a", "F1b")], [f"{R}/{d}/{u}_long.csv" for u in ("F1a", "F1b") for d in ("confirmatory", "exploratory_r1nocrop")])):
        new = [p for p in new if os.path.exists(p)]
        if not new: continue
        f = pd.concat([pd.read_csv(p) for p in new]); runs = f.groupby(["dataset", "fold", "architecture", "recipe", "seed"]).ngroups
        full = f.groupby(["dataset", "fold"]).apply(lambda d: d.groupby(["architecture", "recipe", "seed"]).ngroups); nseed = f.seed.nunique(); ok = full[full == 4 * nseed].index
        g = piv(new); g = g[g.set_index(["dataset", "fold"]).index.isin(ok)]; g0 = piv(old); g0 = g0[g0.architecture.isin(["EEGNet", "CSOANet-v2"]) & g0.recipe.isin(["R1", "R1nc"])]
        Y = g.pivot_table(index="subject", columns=["architecture", "recipe"], values="y"); Y0 = g0.pivot_table(index="subject", columns=["architecture", "recipe"], values="y").reindex(Y.index)
        cl = g.drop_duplicates("subject").set_index("subject").cluster.reindex(Y.index).to_numpy(); b = {"runs": int(runs), "complete_folds": int(len(ok)), "n_subjects": int(len(Y))}
        for nm, T in (("8-32 Hz", Y), ("1-40 Hz, same subjects", Y0)):
            for a in ("EEGNet", "CSOANet-v2"):
                b[f"{nm} | acc R1nc {a}"] = round(float(T[(a, "R1nc")].mean()), 2); b[f"{nm} | cost {a}"] = W(T[(a, "R1nc")] - T[(a, "R1")], cl)
            b[f"{nm} | gap effect"] = W((T[("EEGNet", "R1nc")] - T[("EEGNet", "R1")]) - (T[("CSOANet-v2", "R1nc")] - T[("CSOANet-v2", "R1")]), cl)
        for a in ("EEGNet", "CSOANet-v2"): b[f"acc R1nc {a}: 8-32 minus 1-40"] = W(Y[(a, "R1nc")] - Y0[(a, "R1nc")], cl)
        N[tag] = b
    V["band_8_32"] = N
    json.dump(V, open(f"{o.out}/review7_v38_V1.0.json", "w"), indent=1, default=float)
    for k, v in V.items():
        for t, b in v.items():
            print(k, "|", t); [print("   ", a, x) for a, x in b.items()]


if __name__ == "__main__":
    main()
