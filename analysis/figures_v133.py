#!/usr/bin/env python3
"""Figures 5, 6 and D1 of manuscript V1.33 at journal size (15 cm wide, text >= 8 pt), one palette for all figures.
Input: docs/review6/figdata_v33_V1.0.json. Usage: python figures_v133.py figdata.json outdir"""
import json, sys
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
F = json.load(open(sys.argv[1])); out = sys.argv[2]
COL = {"EEGNet": "#2a6fdb", "ShallowConvNet-MN": "#ee6a3a", "ShallowConvNet": "#ee6a3a", "MI-BMInet": "#1fb07a", "CSOANet-v2": "#f0a30a",
       "EEGNet-GAP": "#2a6fdb", "CSOANet-v2-flat": "#f0a30a"}
MK = {"EEGNet": "o", "ShallowConvNet-MN": "s", "ShallowConvNet": "s", "MI-BMInet": "^", "CSOANet-v2": "D"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "font.family": "DejaVu Sans",
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8, "savefig.dpi": 300})
W = 15 / 2.54

# ---------------- Figure 5: occlusion (a), head swap in the main data and in Dreyer2023 (b)
fig = plt.figure(figsize=(W, 5.4)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=.75, wspace=.35, left=.105, right=.99, top=.9, bottom=.12)
for i, ds in enumerate(["Dreyer2023", "Lee2019-MI", "Cho2017", "PhysioNet-MI"]):
    ax = fig.add_subplot(gs[0, i])
    for a in ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]:
        o = F["occlusion"].get(f"{ds}|{a}")
        if not o: continue
        x, m, h = map(np.array, (o["x"], o["m"], o["h"]))
        ax.fill_between(x, m - h, m + h, color=COL[a], alpha=.18, lw=0); ax.plot(x, m, color=COL[a], marker=MK[a], ms=3, lw=1.1, label=a)
    ax.axhline(0, color=".4", lw=.6); ax.set_ylim(-2, 25); ax.set_title(ds); ax.set_xlabel("segment centre (s)")
    if i == 0: ax.set_ylabel("drop in balanced\naccuracy (points)")
    if i == 0: h_, l_ = ax.get_legend_handles_labels()
fig.legend(h_, l_, ncol=4, loc="upper center", bbox_to_anchor=(.56, 1.0), frameon=False, columnspacing=1.2, handlelength=1.6)
fig.text(.01, .975, "(a)", fontsize=9, fontweight="bold")
order = [("EEGNet", "EEGNet\nflatten\n(original)", 1), ("EEGNet-GAP", "EEGNet\nglobal avg.\n(swapped)", .45), ("CSOANet-v2-flat", "CSOANet-v2\nflatten\n(swapped)", 1), ("CSOANet-v2", "CSOANet-v2\nglobal avg.\n(original)", .45)]
for j, (key, ttl) in enumerate([("cost_main", "Lee2019-MI and Cho2017"), ("cost_dreyer", "Dreyer2023")]):
    ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
    for k, (m, lab, al) in enumerate(order):
        c = F[key][f"{m}|0"]; ax.bar(k, c["mean"], .62, color=COL[m], alpha=al, edgecolor=".15", lw=.6)
        ax.errorbar(k, c["mean"], yerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], color=".1", capsize=2.5, lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(["flatten", "global avg.*", "flatten*", "global avg."]); ax.axhline(0, color=".4", lw=.6); ax.set_title(ttl)
    ax.text(.5, -.22, "EEGNet", transform=ax.get_xaxis_transform(), ha="center"); ax.text(2.5, -.22, "CSOANet-v2", transform=ax.get_xaxis_transform(), ha="center")
    ax.set_ylim(-1, 18.5)
    if j == 0: ax.set_ylabel("cost of the crop,\nR1nc − R1 (points)")
fig.text(.01, .475, "(b)", fontsize=9, fontweight="bold")
fig.savefig(f"{out}/fig5_mechanism_JNE_V1.1.png"); plt.close(fig)

# ---------------- Figure 6: crop cost against window start (a), decoding from EEG, EOG and EMG channels (b)
fig, axs = plt.subplots(1, 3, figsize=(W, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=.42, left=.1, right=.99, top=.74, bottom=.2))
for j, (key, ttl, models) in enumerate([("cost_main", "Lee2019-MI and Cho2017", ["EEGNet", "CSOANet-v2-flat", "EEGNet-GAP", "CSOANet-v2"]), ("cost_dreyer", "Dreyer2023", ["EEGNet", "CSOANet-v2"])]):
    ax = axs[j]
    for q, m in enumerate(models):
        xs = [0, .5, 1.]; c = [F[key][f"{m}|{t:g}"] for t in xs]; mu = np.array([v["mean"] for v in c])
        lo = mu - np.array([v["lo"] for v in c]); hi = np.array([v["hi"] for v in c]) - mu; flat = m in ("EEGNet", "CSOANet-v2-flat")
        ax.errorbar(np.array(xs) + (q - 1.5) * .03, mu, yerr=[lo, hi], color=COL[m], marker="o" if flat else "s", mfc=COL[m] if flat else "white", ms=4,
                    lw=1.1, ls="-" if flat else "--", capsize=2, label=m.replace("-GAP", " (global avg.)").replace("-flat", " (flatten)"))
    ax.axhline(0, color=".4", lw=.6); ax.set_xticks([0, .5, 1]); ax.set_xlabel("window start after the cue (s)"); ax.set_title(ttl)
    if j == 0:
        ax.set_ylabel("cost of the crop,\nR1nc − R1 (points)"); hh, ll = ax.get_legend_handles_labels()
        fig.legend(hh, ll, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(.09, 1.0), handlelength=2.4, columnspacing=1.2)
ax = axs[2]; x = np.arange(10) * .5 + .25
for ch, c, mk in [("EEG", "#333333", "o"), ("EOG", "#b04fc0", "s"), ("EMG", "#8a8a8a", "^")]:
    v = [F["eog"][f"{ch} | {k * .5:g}-{k * .5 + .5:g} s"] for k in range(10)]; mu = np.array([q["bacc"] for q in v])
    ax.errorbar(x, mu, yerr=[mu - np.array([q["lo"] for q in v]), np.array([q["hi"] for q in v]) - mu], color=c, marker=mk, ms=3.5, lw=1.1, capsize=2, label=f"{ch} ({ {'EEG': 27, 'EOG': 3, 'EMG': 2}[ch] } ch.)".replace("( ", "(").replace(" )", ")"))
ax.axhline(50, color=".4", lw=.6, ls=":"); ax.set_xlabel("segment centre (s)"); ax.set_ylabel("balanced accuracy (%)"); ax.set_title("Dreyer2023, linear classifier"); ax.legend(frameon=False, fontsize=8, loc="upper right", borderaxespad=0)
for a_, t in zip(axs[[0, 2]], ["(a)", "(b)"]): a_.text(-.33, 1.08, t, transform=a_.transAxes, fontsize=9, fontweight="bold")
fig.savefig(f"{out}/fig6_window_eog_JNE_V1.0.png"); plt.close(fig)

# ---------------- Figure D1: crop variants
fig, ax = plt.subplots(figsize=(W * .8, 2.75)); fig.subplots_adjust(left=.14, right=.99, top=.97, bottom=.2)
for q, a in enumerate(["EEGNet", "ShallowConvNet", "MI-BMInet", "CSOANet-v2"]):
    for i, r in enumerate(["R1ct", "R1ns", "R1nc"]):
        c = F["variants"][f"{a}|{r}"]
        ax.errorbar(i + (q - 1.5) * .17, c["mean"], yerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], color=COL[a], marker=MK[a], ms=5, lw=1.4, capsize=2.5, label=a if i == 0 else None)
ax.axhline(0, color=".4", lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(["R1ct − R1\n(crop at test too)", "R1ns − R1\n(crop, no shift)", "R1nc − R1\n(no crop)"])
ax.set_ylabel("change from R1 (points)"); ax.legend(frameon=False, loc="upper left"); ax.yaxis.grid(True, color=".9", lw=.6); ax.set_axisbelow(True)
fig.savefig(f"{out}/figD1_crop_variants_JNE_V1.1.png"); plt.close(fig)
