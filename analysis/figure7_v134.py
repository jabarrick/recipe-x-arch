#!/usr/bin/env python3
"""Figure 7 of manuscript V1.34: independent test (Dreyer2023), estimates of Table 6 with 95 % CIs and the three splits.
Values are those of docs/independent/independent_results.json (frozen analysis). Usage: python figure7_v134.py out.png"""
import sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans", "savefig.dpi": 300})
D = [("HA: gap EEGNet − CSOANet-v2,\nR1nc minus R1 (predicted > 0)", 10.73, 7.28, 14.18, [10.86, 9.85, 11.48], "#333333"),
     ("HB: ShallowConvNet-MN (R1nc − R4)\nminus others (predicted < 0)", -0.80, -2.15, 0.54, [-0.49, -1.07, -0.84], "#333333"),
     ("HC: CSOANet-v2 (R3 − R4)\nminus others (predicted < 0)", -20.01, -26.07, -13.96, [-20.68, -18.03, -21.34], "#333333"),
     ("R1nc − R1, EEGNet", 14.61, 11.74, 17.48, [15.23, 13.72, 14.89], "#2a6fdb"), ("R1nc − R1, ShallowConvNet-MN", 6.41, 4.21, 8.61, [6.61, 6.94, 5.67], "#ee6a3a"),
     ("R1nc − R1, MI-BMInet", 7.13, 5.60, 8.66, [6.71, 7.26, 7.42], "#1fb07a"), ("R1nc − R1, CSOANet-v2", 3.88, 1.59, 6.17, [4.37, 3.88, 3.41], "#f0a30a"),
     ("R3 − R4, CSOANet-v2", -19.04, -25.31, -12.78, [-19.54, -17.22, -20.37], "#f0a30a")]
fig, ax = plt.subplots(figsize=(15 / 2.54, 3.3)); fig.subplots_adjust(left=.4, right=.98, top=.97, bottom=.14)
for i, (lab, m, lo, hi, sp, c) in enumerate(D):
    y = len(D) - 1 - i - (0 if i < 3 else .4)
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color=c, marker="D", ms=5, lw=1.4, capsize=3, zorder=3)
    ax.scatter(sp, [y - .28] * 3, s=14, facecolors="white", edgecolors=c, lw=.9, zorder=2); ax.text(-.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center")
ax.axvline(0, color=".4", lw=.8); ax.axvspan(-2, 2, color=".9", zorder=0); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("percentage points of balanced accuracy"); ax.set_ylim(-1, len(D) - .4)
fig.savefig(sys.argv[1])
