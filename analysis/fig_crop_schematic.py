"""Schematic of R1's random crop and its post hoc variants (manuscript V1.20, Figure 1). No data.

The trace is a synthetic signal; the geometry (4 s window at 250 Hz, 90 % kept, offset) is that of the recipes:
  R1    training: keep 90 % from a random offset, move it to the start, zero-fill the last 10 %; test: uncropped
  R1ns  training: keep the same 90 % in place, zero the samples outside it; test: uncropped
  R1ct  training as R1; validation and test: the same crop at the middle offset
  R1nc  no crop
Usage: python -m analysis.fig_crop_schematic --out figs/fig1_crop_schematic_V0.1.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .figures_section4 import INK, MUTED

FS, T, KEEP = 250, 1000, 0.9


def signal():
    t = np.arange(T) / FS
    rng = np.random.default_rng(3)
    burst = np.exp(-((t - 1.6) / 0.45) ** 2)               # an informative segment, centred at 1.6 s
    return t, 0.25 * np.convolve(rng.standard_normal(T), np.ones(25) / 5, "same") + np.sin(2 * np.pi * 10 * t) * (0.25 + 0.9 * burst), burst


def crop_shift(x, st):
    cl = int(T * KEEP); out = np.zeros_like(x); out[:cl] = x[st:st + cl]; return out


def crop_inplace(x, st):
    cl = int(T * KEEP); out = np.zeros_like(x); out[st:st + cl] = x[st:st + cl]; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); o = ap.parse_args()
    t, x, burst = signal()
    st_rand, st_mid = 100, (T - int(T * KEEP)) // 2           # 0.4 s offset (the largest possible) and the middle offset
    rows = [("Test window (R1, R1ns, R1nc)", x, None, None),
            ("R1, training: kept 90 % moved to the start,\nlast 10 % zero-filled", crop_shift(x, st_rand), (0, int(T * KEEP)), st_rand),
            ("R1ns, training: kept 90 % stays in place,\nthe rest zeroed", crop_inplace(x, st_rand), (st_rand, st_rand + int(T * KEEP)), st_rand),
            ("R1ct, validation and test: the same crop\nat the middle offset", crop_shift(x, st_mid), (0, int(T * KEEP)), st_mid)]
    fig, axs = plt.subplots(len(rows), 1, figsize=(7.0, 5.2), sharex=True)
    peak = t[np.argmax(burst)]
    for ax, (title, y, kept, st) in zip(axs, rows):
        ax.plot(t, y, color=INK, lw=0.7)
        if kept is not None:
            zero = np.ones(T, bool); zero[kept[0]:kept[1]] = False
            for a, b in _runs(zero):
                ax.axvspan(t[a], t[min(b, T - 1)], color="#d9d9d9", lw=0)
                ax.text((t[a] + t[min(b, T - 1)]) / 2, 0.9, "zeros", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=6.5, color=MUTED)
        shift = 0 if (st is None or title.startswith("R1ns")) else st / FS
        ax.axvline(peak - shift, color="#c0392b", lw=0.9, ls="--")
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=2)
        ax.set_yticks([]); ax.set_ylim(-1.9, 1.9)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, labelsize=7)
    axs[-1].set_xlabel("Time after cue (s)", fontsize=7.5, color=INK)
    axs[0].annotate("centre of the informative segment", xy=(peak, 1.75), xytext=(peak + 0.12, 1.75), fontsize=6.5,
                    color="#c0392b", va="center")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(o.out, dpi=300); print("wrote", o.out)


def _runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


if __name__ == "__main__":
    main()
