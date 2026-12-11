#!/usr/bin/env python3
"""Supplementary_JNE_V1.12.md -> V1.13: S9.23 (head swap on PhysioNet-MI; within-subject R1nc) and S4 row 32.
Usage (repository root): python docs/paper/JNE/make_supp_v113.py"""
import json
P = "docs/paper/JNE/"; t = open(P + "Supplementary_JNE_V1.12.md", encoding="utf8").read(); V = json.load(open("docs/review6/review6b_v36_V1.0.json"))
ci = lambda v: f"{v['mean']:+.2f} ({v['lo']:.2f}, {v['hi']:.2f})"
assert "V1.12 (9 December 2026), accompanying manuscript JNE V1.23 (author-year V1.34)" in t
t = t.replace("V1.12 (9 December 2026), accompanying manuscript JNE V1.23 (author-year V1.34). Sections S9.18–S9.22 and S4 rows 29–31", "V1.13 (10 December 2026), accompanying manuscript JNE V1.25 (author-year V1.36). Sections S9.18–S9.23 and S4 rows 29–32")
row = "| 32 | 2026-12-10 | — | train/review6b.py, tools/run_review6b.ps1, analysis/review6b_v36.py (new); results/review6/headswap_physionet, results/review6/within_r1nc | as row 14 | Last runs after the sixth internal review: head swap on PhysioNet-MI (EEGNet-GAP, CSOANet-v2-flat; R1, R1nc; two seeds; 40 runs) and the within-subject evaluation under R1nc for EEGNet and CSOANet-v2 (324 runs). Neither reproduced the cross-subject head-swap result (S9.23). | no | no |\n"
i = t.index("\n", t.index("| 31 | 2026-12-09 |")) + 1; t = t[:i] + row + t[i:]
p, w = V["physionet_headswap"], V["within_r1nc"]; M = ["EEGNet", "EEGNet-GAP", "CSOANet-v2-flat", "CSOANet-v2", "MI-BMInet", "ShallowConvNet-MN"]
s = f"""## S9.23 Head swap on PhysioNet-MI and within-subject evaluation without the crop (V1.36)

Post hoc (S4 row 32; `analysis/review6b_v36.py`). PhysioNet-MI: {p['n_subjects']} subjects, 5 folds × seeds 0 and 1, 160 Hz, 0–4 s; t(4) intervals with folds as clusters; {p['flagged']} of {p['runs']} runs flagged. Original heads are the diagnostic runs of S9.17.

| Model | R1 (%) | R1nc (%) | Crop cost, points (t(4) 95 % CI) |
|---|---:|---:|---|
""" + "".join(f"| {m} | {p['acc R1 | ' + m]:.1f} | {p['acc R1nc | ' + m]:.1f} | " + (ci(p['cost | ' + m]) if p['cost | ' + m]['lo'] == p['cost | ' + m]['lo'] else f"{p['cost | ' + m]['mean']:+.2f} (interval not estimable: no between-fold variance)") + " |\n" for m in M) + """
| Contrast of crop costs | Estimate (t(4) 95 % CI) |
|---|---|
""" + "".join(f"| {k} | {ci(v)} |\n" for k, v in p.items() if isinstance(v, dict) and not k.startswith("cost") and v["lo"] == v["lo"]) + f"""
The swap did not move the crop's cost on PhysioNet-MI; both point estimates are opposite to the prediction, with wide intervals.

**Within subjects** (Lee2019-MI, session 1 → session 2, 500 epochs; {w['n_subjects']} subjects; R1 and R4 from the registered runs, R1nc new, {w['runs_R1nc']} runs, {w['flagged_R1nc']} flagged; intervals over subjects).

| Quantity | EEGNet | CSOANet-v2 |
|---|---|---|
| Cell mean under R1 / R1nc / R4 (%) | {w['acc R1 | EEGNet']:.1f} / {w['acc R1nc | EEGNet']:.1f} / {w['acc R4 | EEGNet']:.1f} | {w['acc R1 | CSOANet-v2']:.1f} / {w['acc R1nc | CSOANet-v2']:.1f} / {w['acc R4 | CSOANet-v2']:.1f} |
| R1nc − R1 | {ci(w['cost (R1nc - R1) | EEGNet'])} | {ci(w['cost (R1nc - R1) | CSOANet-v2'])} |
| R1nc − R4 | {ci(w['R1nc - R4 | EEGNet'])} | {ci(w['R1nc - R4 | CSOANet-v2'])} |

Gap effect (EEGNet − CSOANet-v2, R1nc minus R1): {ci(w['gap effect: EEGNet - CSOANet-v2 (R1nc - R1)'])}; the cross-subject estimate is +4.78. EEGNet − CSOANet-v2 under R1nc: {ci(w['lead EEGNet - CSOANet-v2 | R1nc'])}.

"""
i = t.index("# S10 Tables moved from the main text"); t = t[:i] + s + t[i:]
open(P + "Supplementary_JNE_V1.13.md", "w", encoding="utf8").write(t); print("written")
