#!/usr/bin/env python3
"""Supplementary_JNE_V1.15.md -> V1.16: S9.25 (occlusion with one recipe, R1nc, on the registered folds; correction of the
earlier occlusion for Lee2019-MI and Cho2017) and S4 row 34. Usage (repository root): python docs/paper/JNE/make_supp_v116.py"""
import json
P = "docs/paper/JNE/"; t = open(P + "Supplementary_JNE_V1.15.md", encoding="utf8").read(); V = json.load(open("docs/review8/review8_v40_V1.0.json"))
def rep(o, n):
    global t
    assert t.count(o) == 1, o[:60]; t = t.replace(o, n)
rep("V1.15 (11 December 2026), accompanying manuscript JNE V1.28 (author-year V1.39). Sections S9.18–S9.24 and S4 rows 29–33",
    "V1.16 (11 December 2026), accompanying manuscript JNE V1.29 (author-year V1.40). Sections S9.18–S9.25 and S4 rows 29–34")
row = ("| 34 | 2026-12-11 | — | train/occlusion_r1nc.py, tools/run_review8.ps1, analysis/review8_v40.py (new); results/review8 | as row 14 | Occlusion repeated with one recipe (R1nc) for every dataset: "
       "EEGNet, MI-BMInet and CSOANet-v2 retrained under R1nc on Lee2019-MI and Cho2017 with the registered folds and seeds and the models kept (90 runs, none flagged). **Correction:** train/occlusion.py (row 29) took the folds of "
       "Lee2019-MI and Cho2017 from a function that another module had replaced by the 10-fold split of the independent test, so the models of these two datasets, trained on 5 folds, were scored partly on subjects they had been trained or "
       "validated on. The occlusion values for Lee2019-MI and Cho2017 in manuscript V1.24–V1.39 and in S9.18 and S9.24 of earlier versions of this supplement were affected; those for Dreyer2023 and PhysioNet-MI were not, and no other analysis "
       "uses that script. The new script uses the registered split and checks each model's accuracy on the intact window against the accuracy recorded at training (largest difference 0.05 points over 160 models). A first run of the new script "
       "(results/review8/occlusion_r1nc) still had the error and is kept but not used; results/review8/occlusion_r1nc_v2 is the corrected run. S9.25. | no | no |\n")
i = t.index("\n", t.index("| 33 | 2026-12-11 |")) + 1; t = t[:i] + row + t[i:]
rep("Occlusion of 0.5-s segments and of scalp regions on retained models is in `results/occlusion/occlusion_long.csv` and main-text Figure 5a; the models occluded were trained under R4 (Dreyer2023), R2va and R4 (Lee2019-MI, Cho2017) and R1nc (PhysioNet-MI), so differences between datasets are confounded with the recipe.",
    "Occlusion of 0.5-s segments and of scalp regions is reported in S9.25, for models trained under R1nc in every dataset (main-text Figure 5a). The first occlusion (`results/occlusion/occlusion_long.csv`; models trained under R4 in Dreyer2023, R2va and R4 in Lee2019-MI and Cho2017, R1nc in PhysioNet-MI) is superseded: its values for Lee2019-MI and Cho2017 were computed on a wrong split (S4 row 34).")
rep("Occlusion of scalp regions on retained models (mean drop in balanced accuracy over the four corrected architectures, points): Dreyer2023, parietal 16.9, central/temporal 6.3, centro-parietal 4.7, fronto-central 3.0, frontal 2.0; Lee2019-MI, central/temporal 13.9, centro-parietal 9.1, fronto-central 7.7, parietal 7.3; Cho2017, central/temporal 11.4, fronto-central 7.1, centro-parietal 6.2, frontal 5.7.",
    "Occlusion of scalp regions is in S9.25 (the values given here in earlier versions are superseded; S4 row 34).")
A = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]; DS = ["Dreyer2023", "Lee2019-MI", "Cho2017", "PhysioNet-MI"]
s = ("## S9.25 Occlusion with one recipe (R1nc) (V1.40)\n\nPost hoc (S4 row 34; `train/occlusion_r1nc.py`, `analysis/review8_v40.py`; `results/review8/occlusion_r1nc_v2/occlusion_long.csv`). Every model was trained under R1nc: "
     "the retained models of Dreyer2023 (split 0, seed 0; 10 per architecture) and PhysioNet-MI (two seeds; 10 per architecture), the retained ShallowConvNet-MN models of Lee2019-MI and Cho2017, and EEGNet, MI-BMInet and CSOANet-v2 retrained on "
     "these two datasets (15 per architecture and dataset). Each model is scored on the test subjects of its own fold, intact and with one part of the input set to zero.\n\n"
     "**Retrained models** (cell means, %; in brackets the R1nc cell of the follow-up runs, whose models were not kept): ")
s += "; ".join(f"{n}, " + ", ".join(f"{a} {V['retrained_R1nc'][u]['cell_mean'][a]:.1f} ({V['retrained_R1nc'][u]['cell_mean_follow_up'][a]:.1f})" for a in ("EEGNet", "MI-BMInet", "CSOANet-v2")) for u, n in (("F1a", "Lee2019-MI"), ("F1b", "Cho2017"))) + ". No run was flagged or retried.\n\n"
s += "**Drop in balanced accuracy when one 0.5-s segment is set to zero** (points; mean over models; columns: segment start, s).\n\n"
segs = [str(x / 2) for x in range(10)]
s += "| Dataset | Architecture | Intact, % | " + " | ".join(segs) + " |\n|---|---|---|" + "---|" * len(segs) + "\n"
for d in DS:
    for a in A:
        r = V["time_drop"][f"{d}|{a}"]; s += f"| {d} | {a} | {V['intact_bacc'][d][a]:.1f} | " + " | ".join(f"{r[k]:.1f}" if k in r else "" for k in segs) + " |\n"
    r = V["time_drop_mean_over_architectures"][d]; s += f"| {d} | mean | | " + " | ".join(f"{r[k]:.1f}" if k in r else "" for k in segs) + " |\n"
regs = ["prefrontal", "frontal", "fronto-central", "central/temporal", "centro-parietal", "parietal", "parieto-occipital/occipital"]
s += "\n**Drop when one scalp region is set to zero** (points; channel names were not available for PhysioNet-MI; Dreyer2023 has no prefrontal or occipital channels).\n\n| Dataset | Architecture | " + " | ".join(regs) + " |\n|---|---|" + "---|" * len(regs) + "\n"
for d in DS[:3]:
    for a in A:
        r = V["region_drop"][f"{d}|{a}"]; s += f"| {d} | {a} | " + " | ".join(f"{r[k]:.1f}" if k in r else "" for k in regs) + " |\n"
    r = V["region_drop_mean_over_architectures"][d]; s += f"| {d} | mean | " + " | ".join(f"{r[k]:.1f}" if k in r else "" for k in regs) + " |\n"
s += "\n"
i = t.index("# S10 Tables moved from the main text"); t = t[:i] + s + t[i:]; open(P + "Supplementary_JNE_V1.16.md", "w", encoding="utf8").write(t); print("written")
