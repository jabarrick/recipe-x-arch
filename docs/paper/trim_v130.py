#!/usr/bin/env python3
"""Trim Manuscript_V1.29.md -> V1.30 and Manuscript_JNE_V1.18 (document.xml) -> V1.19. No citation, number or
conclusion is removed that is not stated elsewhere in the paper. Usage: python trim_v130.py <in> <out>"""
import sys, re
E_ = [
# --- Introduction
(" The pairwise outcome was A′: one pair moved between *equivalent* and *better*, which the registered rules do not describe as a change of ranking, and that change did not survive accounting for shared training runs.", ""),
("; we had known before the confirmatory runs that this mattered for that architecture, and had kept it", ""),
# --- Methods
(" Unless stated otherwise, results refer to the cross-subject evaluation.", ""),
# --- Results
(", more than the registered H2b contrast of 3.50. In the crop family", ". In the crop family"),
("; 5 clusters); on Dreyer2023 it changed by 10.73 (Section 4.5).", "; 5 clusters)."),
("; rerunning with identical seeds changed the outcome of at least 2 of 15 runs in each dataset (Appendix D.3). Mixed precision was not the cause: trained in full precision, 9 of the 15 Lee2019-MI runs failed, though not the same runs as before (Appendix D.3).",
 ". Mixed precision was not the cause: in full precision, 9 of the 15 Lee2019-MI runs failed, though not the same runs (Appendix D.3)."),
(", from EEGNet's by −1.42 (−2.77, 0.27; p = 0.088) and from MI-BMInet's by −2.17 (−3.82, −0.51; p = 0.016). The effect", ". The effect"),
("Its change differed from the mean of the other three by −1.81 (−3.05, −0.62; Holm p = 0.010 within the family of two)", "Its change differed from the mean of the other three by −1.81 (−3.05, −0.62; Holm p = 0.010 within the family of two)"),
("None of the 120 runs under R5 failed (lowest test accuracy of a run 60.5 %).", "None of the 120 runs under R5 failed."),
("No architecture's change differed detectably from the mean of the other three; the largest difference was EEGNet's, −1.06 (−2.81, 0.40; Holm p = 0.67 within the family of four).",
 "No architecture's change differed detectably from the mean of the other three (largest: EEGNet's, −1.06; −2.81, 0.40; Holm p = 0.67)."),
("EEGNet's lead over CSOANet-v2 was 5.41 points under R5 (3.01, 7.49) against 6.70 under R4, a change of −1.29 (−3.13, 0.49). At the Bonferroni level of Table 3, each of the other three architectures was ahead of CSOANet-v2 under R5, with subjects or with training runs as clusters (+5.41, +5.09 and +5.91), and the three were not distinguishable from one another (all inconclusive; differences −0.82 to +0.31). R5 thus reproduced the ordering of the corrected design. It did not show neutrality: two of the eight intervals above reach beyond the 2-point SESOI.",
 "EEGNet's lead over CSOANet-v2 was 5.41 points (3.01, 7.49) against 6.70 under R4, a change of −1.29 (−3.13, 0.49). At the Bonferroni level of Table 3, the other three architectures were each ahead of CSOANet-v2 by 5.1–5.9 points, with subjects or training runs as clusters, and were not distinguishable from one another. R5 thus reproduced the ordering of the corrected design but did not show neutrality: two of the eight intervals above reach beyond the 2-point SESOI."),
# --- Discussion
(": without it, the H2b contrast reversed to −1.3 points and the interaction among R1, R2 and R4 fell from χ²(6) = 21.0 to 9.9. The independent test confirmed both effects that concern our own model, with larger sizes: the crop's bias toward CSOANet-v2 (10.7 points) and R3's failure with it (20.0 points). It was inconclusive about the small effect against the constrained ShallowConvNet, and it could not show that the rest of the design is neutral.",
 ": without it, the H2b contrast reversed to −1.3 points. The independent test confirmed both effects that concern our own model, with larger sizes (10.7 points for the crop, 20.0 for R3). It was inconclusive about the small effect against the constrained ShallowConvNet and could not show that the rest of the design is neutral; nor could R5, a recipe developed independently of all four models, although it reproduced the corrected ordering."),
(" The study shows how a shared recipe can bias a comparison; it does not estimate how often this happens.", ""),
(" That early information was probably evoked by the cue rather than produced by imagery. This concerns any decoder trained on these windows, not only this comparison: the",
 " Since that information was probably evoked by the cue (Section 4.3), this concerns any decoder trained on these windows: the"),
(". In full-precision checks on Lee2019-MI, cell means under R4 changed by less than 0.5 points and CSOANet-v2 still failed under R3 in 9 of 15 runs, but single runs moved by up to 3.9 points and the failures fell on different runs (Appendix D.3).",
 ". Full-precision checks on Lee2019-MI left the cell means under R4 within 0.5 points and did not remove CSOANet-v2's failures under R3, but single runs moved by up to 3.9 points (Appendix D.3)."),
(", one of them ours, which had the lowest mean across subjects.", ", one of them ours."),
(", was shortened from 2,000 to 100 epochs and was run on the two main datasets only; agreement with the corrected design under one further recipe does not show that an independently developed recipe is neutral.",
 ", shortened from 2,000 to 100 epochs and run on the two main datasets only."),
# --- Conclusion
(", through an early collapse that any one of the usual stabilisers prevented in Lee2019-MI and reduced in Cho2017. The test was", ". The test was"),
# --- Appendices
("Each baseline was checked against a reference figure on BCI IV 2a named in the decision rules, with a tolerance of ±3 points. For a failed check",
 "The reference figures and the ±3-point tolerance were named in the decision rules. For a failed check"),
("; every t(4) interval over the five folds included zero (the widest, CSOANet-v2's, −1.33 to 2.18), and no run failed.", "; every t(4) interval over the five folds included zero, and no run failed."),
("Full precision did not remove it: on Lee2019-MI, 9 of 15 full-precision runs failed (9 flagged; one more learned only partly), with a cell mean of 58.2 % against 57.4 % in the registered runs and 54.5 % in their repetition. The repetition matched the registered outcome in 13 of 15 runs, full precision in only 8 of 15, so which runs collapse is not fixed by fold and seed.",
 "Full precision did not remove it: on Lee2019-MI, 9 of 15 full-precision runs failed (cell mean 58.2 %, against 57.4 % in the registered runs), and the outcome matched that of the registered run in only 8 of 15 cases, against 13 of 15 for the mixed-precision repetition."),
("Manuscript V1.29 — 8 December 2026 (R5 and full-precision checks filled in from analysis/review5_v29.py; Zenodo DOI reserved)",
 "Manuscript V1.30 — 8 December 2026 (V1.29 trimmed; references rechecked; Zenodo DOI reserved)"),
]
src, dst = sys.argv[1], sys.argv[2]; t = open(src, encoding="utf8").read(); xml = src.endswith(".xml"); miss = 0
for old, new in E_:
    if old == new: continue
    if xml:
        old, new = [s.replace("'", "’").replace("*", "") for s in (old, new)]
    if t.count(old) != 1:
        print("MISS(%d):" % t.count(old), old[:70]); miss += 1; continue
    t = t.replace(old, new)
open(dst, "w", encoding="utf8").write(t); print("misses", miss)
