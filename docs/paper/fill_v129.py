#!/usr/bin/env python3
"""Fill the [R5] and [FP32] placeholders of Manuscript_V1.28.md / Manuscript_JNE_V1.17.docx (numbers from
docs/review5/review5_v29_V1.0.json). Usage: python fill_v129.py <in.md|document.xml> <out> """
import sys
R = [  # (old, new, occurrence index or None for all)
("[FP32: Full precision …]",
 "Mixed precision was not the cause: trained in full precision, 9 of the 15 Lee2019-MI runs failed, though not the same runs as before (Appendix D.3).", 0),
("[R5: results of the 120 runs; cell means; R5 − R4 per architecture and the EEGNet − CSOANet-v2 gap under R5; pairwise categories with clusters; any failures. To be filled when the runs finish.]",
 "None of the 120 runs under R5 failed (lowest test accuracy of a run 60.5 %). Cell means were 75.6 % for EEGNet, 75.3 % for ShallowConvNet-MN, 76.1 % for MI-BMInet and 70.2 % for CSOANet-v2. Relative to R4, R5 changed EEGNet by −1.24 points (−2.69, 0.07), MI-BMInet by −0.49 (−1.51, 0.56), ShallowConvNet-MN by −0.10 (−1.12, 0.95) and CSOANet-v2 by +0.05 (−1.12, 1.22). No architecture's change differed detectably from the mean of the other three; the largest difference was EEGNet's, −1.06 (−2.81, 0.40; Holm p = 0.67 within the family of four). EEGNet's lead over CSOANet-v2 was 5.41 points under R5 (3.01, 7.49) against 6.70 under R4, a change of −1.29 (−3.13, 0.49). At the Bonferroni level of Table 3, each of the other three architectures was ahead of CSOANet-v2 under R5, with subjects or with training runs as clusters (+5.41, +5.09 and +5.91), and the three were not distinguishable from one another (all inconclusive; differences −0.82 to +0.31). R5 thus reproduced the ordering of the corrected design. It did not show neutrality: two of the eight intervals above reach beyond the 2-point SESOI.", None),
(" [FP32: and changed the other cells by …].",
 ". In full-precision checks on Lee2019-MI, cell means under R4 changed by less than 0.5 points and CSOANet-v2 still failed under R3 in 9 of 15 runs, but single runs moved by up to 3.9 points and the failures fell on different runs (Appendix D.3).", None),
(" [R5: and …].",
 ", was shortened from 2,000 to 100 epochs and was run on the two main datasets only; agreement with the corrected design under one further recipe does not show that an independently developed recipe is neutral.", None),
("of all four architectures under R4 [FP32: and CSOANet-v2 under R3]",
 "of the four architectures of the corrected design under R4 (60 runs) and of CSOANet-v2 under R3 (15 runs); a first full-precision attempt at R5 was stopped after 15 runs because of its cost and is not analysed", None),
("[FP32: Under R4, full precision changed the four architectures by … on Lee2019-MI.]",
 "Under R4 on Lee2019-MI, full precision changed the cell means of the corrected design by −0.15 (EEGNet), −0.13 (ShallowConvNet-MN), +0.44 (MI-BMInet) and +0.43 points (CSOANet-v2); every t(4) interval over the five folds included zero (the widest, CSOANet-v2's, −1.33 to 2.18), and no run failed. EEGNet's lead over CSOANet-v2 was 8.12 points in full precision and 8.70 with mixed precision (difference −0.58; −2.53, 1.37). Single runs differed by up to 3.9 points of test accuracy between the two precisions.", None),
("[FP32: Full precision …]",
 "Full precision did not remove it: on Lee2019-MI, 9 of 15 full-precision runs failed (9 flagged; one more learned only partly), with a cell mean of 58.2 % against 57.4 % in the registered runs and 54.5 % in their repetition. The repetition matched the registered outcome in 13 of 15 runs, full precision in only 8 of 15, so which runs collapse is not fixed by fold and seed.", None),
("Diagnostic runs, head swap, occlusion, R5", "Diagnostic runs, head swap, occlusion, R5, full-precision checks (to 8 Dec)", None),
("Manuscript V1.28 — 6 December 2026 (Zenodo DOI reserved; Table A1 checked against OSF, repository and download timestamps; R5 and full-precision check pending: [R5] and [FP32] mark the places)",
 "Manuscript V1.29 — 8 December 2026 (R5 and full-precision checks filled in from analysis/review5_v29.py; Zenodo DOI reserved)", None),
]
src, dst = sys.argv[1], sys.argv[2]; t = open(src, encoding="utf8").read(); xml = src.endswith(".xml")
for old, new, occ in R:
    if xml: old, new = old.replace("'", "’"), new.replace("'", "’")
    n = t.count(old)
    if n == 0:
        print("MISSING:", old[:50]); continue
    t = t.replace(old, new, 1) if occ == 0 else t.replace(old, new)
    print(n, "->", old[:50])
open(dst, "w", encoding="utf8").write(t)
import re; print("left:", re.findall(r"\[(?:FP32|R5)[^\]]{0,40}", t))
