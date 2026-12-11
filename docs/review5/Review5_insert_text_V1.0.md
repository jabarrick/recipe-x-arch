# Text for the [R5] and [FP32] placeholders (manuscript V1.28 -> V1.29)

Source: `analysis/review5_v29.py` -> `docs/review5/review5_v29_V1.0.json`. Post hoc. Intervals as in the manuscript
(wild cluster bootstrap, test inversion, 10 dataset x fold clusters) unless marked t(4).

## Section 4.4, "An independently developed recipe (R5)"

None of the 120 runs under R5 failed (lowest test accuracy of a run 60.5 %). Cell means were 75.6 % for EEGNet,
75.3 % for ShallowConvNet-MN, 76.1 % for MI-BMInet and 70.2 % for CSOANet-v2. Relative to R4, R5 changed EEGNet by
−1.24 points (−2.69, 0.07), MI-BMInet by −0.49 (−1.51, 0.56), ShallowConvNet-MN by −0.10 (−1.12, 0.95) and
CSOANet-v2 by +0.05 (−1.12, 1.22). No architecture's change differed detectably from the mean of the other three;
the largest difference was EEGNet's, −1.06 (−2.81, 0.40; Holm p = 0.67 within the family of four). EEGNet's lead
over CSOANet-v2 was 5.41 points under R5 (3.01, 7.49) against 6.70 under R4, a change of −1.29 (−3.13, 0.49). With
the Bonferroni level of Table 3, each of the other three architectures was ahead of CSOANet-v2 under R5, with
subjects or with training runs as clusters (+5.41, +5.09 and +5.91), and the three were not distinguishable from
one another (all inconclusive; differences −0.82 to +0.31). R5 therefore reproduced the ordering of the corrected
design. It did not show neutrality: two of the eight intervals above reach beyond the 2-point SESOI.

## Section 4.4, R3 paragraph, "[FP32: Full precision ...]"

Mixed precision was not the cause. Trained in full precision on Lee2019-MI, 9 of CSOANet-v2's 15 runs under R3
failed, against 10 with mixed precision and 12 when the mixed-precision runs were repeated; the full-precision
outcome matched that of the registered run with the same fold and seed in only 8 of 15 cases.

## Appendix B (post hoc runs), "[FP32: ...]"

Full-precision checks (Lee2019-MI, registered folds and seeds, no mixed precision): R4 for EEGNet,
ShallowConvNet-MN, MI-BMInet and CSOANet-v2 (60 runs) and R3 for CSOANet-v2 (15 runs). A first full-precision
attempt at R5 was stopped after 15 runs because of its cost (about 100 GPU hours); those runs are kept and not
analysed.

## Appendix D.3, "[FP32: ...]"

Under R4, full precision changed the cell means by −0.15 (EEGNet), −0.13 (ShallowConvNet-MN), +0.44 (MI-BMInet)
and +0.43 points (CSOANet-v2); every t(4) interval over the five folds included zero (the widest −1.44 to 1.16 and
−1.33 to 2.18), and no run failed. EEGNet's lead over CSOANet-v2 was 8.12 points in full precision and 8.70 with
mixed precision (difference −0.58; −2.53, 1.37). Single runs differed by up to 3.9 points of test accuracy between
the two precisions. Under R3, CSOANet-v2's cell mean was 58.2 % in full precision (9 of 15 runs failed, 9 flagged,
1 learned partly), 57.4 % in the registered runs (10 failed, 9 flagged) and 54.5 % in their repetition (12 failed,
11 flagged). The repetition matched the registered outcome in 13 of 15 runs and full precision in 8 of 15.

## Section 5.5 (limitations)

[R5]: R5 was added after the results were known, shortened from 2000 to 100 epochs and run on the two main
datasets only; it is one recipe, and agreement with the corrected design under one further recipe does not show
that an independently developed recipe is neutral.

[FP32]: All confirmatory runs used mixed precision. Full-precision checks covered one dataset, R4 for all four
architectures and R3 for CSOANet-v2; within that range cell means moved by less than 0.5 points and the R3
failures remained, but single runs moved by up to 3.9 points, so run-level outcomes are not reproducible across
precisions.
