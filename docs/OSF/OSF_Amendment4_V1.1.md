---
title: "OSF 8st47 — Amendment 4: revised design of the independent test, before any download"
subtitle: "V1.1 (posted version), 28 November 2026 — made public on OSF before Dreyer2023 is downloaded"
---

# 1. Why this amendment

Amendment 3 (public on 28 November 2026) registered an independent test on Dreyer2023 with one primary hypothesis, the crop effect (HA). Dreyer2023 has still not been downloaded, opened or analysed by either author. Since then, two further analyses of the confirmatory data, and an internal review, showed that the corrected design is not neutral either:

- In the corrected design (R1 without the crop, ShallowConvNet with max-norm constraints), ShallowConvNet-MN lost 1.77 points under R1nc relative to R4 (95 % CI −2.96 to −0.49), while the other three architectures changed by −0.35 to +0.40. The augmentations remaining in R1 (mixup, noise, time shift, channel dropout, label smoothing) therefore appear to disadvantage ShallowConvNet-MN.
- CSOANet-v2 failed to train in 20 of 30 runs under R3 (Adam, learning rate 10⁻²), while the other architectures trained normally. This is itself a recipe × architecture interaction.
- With training-run clusters (t with 9 degrees of freedom), 14 of 24 pairwise intervals of the corrected design were definitive, which is below the B1 threshold of the registration.

This amendment replaces the design of Amendment 3 with one that tests these three specific non-neutralities as primary hypotheses, pre-specifies an equivalence analysis of the remaining contrasts with a power estimate, and uses three subject splits. Amendment 3's hypothesis HA is kept unchanged as one of the primary hypotheses.

# 2. Data

As in Amendment 3: Dreyer2023 (Dreyer et al., 2023, *Sci. Data* 10:580, doi:10.1038/s41597-023-02445-z; Zenodo doi:10.5281/zenodo.8089820), MOABB 1.7.2 (`moabb.datasets.Dreyer2023`, downloaded from its OSF mirror osf.io/8tdk5), left- and right-hand MI, 87 participants, 27 EEG channels, 240 trials. Exclusions and preprocessing as in the confirmatory study. Cross-subject, 10 folds, 10 % of training subjects for validation.

**Changed: three subject splits.** Split seeds 0, 1 and 2; within each split, one training seed equal to the split seed. Every subject is tested once per split.

# 3. Factors

- **Architectures** (unchanged from Amendment 3): EEGNet-8,2; ShallowConvNet-MN; MI-BMInet; CSOANet-v2.
- **Recipes** (changed): R1; R1nc; R2; R3; R4, all as in the confirmatory study.
- **Runs:** 4 × 5 × 10 folds × 3 splits = 600. Every trained model is retained.

# 4. Inference

Per subject and split, seed-level float32 balanced accuracy in percentage points. For a per-subject contrast d, each split gives its mean and a cluster-robust (CR1) standard error over its 10 folds. The estimate is the mean of the three split means; its standard error is the mean of the three split standard errors, which is never smaller than the true standard error of the averaged estimate. Tests and intervals use t with 9 degrees of freedom. This is conservative; it does not assume that the splits are independent.

# 5. Primary hypotheses (Holm over HA, HB, HC; α = 0.05)

- **HA — the crop narrows EEGNet's lead over CSOANet-v2** (as in Amendment 3). d_A = (EEGNet − CSOANet-v2) under R1nc − (EEGNet − CSOANet-v2) under R1. Predicted > 0. F1: +4.78.
- **HB — the rest of R1's augmentation disadvantages ShallowConvNet-MN.** d_B = (ShallowConvNet-MN under R1nc − under R4) − mean over the other three architectures of (R1nc − R4). Predicted < 0. F1: −1.81.
- **HC — R3 disadvantages CSOANet-v2.** d_C = (CSOANet-v2 under R3 − under R4) − mean over the other three architectures of (R3 − R4). Predicted < 0. F1: −11.08.

Supported: Holm-adjusted two-sided p < 0.05 with the predicted sign. Contradicted: Holm-adjusted p < 0.05 with the opposite sign. Otherwise inconclusive.

**Power** (assuming the F1 effect sizes, F1 standard errors scaled by √(106/87), Holm's smallest threshold α/3): HA 0.89, HB 0.56, HC 0.95. HB is the hypothesis most likely to be inconclusive.

# 6. Neutrality: pre-specified equivalence analysis (reported; no single decision)

**HN.** The nine 2 × 2 contrasts among the architectures other than ShallowConvNet-MN {EEGNet, MI-BMInet, CSOANet-v2} and the recipes other than R1 and R3 {R1nc, R2, R4}, that is, the part of the design that HA–HC do not predict to be non-neutral: d = (p − q) under s − (p − q) under r. For each:

- *equivalent* if its 90 % interval lies within ±2 points (TOST at α = 0.05 against the study's SESOI);
- *different* if its 95 % interval excludes zero;
- *neither* otherwise.

All nine estimates and intervals are reported, with the number in each category. No multiplicity correction is applied, so the count is descriptive. A joint equivalence claim with a Bonferroni correction over nine contrasts would have power near zero at this sample size: under the F1 standard errors, the probability that all nine are equivalent is 0.02 if every true contrast is zero. The expected number of equivalent contrasts is 6.5 of 9 if all are zero, and 3.7 if they equal the F1 estimates.

# 7. Secondary analyses (reported)

Pairwise categories of the corrected design {R1nc, R2, R3, R4} by the registered H3 rule with t₉ cluster intervals, per split; R1nc − R1 and R3 − R4 per architecture; all analyses on the empirical-logit scale; flagged runs under the training-failure rule of Amendment 1.

# 8. Code and order

- Driver `train/independent_dreyer.py` (option `--split-seed`), analysis `analysis/independent_analysis.py`, frozen at tag `v2.2-independent-frozen`, commit 6186a0009125ab04ed3bb826d01f161a6878d80d (github.com/jabarrick/recipe-x-arch), pushed on 28 November 2026 before this amendment was made public. Both were tested on synthetic data. The driver was dry-run on 28 November 2026 on the PhysioNet-MI pilot cache (`--pilot-dryrun`, split seed 1, 20 subjects, 2 epochs; 200 runs completed), and the analysis script was run on that output.
- An earlier tag, `v2.1-independent-frozen` (commit bdd3e1b), is superseded: the dry run showed that its analysis script stopped with an error when a contrast had zero variance across subjects. `v2.2` handles that case (p = 1 if the mean is zero, otherwise p = 0) and changes nothing else.
- Order: freeze the code; make this amendment public; download Dreyer2023; run and analyse.
- Amendment 3's code freeze (tag v2.0-independent-frozen) is superseded and will not be used.
