---
title: "Is a shared training recipe neutral? A preregistered comparison of compact motor-imagery EEG decoders under four recipes"
author:

  - Yu Gao (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto; Doctoral Programme in Health Data Science (HEADS), Faculty of Medicine, University of Porto)
  - Yimin Zhang (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto)
  - Ricardo Cruz (Department of Informatics Engineering, Faculty of Engineering, University of Porto)
date: "Manuscript V1.18 — 28 November 2026 (third review of V1.6: non-neutralities after correction, clustered categories)"
---

# Abstract

Compact motor-imagery EEG decoders are often compared under one shared training recipe. We tested whether the choice of shared recipe changes such a comparison, in a case where one candidate recipe had been developed with one of the compared models. EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were each trained under four shared recipes: (R1) the recipe developed with CSOANet, which combines several augmentations with label smoothing; (R2) the recipe published with EEGNet; (R3) the recipe published with MI-BMInet; and (R4) R1 without augmentation or label smoothing. Data were Lee2019-MI and Cho2017 (106 subjects, cross-subject, three seeds), and hypotheses and decision rules were preregistered (OSF 8st47). As registered, the recipe effect differed across architectures, and R1 narrowed EEGNet's lead over CSOANet-v2 by 3.5 points of balanced accuracy (95% CI 1.4–5.6, with training runs as clusters). In post hoc analyses, most of this came from two defects in our implementation: an augmentation in R1 applied in training but not at test, and missing weight constraints in ShallowConvNet. After both were corrected, two smaller non-neutralities remained: R1's other augmentations cost ShallowConvNet about 2 points relative to EEGNet and MI-BMInet, and R3 left CSOANet-v2 near chance in 20 of 30 runs. In the rest of the design no interaction was detected, but its absence could not be shown. Treating shared training runs as clusters reduced the definitive pairwise conclusions from 20 to 13 of 24 in the registered design and from 18 to 14 in the corrected one. Before recipes are compared, augmentations and baselines should be checked for every compared architecture, and the training run should be treated as a unit of uncertainty. A preregistered independent test is under way.

**Keywords.** motor imagery; EEG decoding; training recipe; data augmentation; benchmarking; preregistration; compact neural networks.

# 1 Introduction

EEG decoders are compared in one of two ways. Either each model is trained with its published recipe, so that architecture and recipe change together, or all models share one recipe chosen by whoever runs the comparison (Wimpff et al., 2024). A recipe here means everything that is not the model or the data: optimiser, schedule, augmentation and model-selection rule. The shared recipe is presented as the fairer choice, because it removes the proposer's tuning advantage. It assumes, however, that the recipe treats all architectures alike. If it does not, a shared recipe does not remove a bias; it chooses one.

There are reasons to doubt the assumption. Pipeline choices interact with models in EEG decoding, and equal tuning budgets have shrunk reported architectural progress elsewhere in machine learning (Section 2). The question is sharpest when the shared recipe was developed together with one of the compared models. That is our situation: the first author developed both the CSOANet decoder (Gao and Diniz, 2026) and the recipe R1 used to train it. We built the study around this case because it is the one in which a shared recipe is most likely to be biased and least likely to be checked; CSOANet-v2's own accuracy is not the point of the study. In our four-class pilots, changing only the recipe moved EEGNet by 6.6–8.7 points and other architectures by less; those pilot contrasts included R1's crop (Section 3.4). A later binary pilot showed no such asymmetry. We therefore preregistered a test on two datasets none of the authors had analysed, with the direction of the main contrast and the decision rules set against our own model.

We ask three questions:

- **RQ1.** Does the recipe change accuracy?
- **RQ2.** Does the change depend on the architecture, and does a recipe developed with one compared model favour that model?
- **RQ3.** Do pairwise conclusions change with the recipe?

The registered analysis answered yes to all three. After it, we traced the cause of two problems in our implementation: a random crop in R1 that was applied in training but not at test, and missing weight constraints in our ShallowConvNet. We report the registered analysis as it was run, show how these defects produced most of its positive results, and then repeat the registered tests on a corrected design. The corrected design is post hoc, and so is everything we conclude from it; a preregistered test on an independent dataset is under way (Section 5.6).

# 2 Related work

EEGNet (Lawhern et al., 2018), ShallowConvNet (Schirrmeister et al., 2017), MI-BMInet (Wang et al., 2024) and CSOANet (Gao and Diniz, 2026) are compact convolutional decoders. Each was published with its own recipe, and they are usually compared under the proposer's recipe for the proposed model. MOABB (Jayaram and Barachant, 2018; Aristimunha et al., 2026; Chevallier et al., 2024) and braindecode (Aristimunha et al., 2025) standardised data, splits and implementations, but not the recipe.

Pipeline choices interact with models. Preprocessing shifts decoding performance differently across classifiers (Kessler et al., 2025), and can flip up to 42 % of single-trial predictions (Hou et al., 2026). Minimal preprocessing often beats heavy pipelines (Del Pup et al., 2025). The benefit of EEG augmentation depends on architecture and data size (Rommel et al., 2022).

Outside EEG, equal tuning budgets have shrunk or erased apparent architectural progress (Melis et al., 2018; Lucic et al., 2018; Henderson et al., 2018; Musgrave et al., 2020; Ferrari Dacrema et al., 2019). A modern recipe lifted a 2015 ResNet to the level of later architectures (Wightman et al., 2021). Seed variance rivals many reported differences (Bouthillier et al., 2021; Picard, 2021), and methods tend to do best under the conditions they were developed in (Dehghani et al., 2021; Sculley et al., 2018).

That folds of a cross-validation share training data, so that their errors are correlated and naive variance estimates too small, is long established (Nadeau and Bengio, 2003; Bengio and Grandvalet, 2004). Our contribution on this point is narrower: in cross-subject EEG benchmarks, the test subjects of a fold also share one trained network, and treating them as independent understates the uncertainty of pairwise comparisons (Section 5.3).

# 3 Methods

## 3.1 Design, data and training

Four architectures are each trained under four recipes, with three seeds per cell. Two public datasets, loaded through MOABB 1.7.2 with left- and right-hand trials only, form the confirmatory family F1: Lee2019-MI (54 subjects; Lee et al., 2019) and Cho2017 (52 subjects; Cho et al., 2017), each evaluated cross-subject with 5 folds. A secondary within-subject family (F2, Lee2019-MI session 1 → session 2) is reported in Supplementary S9.

Preprocessing is identical for every cell: common-average reference; band-pass 1–40 Hz; resampling to 250 Hz; epoch 0–4 s after the cue (0–3 s for Cho2017); per-channel standardisation estimated on training data.

**Splits.** Subjects are split into 5 folds with seed 0, and 10 % of each fold's training subjects (about four per dataset) form the validation set used for checkpoint selection. One split seed was used, so split variance is not estimated.

**Failures.** A run whose loss becomes non-finite is retried once with seed + 100. It is flagged as a training failure, for a sensitivity analysis only, if the loss is still non-finite or its training accuracy at the selected checkpoint is ≤ 55 %.

**Architectures** are EEGNet-8,2 (3.8 k parameters), ShallowConvNet (105 k), MI-BMInet (6.7 k) and CSOANet-v2 (3.8 k). Each keeps its own weight constraints under every recipe (Supplementary Table S10.1). Before the confirmatory runs, each baseline was checked against a pre-named reference figure on BCI IV 2a, with a tolerance of ±3 points. EEGNet and MI-BMInet passed. ShallowConvNet missed by 5.9 points. The registration allowed it to be kept after verification against braindecode, which it passed, so the confirmatory runs went ahead (Section 5.5). After the results, we found the cause: the max-norm constraints of the Keras reference were missing; with them it reached the reference (Supplementary S7).

**Recipes** are applied identically to every architecture (Table 1): (R1) the recipe developed with CSOANet, which combines several augmentations with label smoothing; (R2) the recipe published with EEGNet; (R3) the recipe published with MI-BMInet; and (R4) R1 without augmentation or label smoothing. Cross-subject runs use 100 epochs and batch 64 unless a recipe sets its own batch size. R1's crop keeps 90 % of the window at one random offset per batch, moves it to the start and zero-fills the rest; test windows are never cropped. The recipes differ in several components at once; only R1 against R4 isolates one (augmentation).

**Home pairs.** These are EEGNet + R2, MI-BMInet + R3 and CSOANet-v2 + R1. Only the last is exact: protocol unification shortened EEGNet's published 500 epochs to 100, and R3 was published for a different MI-BMInet configuration (Supplementary S1).

**Table 1.** Training recipes (constant across architectures).

| Recipe | Optimiser / schedule | Loss / augmentation | Model selection | Origin |
|---|---|---|---|---|
| R1 — heavy augmentation | AdamW, lr 1e-3, weight decay 1e-3, cosine to 1e-5 | CE with mixup 0.2 and label smoothing 0.1; Gaussian noise 0.02; circular time shift ±5 samples; random crop 90 % (one offset per batch, shifted to the window start, last 10 % zero-filled; not applied at test); channel dropout 10 % | early stopping on validation accuracy, patience 15 (cross-subject) / 80 (within-subject) | CSOANet 2026 |
| R2 — plain, constant lr | Adam, lr 1e-3, constant | CE, no augmentation | lowest validation loss | EEGNet (Lawhern et al., 2018) |
| R3 — plain, step schedule | Adam, lr 1e-2, ×0.1 at 40 % and 80 % of epochs; batch 16 | CE, no augmentation | lowest validation loss | MI-BMInet (Wang et al., 2024) |
| R4 — R1 without augmentation | as R1 | CE, no augmentation | as R1 | control |

**Outcome.** The primary outcome is seed-averaged subject-level float32 balanced accuracy. Every model was also evaluated after int8 post-training quantisation, and an equal-budget search (condition T) was run; both are secondary and reported in Supplementary S5 and S9.

## 3.2 Registered and corrected designs

The **registered design** is the 4 × 4 table above. Two problems in it were understood only after the results were known (Section 4.2). R1's crop was applied in training but not at test, and the shift of the kept segment to the window start harmed some architectures even when training and test were consistent. ShallowConvNet's shortfall against its reference was known before the confirmatory runs (Section 3.1); its cause, the missing max-norm constraints, was found afterwards.

The **corrected design** replaces R1 by R1nc (R1 without the crop, otherwise identical) and ShallowConvNet by ShallowConvNet-MN (with the reference constraints: convolutional filters 2.0, dense layer 0.5). All other cells are the registered runs. The registered tests (H1–H3 and the home-recipe analysis) are repeated on it, and so is the training-run correction of Section 3.3. Because the corrected design was defined after the results were known, all its results are exploratory. CSOANet-v2's failure under R3 is not corrected: it is part of the recipe × architecture interaction, and the corrected design keeps it.

**Follow-up runs** (F1, same folds and seeds, all models retained) supplied the corrected cells and three diagnostic variants:

- R1nc for every architecture, and ShallowConvNet-MN under R1, R1nc, R2, R3 and R4;
- R1ct: R1 with the same crop applied to validation and test windows, at the middle offset;
- R1ns: R1 with the crop applied in place, so the kept segment is not shifted and the samples outside it are zeroed;
- R2va: R2 with the checkpoint chosen by the highest validation accuracy instead of the lowest validation loss.

## 3.3 Statistical analysis

**Registered model.** Accuracy is modelled with fixed effects for dataset, architecture, recipe and architecture × recipe, and a random intercept per subject; fixed effects are tested by likelihood-ratio tests. Interaction terms are sum-coded, so each is the double-centred residual of its cell. The smallest effect size of interest (SESOI) is 2 points, fixed at registration; seed variability turned out larger (median subject-level seed SD above 2 points in 13 of 16 cells; Supplementary S3), so the SESOI is a convention, not an estimate of noise.

**Hypotheses.** H1, H2 and H2b are Holm-corrected within the family (Holm, 1979).

- **H1:** recipe main effect.
- **H2:** recipe × architecture interaction.
- **H2b:** per subject, (EEGNet under R2 − under R1) − (CSOANet-v2 under R2 − under R1). Supported only if significant and positive.
- **H3:** each of the 6 architecture pairs under each recipe gets a Bonferroni-adjusted 99.79 % interval. An interval that excludes zero is *better* (for one side); one that includes zero and lies within ±2 is *equivalent*; any other is *inconclusive*. H3 is supported if a pair falls into two different definitive categories under two recipes. Outcome labels (Amendment 1): **A**, support with a sign reversal; **A′**, support only from *equivalent* ↔ *better* changes; **B1**, no support with ≥ 16 of 24 intervals definitive (stable); **B2**, fewer than 8 definitive; otherwise **intermediate**.

**Home-recipe analysis (secondary).** The home advantage of an architecture is the interaction residual of its home cell. If CSOANet-v2's is significantly positive, the result is read as consistent with co-adaptation; if it is equivalent to zero (TOST against ±2; Schuirmann, 1987) and its residual range is the smallest, as robustness; otherwise as unresolved.

**Training runs as clusters (post hoc).** All test subjects of a cross-subject fold are scored by the same networks, so their errors are correlated within each dataset × fold cluster (10 clusters). H1 and H2 are therefore also fitted with crossed random effects for subject and training run, taking the best converged fit over four optimisers. Single contrasts are tested with a wild cluster bootstrap (Webb weights, 9,999 draws; Cameron et al., 2008): p from the restricted bootstrap and 95 % intervals from the unrestricted bootstrap-t, so a bound near zero and a p near 0.05 can disagree. Bootstrap seeds are fixed by the data, so an identical contrast gives an identical interval wherever it is reported, and the Monte Carlo error of a p near 0.05 is about ±0.004. All numbers in Sections 4.2–4.4 come from two scripts (Supplementary S4, rows 23 and 24).

**Logit scale (post hoc).** Interactions on bounded accuracies depend on where each architecture sits on the scale, so the main tests are repeated on the empirical logit of each subject's seed-averaged correct count. The percentage scale is primary, as registered; we report both wherever they disagree.

**Pairwise categories with training-run clusters (post hoc).** The H3 categories are also computed with intervals from a random intercept per dataset × fold and t(9) critical values, for both designs; where the two standards disagree, we report both.

**Multiplicity.** The exploratory contrasts of Sections 4.2–4.4 are listed in Supplementary S9.14 and S9.15 with unadjusted and Holm-adjusted p. We give unadjusted intervals in the text and state where a conclusion does not survive adjustment.

## 3.4 Preregistration, pilots and deviations

The registration (1 November 2026) and Amendments 1 and 2 (13 and 15 November) were public before the datasets were downloaded on 15 November. Amendments 3 and 4 (28 November) register the independent test (Section 5.6). Two pilots preceded the study (Supplementary S7). A four-class pilot motivated the hypotheses; its recipe contrasts used R1 with the crop, so they cannot be separated from the crop effect. A binary pilot on PhysioNet-MI, the dataset on which CSOANet and R1 were developed, was run after the decision rules were committed; in it, the H2b contrast was +0.29 points, which lowered our prior for H2b but changed no rule. That the crop produced no asymmetry on PhysioNet-MI suggests its effect depends on the dataset; a rerun of R1nc on PhysioNet-MI is planned. Supplementary S4 lists every change after the code freeze; none alters a hypothesis or threshold.

# 4 Results

## 4.1 Registered analysis

F1 comprised 106 subjects and 480 runs. Forty-one runs, all under R3, were flagged: all 30 ShallowConvNet runs, which diverged after 12–34 epochs, and 11 of 30 CSOANet-v2 runs, which failed to learn.

![**Figure 1.** Subject-level float32 balanced accuracy in each architecture × recipe cell of F1 (○ Lee2019-MI, △ Cho2017; N = 106). Black: cell mean with 95 % CI; dashed line: chance; framed panels: home cells; filled markers: the subject's cell contains a flagged run.](/home/claude/work/s4/figs/fig1_cells_V0.2.png)

**H1 and H2** were supported. The recipe changed accuracy (χ²(3) = 160.5, Holm p = 2.9 × 10⁻³⁴), and the change depended on the architecture (χ²(9) = 414.7, p = 3.0 × 10⁻⁸³). These registered tests treat subjects as independent; with crossed subject and training-run effects they fall to χ²(3) = 29.1 and χ²(9) = 95.3 (both p < 10⁻⁵), and on the logit scale to 31.9 and 75.4. R1 was the worst recipe for every baseline, and R3 for CSOANet-v2 (Table 2; Figure 2, top).

**H2b** was supported: from R1 to R2, EEGNet gained 5.29 points and CSOANet-v2 1.79, so c̄ = 3.50 (95 % CI 2.29, 4.71; Holm p = 9.8 × 10⁻⁸). With shared training runs accounted for, the interval is (1.38, 5.61) (wild cluster bootstrap, p = 0.002); on the logit scale c̄ = 0.22 (0.11, 0.33) (Figure 3, left).

**Home recipe.** CSOANet-v2's home residual was 3.55 (2.41, 4.67), so the registered reading is (i), consistent with co-adaptation. The raw means do not support co-adaptation, however: CSOANet-v2's best recipe was R2, not R1, and its residual was raised by its −6.69 residual under R3 (residuals in a row sum to zero).

**H3** was supported with outcome A′: 20 of 24 intervals were definitive, and the one definitive change was EEGNet − MI-BMInet, *better* for MI-BMInet under R1 (−2.62) and *equivalent* under the other recipes. No pair reversed. With t(9) critical values for the ten clusters (post hoc), only 13 intervals stayed definitive and the outcome became intermediate, so the registered change did not survive accounting for shared training runs (Table 3).

**Secondary results** (Supplementary S5 and S9). F2 supported no hypothesis (accuracies 58–66 %, 124 of 2,592 runs flagged). int8 left every decision unchanged. Condition T kept the R1 order and gained nothing against R4. Registered sensitivity analyses, including an aligned-rank-transform ANOVA (Wobbrock et al., 2011), left the decisions unchanged.

**Table 2.** Cell means, F1, float32 (%). Registered recipes R1–R4 for the four registered architectures (home cells in bold). Post hoc: R1ct (crop also at validation and test), R1ns (crop without shifting the kept segment), R1nc (no crop), R2va (R2 with the checkpoint chosen by validation accuracy) and ShallowConvNet-MN (with max-norm constraints). The corrected design uses R1nc, R2, R3, R4 and ShallowConvNet-MN in place of ShallowConvNet. — = not run.

| | R1 | R1ct | R1ns | R1nc | R2 | R2va | R3 | R4 |
|:------------------|:------|:------|:------|:------|:------|:------|:------|:------|
| EEGNet | 70.6 | 73.9 | 75.1 | 76.5 | **75.9** | 77.4 | 76.6 | 76.8 |
| ShallowConvNet | 69.8 | 70.5 | 71.3 | 73.8 | 71.9 | 74.4 | 71.6 | 74.4 |
| ShallowConvNet-MN | 69.7 | — | — | 73.6 | 75.3 | — | 76.0 | 75.4 |
| MI-BMInet | 73.2 | 74.8 | 75.5 | 77.0 | 76.1 | 77.2 | **76.9** | 76.6 |
| CSOANet-v2 | **69.1** | 70.2 | 69.8 | 70.2 | 70.9 | 71.6 | 59.3 | 70.1 |

![**Figure 2.** F1 cell means (left; subject-level intervals are omitted because they say nothing about paired comparisons; see Tables 2 and 3) and interaction residuals of the 4 × 4 table (right; framed: home cells; colour capped at ±4 points). Top: as registered. Bottom: corrected design, with R1 without the crop and ShallowConvNet with max-norm constraints; all other cells are the registered runs.](/home/claude/work/s4/figs/fig2_registered_vs_corrected_V0.6.png)

![**Figure 3.** Per-subject H2b contrast c[s] (circles Lee2019-MI, triangles Cho2017) with the registered R1 (left) and with R1 without the crop (right). Diamonds: mean with wild cluster bootstrap 95 % CI. Shaded band: ±2-point SESOI.](/home/claude/work/s4/figs/fig3_h2b_V0.6.png)

## 4.2 Two implementation defects

**The crop.** Switching off only the crop (R1nc − R1) raised every baseline: EEGNet by 5.86 (3.71, 8.08), ShallowConvNet by 3.98 (2.55, 5.33) and MI-BMInet by 3.74 (2.01, 5.45). CSOANet-v2 changed by 1.07 (−0.06, 2.18), not significantly. R1nc was within 0.6 points of R4 for every registered architecture (Table 2). Removing the crop widened EEGNet's lead over CSOANet-v2 by 4.78 points (2.66, 6.88; logit 0.26, 0.12 to 0.39), most of the 5.20-point narrowing that R1 produced relative to R4. The three effects on the baselines and the gap change survive Holm adjustment.

Two variants show that the crop's harm was not only a train/test mismatch (Table 2; Figure 4). Cropping validation and test windows as well (R1ct) left EEGNet, ShallowConvNet and MI-BMInet 2.1–3.3 points below R1nc (all intervals excluding zero), while CSOANet-v2 under R1ct was indistinguishable from R1nc (+0.03; −0.46, 0.52). Not shifting the kept segment (R1ns) also left the baselines below R1nc, by 1.4–2.5 points. R1ct and R1ns each differ from R1 in more than one respect (R1ct crops test windows at one fixed offset; R1ns still zero-fills), so they do not decompose the harm into additive parts. What they do show is that consistency between training and test would not have removed the crop's bias: under R1ct the EEGNet − CSOANet-v2 gap was still 2.55 points (0.77, 4.33) narrower than under R1nc.

**ShallowConvNet without max-norm.** Adding the reference constraints changed nothing under R1 (−0.10; −0.66, 0.46) or R1nc (−0.20; −0.90, 0.48), but raised ShallowConvNet by 3.48 (1.95, 5.01) under R2 and by 4.39 (2.58, 6.26) under R3, where none of the 30 constrained runs diverged. Under R2, the constraints moved the selected checkpoint from a median epoch of 6.5 to 64: R2 selects the checkpoint with the lowest validation loss, and the unconstrained network reached it after a few epochs. These two cells produced the interactions involving ShallowConvNet in the registered table. They also changed its pairwise categories: against EEGNet and MI-BMInet it was clearly behind under R2–R4 in the registered table, and indistinguishable from them with the constraints (Table 3).

![**Figure 4.** Change from R1 under the three crop variants, by architecture (F1; wild cluster bootstrap 95 % CIs). R1ct: the same crop also applied to validation and test windows. R1ns: crop applied in place, without shifting the kept segment. R1nc: no crop.](/home/claude/work/s4/figs/fig4_crop_variants_V0.1.png)

## 4.3 Corrected design

With R1nc in place of R1 and ShallowConvNet-MN in place of ShallowConvNet (Table 2; Figure 2, bottom), all results below are post hoc.

- **H3 and the training-run correction.** With subjects treated as independent, as registered, 18 of 24 intervals were definitive and no pair moved between definitive categories (outcome B1). With t(9) cluster intervals, the standard that removed the registered A′ result, 14 of 24 were definitive, still with no definitive change, so the outcome is **intermediate**, not B1 (Table 3). Apart from R3, CSOANet-v2 was behind every other architecture under every recipe, and EEGNet and MI-BMInet were never distinguishable.
- **H1 and H2** remained significant with crossed effects (χ²(3) = 14.6, p = 0.002; χ²(9) = 99.5, p = 2 × 10⁻¹⁷; logit 11.1 and 74.4), mainly because of CSOANet-v2 under R3 (Section 4.4). Without R3, neither a recipe effect (χ²(2) = 1.1, p = 0.58) nor an interaction (χ²(6) = 10.2, p = 0.11) was detected. With ten clusters this means only that neither was detected; Section 4.4 shows a specific interaction that the omnibus test missed.
- **H2b** reversed sign on the primary percentage scale: −1.29 (−2.23, −0.32; p = 0.015). On the logit scale it was −0.04 (−0.12, 0.05; p = 0.34). The direction is therefore uncertain: it depends on the scale, and the percentage-scale result does not survive Holm adjustment over the exploratory contrasts.
- **Home recipe.** CSOANet-v2's home residual was 2.20 (1.15, 3.29), carried by its R3 cell; without R3 it was 0.01 (−0.43, 0.46).

**Table 3.** Pairwise categories, F1, float32, with training-run clusters (random intercept per dataset × fold, t(9), Bonferroni over 24 intervals; A = first better, B = second better, E = equivalent within ±2 points, I = inconclusive) and the mean difference (points). Top: registered design, 13 of 24 intervals definitive (20 with subjects treated as independent, as registered; outcome A′ as registered, intermediate with clusters). Bottom: corrected design, in which R1 is R1 without the crop and ShallowConvNet has max-norm constraints (post hoc): 14 of 24 definitive (18 with subjects independent); no definitive category change under either standard.

| Pair | R1 | R2 | R3 | R4 |
|:----------------------------|:-----------|:-----------|:-----------|:-----------|
| ***Registered*** | | | | |
| EEGNet − ShallowConvNet | I +0.75 | A +4.02 | A +4.91 | I +2.47 |
| EEGNet − MI-BMInet | I −2.66 | I −0.19 | I −0.34 | E +0.25 |
| EEGNet − CSOANet-v2 | I +1.41 | A +4.97 | A +17.18 | A +6.68 |
| ShallowConvNet − MI-BMInet | I −3.41 | B −4.23 | B −5.26 | I −2.22 |
| ShallowConvNet − CSOANet-v2 | I +0.68 | I +0.94 | A +12.29 | I +4.21 |
| MI-BMInet − CSOANet-v2 | A +4.09 | A +5.17 | A +17.54 | A +6.43 |
| ***Corrected*** | | | | |
| EEGNet − ShallowConvNet-MN | I +2.85 | I +0.54 | I +0.56 | I +1.46 |
| EEGNet − MI-BMInet | I −0.53 | I −0.19 | I −0.34 | E +0.25 |
| EEGNet − CSOANet-v2 | A +6.23 | A +4.97 | A +17.18 | A +6.68 |
| ShallowConvNet-MN − MI-BMInet | B −3.37 | I −0.75 | I −0.91 | I −1.21 |
| ShallowConvNet-MN − CSOANet-v2 | A +3.40 | A +4.43 | A +16.64 | A +5.23 |
| MI-BMInet − CSOANet-v2 | A +6.76 | A +5.17 | A +17.54 | A +6.43 |

## 4.4 Non-neutralities that remain after correction

**R1's other augmentations and ShallowConvNet-MN.** Without the crop, R1 still combines mixup, noise, time shift, channel dropout and label smoothing. Relative to R4, which has none of them, R1nc changed EEGNet by −0.35, MI-BMInet by +0.40 and CSOANet-v2 by +0.07 points, but ShallowConvNet-MN by −1.77 (−2.96, −0.49). The difference between ShallowConvNet-MN's change and the others' mean was −1.81 (−3.19, −0.50; p = 0.010). In difference-in-differences against the two most accurate architectures, ShallowConvNet-MN lost 2.31 (1.82, 2.80) points relative to EEGNet and 2.63 (1.45, 3.82) relative to MI-BMInet between R2 and R1nc, more than the 2-point SESOI. The category rule of H3 does not register these differences, because the pairs move between *better* and *inconclusive*. Which of the remaining augmentations is responsible is not yet known (Section 5.5).

**R3 and CSOANet-v2.** R3 uses Adam at a learning rate of 10⁻², ten times that of the other recipes. Of the 30 CSOANet-v2 runs under R3, 10 learned: median training accuracy 73.8 %, selected checkpoint at median epoch 95, and test accuracy 0.66 points below the same fold and seed under R4. The other 20 stayed near chance (median test accuracy 52.6 %, checkpoint at median epoch 12). Only 11 of these 20 were flagged, because the registered flag requires training accuracy at the selected checkpoint of at most 55 %, and the other nine reached 55–62 %. In 5 of the 10 folds, some seeds learned and others did not. Relative to R4, CSOANet-v2 lost 11.08 points more under R3 than the mean of the other three architectures (−15.75, −6.37; p = 0.002). This is a recipe × architecture interaction: the recipe published with MI-BMInet fails for CSOANet-v2 about two times in three. We did not rerun it with warm-up or a lower learning rate, because that would no longer be R3.

**The R2 checkpoint rule.** Selecting R2's checkpoint by validation accuracy (R2va) raised the four architectures by 1.45 points on average (0.27, 2.60; unadjusted p = 0.008, Holm-adjusted p = 0.21): EEGNet 1.47, ShallowConvNet 2.57, MI-BMInet 1.09 and CSOANet-v2 0.66. With R2va in place of R2, the ShallowConvNet − CSOANet-v2 contrast between R4 and R2 fell from 3.30 (2.05, 4.53) to 1.38 (−0.11, 2.89), which is no longer significant but is not zero.

# 5 Discussion

## 5.1 Was the shared recipe neutral?

No. As registered, the recipe developed with our model narrowed that model's gap to EEGNet by 3.5 points relative to a published recipe, and the interval stays clear of zero when shared training runs are taken into account. Most of that came from a defect in that recipe: a crop that harmed the other architectures more than ours. With the crop removed and the ShallowConvNet baseline repaired, the large interaction disappeared, but two smaller non-neutralities remained. The rest of R1's augmentation cost ShallowConvNet-MN about 2 points relative to EEGNet and MI-BMInet. R3, the recipe published with MI-BMInet, failed to train CSOANet-v2 in two runs out of three. In the rest of the design we detected no interaction, but with ten clusters we could not show its absence either; the independent test pre-specifies an equivalence analysis with a power estimate for that part (Section 5.6).

The broader point is not that this recipe was biased, but how the bias arose. The crop was in the recipe developed with one of the compared models, and that model was the one least harmed by it, so the defect favoured its proposer without anything in that model's own results to reveal it. We suggest, as a hypothesis, that such defects are least likely to be noticed in the recipe a model was developed with. The study shows how a shared recipe can bias a comparison; it does not estimate how often this happens.

## 5.2 What the crop shows about augmentation checks

A train/test consistency check would have caught only part of the crop's effect. Under R1ct, with training and test windows cropped alike, the baselines still lost 2–3 points and CSOANet-v2 none (Figure 4). Why CSOANet-v2 was insensitive is not resolved. A difference in temporal kernel length is not the reason, since EEGNet and CSOANet-v2 use the same 125-sample kernel (Supplementary Table S10.1). Candidates to be tested are zero-filled samples entering batch-normalisation statistics (by re-estimating those statistics on the retained models, without retraining) and underfitting (CSOANet-v2's mean training accuracy was 76 % outside R3, against 80–86 % for the others). The practical check is the one that found the defect here: turn each augmentation off, one at a time, for every compared architecture, not only for the proposed one.

## 5.3 The training run as a unit of uncertainty

The registered H3 result survived when subjects were treated as independent and was lost under the small-sample correction appropriate for ten clusters, and the same correction moved the corrected design from B1 to intermediate. That cross-validation estimates are correlated and their naive variances too small is well known (Nadeau and Bengio, 2003; Bengio and Grandvalet, 2004). In cross-subject EEG benchmarks there is a further, specific source: all test subjects of a fold are scored by one trained network, and in a pairwise difference the subject variance cancels while this training-run component does not average out. Intervals that treat subjects as independent are therefore too narrow, and so were the registered power calculations (Supplementary S8). The ten clusters are also not independent, since two folds of one dataset share about three quarters of their training subjects. Repeated splits with different seeds are planned for F1, and the independent test uses three splits.

## 5.4 Conflict of interest and the earlier CSOANet study

The first author developed CSOANet and R1; the other authors were not involved in either. To limit the influence of this interest, we registered the direction of H2b and all thresholds in advance, included two recipes published by others, and made the home-recipe rules asymmetric against our model. CSOANet-v2 was the least accurate architecture under every recipe, registered or corrected.

The crop implementation comes from the code of the original CSOANet study (Gao and Diniz, 2026). Re-reading that code, we found that its published Methods did not describe its training accurately; we are submitting a correction to that journal [reference to be added on receipt; José Miguel Diniz, its co-author, to confirm that he has seen and agrees with this paragraph]. The issues concern that article's comparison, not the data or code used here.

## 5.5 Limitations

- **The corrected design is post hoc.** It was defined after the registered results and the defects were known, and its tests are exploratory. Its R2, R3 and R4 cells for EEGNet, MI-BMInet and CSOANet-v2 are the registered runs.
- **The reference check did not stop the study.** ShallowConvNet missed its reference by 5.9 points before the confirmatory runs, and the registration allowed it to be kept after verification against braindecode. That verification did not cover weight constraints, so it did not find the omission. A reference check that is allowed to fail does not protect a comparison; a failed check should stop it until the cause is found.
- **Scope.** Two-class motor imagery, two datasets and four compact convolutional architectures, one of them ours and the least accurate. There are no FBCSP or Riemannian baselines and no more recent architectures such as EEG-TCNet (Ingolfsson et al., 2020).
- **Recipes are packages.** R1, R2 and R3 differ in several components at once. Only R1 against R4, and the post hoc variants of R1 and R2, isolate one, and the R1 variants do so only approximately. Switching off each of R1's remaining augmentations in turn is planned.
- **Baseline implementations.** EEGNet's published 500 epochs were shortened to 100, and MI-BMInet's dropout is not stated in its paper (Supplementary S1).
- **Splits, validation and seeds.** One split seed; about four validation subjects per fold; three seeds per cell, with seed variability larger than the SESOI in most cells.
- **Models.** The confirmatory driver did not retain trained models; all models from the follow-up runs are retained.

## 5.6 Independent test

A preregistered test on Dreyer2023, a left/right-hand dataset that none of the authors had analysed, is running (OSF 8st47, Amendments 3 and 4; code frozen before download). Its primary hypotheses are the three non-neutralities identified here: the crop effect on the EEGNet − CSOANet-v2 gap, the remaining R1 augmentation against ShallowConvNet-MN, and R3 against CSOANet-v2 (power 0.89, 0.56 and 0.95 under the F1 effect sizes). The rest of the corrected design is examined by a pre-specified equivalence analysis of nine contrasts, against the 2-point SESOI. The test uses three subject splits and the training-run correction.

# 6 Conclusion

In this preregistered comparison of four compact motor-imagery decoders under four shared recipes, the recipe changed the comparison and favoured the model it was developed with. Most of that came from a defect in that recipe, a crop that harmed the other architectures more than ours. After correction, smaller non-neutralities remained: the rest of that recipe's augmentation disadvantaged one baseline by about 2 points, and a published recipe failed to train our model in two runs out of three. Whether the rest of the design is neutral could not be shown with ten clusters.

Comparisons of compact decoders should:

- switch each augmentation off, one at a time, for every compared architecture, and check that it is applied consistently at training and test;
- stop when a baseline fails its reference check, until the cause is found;
- state who designed the shared recipe, and include at least one recipe not developed with any compared model;
- treat the training run, not only the subject, as a unit of uncertainty, and report difference-in-differences with intervals rather than only changes of category.

# Declarations

**Data availability.** Lee2019-MI and Cho2017 are public and were accessed through MOABB 1.7.2. All per-subject, per-seed results (float32 and int8) are released with the paper in the OSF project (osf.io/hfnkm). Models from the registered runs were not retained and can be regenerated with the frozen code and the registered seeds, up to GPU non-determinism; models from all follow-up runs are retained and will be archived with the code.

**Code availability.** Confirmatory code: github.com/jabarrick/recipe-x-arch, tag v1.0-frozen (commit a44e5933). The confirmatory driver is at tag v1.1-frozen (commit 1a7ba7b8; Amendment 2). The code is archived at Zenodo (DOI [to be minted at submission]). Pilot code: branch csoanet-v2-deploy of github.com/jabarrick/CSOANet2026.

**Preregistration.** OSF 8st47, DOI 10.17605/OSF.IO/8ST47, registered 1 November 2026:

- Amendment 1 (code freeze and analysis-plan addendum) was public on 13 November 2026.
- Amendment 2 (freeze of the confirmatory driver) was public on 15 November 2026.

- Both were public before the first confirmatory download, on 15 November 2026.

Deviations are listed in Supplementary S4.

**Author contributions (CRediT).** Yu Gao: conceptualisation, methodology, software, investigation, formal analysis, writing — original draft. Yimin Zhang: validation, writing — review and editing. Ricardo Cruz: validation, writing — review and editing, supervision.

**Competing interests.** The first author developed CSOANet and the R1 training recipe evaluated in this study; the other authors were not involved in either. The study was preregistered with directional hypotheses and decision thresholds set before data access, to limit the influence of this interest (Sections 3.3 and 5.4). The preregistered home-recipe analysis returned the reading unfavourable to the authors' model, and the authors' model was the least accurate under every recipe. No other competing interests.

**Funding.** No funding was received for this work.

**Ethics.** The study uses only publicly available, anonymised datasets; no new data were collected.

# References

Aristimunha, B., Guetschel, P., Wimpff, M., Gemein, L., Rommel, C., Banville, H., et al., & Schirrmeister, R. T. (2025). *Braindecode: toolbox for decoding raw electrophysiological brain data with deep learning models* [Software]. Zenodo. https://doi.org/10.5281/zenodo.17699192

Aristimunha, B., Carrara, I., Guetschel, P., Sedlar, S., et al., & Chevallier, S. (2026). *Mother of all BCI Benchmarks* (Version 1.7.2) [Software]. Zenodo. https://doi.org/10.5281/zenodo.10034223

Bengio, Y., & Grandvalet, Y. (2004). No unbiased estimator of the variance of K-fold cross-validation. *Journal of Machine Learning Research*, 5, 1089–1105.

Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems*, 3, 747–769.

Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *The Review of Economics and Statistics*, 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414

Chevallier, S., Carrara, I., Aristimunha, B., Guetschel, P., Sedlar, S., Lopes, B., Velut, S., Khazem, S., & Moreau, T. (2024). The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. arXiv:2404.15319.

Cho, H., Ahn, M., Ahn, S., Kwon, M., & Jun, S. C. (2017). EEG datasets for motor imagery brain–computer interface. *GigaScience*, 6(7), gix034. https://doi.org/10.1093/gigascience/gix034

Dehghani, M., Tay, Y., Gritsenko, A. A., et al. (2021). The benchmark lottery. arXiv:2107.07002.

Del Pup, F., Zanola, A., Tshimanga, L. F., Bertoldo, A., & Atzori, M. (2025). The more, the better? Evaluating the role of EEG preprocessing for deep learning applications. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 33, 1061–1070. https://doi.org/10.1109/TNSRE.2025.3547616

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. In *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)*. ACM. https://doi.org/10.1145/3298689.3347058

Gao, Y., & Diniz, J. M. (2026). From perception to imagination: a robust deep learning architecture for real-time EEG decoding and neurophysiological validation. *Computer Methods in Biomechanics and Biomedical Engineering: Imaging & Visualization*, 14(1), 2684109. https://doi.org/10.1080/21681163.2026.2684109

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1). https://doi.org/10.1609/aaai.v32i1.11694

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

Hou, D., Wu, Z., Jiang, L., Li, Z., Lin, F., & Yamada, K. D. (2026). Same brain, different prediction: how preprocessing choices undermine EEG decoding reliability. arXiv:2605.07212.

Ingolfsson, T. M., Hersche, M., Wang, X., Kobayashi, N., Cavigelli, L., & Benini, L. (2020). EEG-TCNet: an accurate temporal convolutional network for embedded motor-imagery brain–machine interfaces. In *2020 IEEE International Conference on Systems, Man, and Cybernetics (SMC)* (pp. 2958–2965). https://doi.org/10.1109/SMC42975.2020.9283028

Jayaram, V., & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011. https://doi.org/10.1088/1741-2552/aadea0

Kessler, R., Enge, A., & Skeide, M. A. (2025). How EEG preprocessing shapes decoding performance. *Communications Biology*, 8, 1039. https://doi.org/10.1038/s42003-025-08464-3

Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013. https://doi.org/10.1088/1741-2552/aace8c

Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., Kim, H.-K., Lee, Y.-E., Williamson, J., Fazli, S., & Lee, S.-W. (2019). EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5), giz002. https://doi.org/10.1093/gigascience/giz002

Lucic, M., Kurach, K., Michalski, M., Gelly, S., & Bousquet, O. (2018). Are GANs created equal? A large-scale study. In *Advances in Neural Information Processing Systems*, 31.

Melis, G., Dyer, C., & Blunsom, P. (2018). On the state of the art of evaluation in neural language models. In *International Conference on Learning Representations*.

Musgrave, K., Belongie, S., & Lim, S.-N. (2020). A metric learning reality check. In *Computer Vision – ECCV 2020*, Lecture Notes in Computer Science, vol. 12370 (pp. 681–699). Springer. https://doi.org/10.1007/978-3-030-58595-2_41

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366

Picard, D. (2021). torch.manual_seed(3407) is all you need: on the influence of random seeds in deep learning architectures for computer vision. arXiv:2109.08203.

Rommel, C., Paillard, J., Moreau, T., & Gramfort, A. (2022). Data augmentation for learning predictive models on EEG: a systematic comparison. *Journal of Neural Engineering*, 19(6), 066020. https://doi.org/10.1088/1741-2552/aca220

Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W., & Ball, T. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 38(11), 5391–5420. https://doi.org/10.1002/hbm.23730

Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680. https://doi.org/10.1007/BF01068419

Sculley, D., Snoek, J., Wiltschko, A., & Rahimi, A. (2018). Winner's curse? On pace, progress, and empirical rigor. *ICLR Workshop track*.

Wang, X., Hersche, M., Magno, M., & Benini, L. (2024). MI-BMInet: an efficient convolutional neural network for motor imagery brain–machine interfaces with EEG channel selection. *IEEE Sensors Journal*, 24(6), 8835–8847. https://doi.org/10.1109/JSEN.2024.3353146

Wightman, R., Touvron, H., & Jégou, H. (2021). ResNet strikes back: an improved training procedure in timm. arXiv:2110.00476.

Wimpff, M., Gizzi, L., Zerfowski, J., & Yang, B. (2024). EEG motor imagery decoding: a framework for comparative analysis with channel attention mechanisms. *Journal of Neural Engineering*, 21(3), 036020. https://doi.org/10.1088/1741-2552/ad48b9

Wobbrock, J. O., Findlater, L., Gergle, D., & Higgins, J. J. (2011). The aligned rank transform for nonparametric factorial analyses using only ANOVA procedures. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems* (pp. 143–146). https://doi.org/10.1145/1978942.1978963

