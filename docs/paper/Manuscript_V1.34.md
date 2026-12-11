---
title: "Is a shared training recipe neutral? A preregistered case study of compact motor-imagery EEG decoders under four recipes"
author:

  - Yu Gao (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto; Doctoral Programme in Health Data Science (HEADS), Faculty of Medicine, University of Porto)
  - Yimin Zhang (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto)
  - Ricardo P. M. Cruz (INESC TEC, Faculty of Engineering, University of Porto)
date: "8 December 2026"
---

# Abstract

**Objective.** Compact motor-imagery EEG decoders are often compared under one shared training recipe. In a preregistered case study we asked whether the choice of shared recipe changes such a comparison when one candidate recipe was developed with one of the compared models. **Approach.** EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were trained under four recipes: (R1) the recipe developed with CSOANet, which combines augmentations with label smoothing; (R2) EEGNet's published recipe; (R3) MI-BMInet's; and (R4) R1 without augmentation or label smoothing. Data were Lee2019-MI and Cho2017 (106 subjects, cross-subject); a second preregistered test used Dreyer2023 (86 subjects). **Main results.** As registered, the recipe effect differed across architectures, mostly because R3 often failed with CSOANet-v2, and R1 narrowed EEGNet's lead over CSOANet-v2 by 3.5 points of balanced accuracy (95% confidence interval 2.3–4.7; 1.5–5.6 with runs as clusters). Within subjects, no registered hypothesis was supported. Post hoc, the narrowing came from a crop-and-shift augmentation in R1, applied in training only; without it, the contrast disappeared. The second test confirmed the crop's bias (10.7 points; 7.3–14.2) and R3's failures (25 of 30 runs). Swapping classification heads moved the crop's cost with the head, most strongly in Dreyer2023, where flatten heads lost 14–15 points and global-average heads 4–6. The cost came through the first second after the cue: with windows starting 1 s later, the asymmetry vanished in the main data (0.2 points; −0.9 to 1.4) and fell to 2.5 in Dreyer2023, where EEGNet's accuracy dropped from 86% to 69%. Electro-oculogram channels did not carry it. **Significance.** A shared recipe can favour the model it was developed with through an interaction between an augmentation, the classification head and early, cue-locked signal. Augmentations should be switched off one at a time for every architecture, and the trial window treated as part of the recipe.

**Keywords.** motor imagery; EEG decoding; training recipe; data augmentation; benchmarking; preregistration; compact neural networks; classification head.

# 1 Introduction

Motor-imagery brain–computer interfaces (BCIs) decode imagined movements from the EEG, mostly with compact convolutional networks of roughly 100 k parameters or fewer, because datasets are small and decoders often run in real time on embedded hardware. Comparing such decoders is fragile. Accuracies are modest (about 70–77 % for two classes in most of our conditions) and architectures differ by a few points, which is about the size of the effect of the training recipe (EEGNet moved by 6.2 points across our four registered recipes, most of it, as it turned out, through one augmentation) and of seed-to-seed variation (Supplementary S3). Whether a new decoder is better therefore cannot be judged unless the comparison controls for the recipe.

EEG decoders are compared in one of two ways. Either each model is trained with its published recipe, so that architecture and recipe change together, or all models share one recipe chosen by whoever runs the comparison (Wimpff et al., 2024). A recipe here means everything that is not the model or the data: optimiser, schedule, augmentation and model-selection rule. The shared recipe is presented as the fairer choice, because it removes the proposer's tuning advantage. It assumes, however, that the recipe treats all architectures alike. If it does not, a shared recipe does not remove a bias; it chooses one.

The question is sharpest when the shared recipe was developed together with one of the compared models. That is our situation. The first author developed CSOANet (Gao and Diniz, 2026), a convolutional decoder of about 3 k parameters with an attention module over dilated temporal filters, and CSOANet-v2, a variant for int8 deployment on microcontrollers that is used here. Both were trained with a recipe the first author also developed, R1, which combines several augmentations, including a random crop, with label smoothing. We built the study around this case because it is the one in which a shared recipe is most likely to be biased and least likely to be checked; CSOANet-v2's own accuracy is not the point of the study.

In our four-class pilots (PhysioNet-MI across 105 subjects, and BCI Competition IV 2a within 9 subjects), changing only the recipe moved EEGNet by 6.6–8.7 points and CSOANet-v2 by 2.7; those contrasts included R1's crop (Appendix A). We therefore preregistered a test on two datasets none of the authors had analysed, with the direction of the main contrast and the decision rules set against our own model. We ask three questions:

- **RQ1.** Does the recipe change accuracy?
- **RQ2.** Does the change depend on the architecture, and does a recipe developed with one compared model favour that model?
- **RQ3.** Do pairwise conclusions change with the recipe?

As registered, the recipe changed accuracy and the change depended on the architecture, mostly because one published recipe, R3, often failed to train our model; and R1 favoured our model relative to EEGNet's recipe. Post hoc, we traced the favour shown by R1 to a random crop that shifts the kept segment of each training window, and the interactions involving ShallowConvNet to our implementation, which lacked weight constraints that its original training procedure applied. We report the registered analysis as it was run, then the corrected design, and then a post hoc account of the mechanism: swapping classification heads between two of the architectures indicates that the crop harms classifiers whose weights depend on time position and spares one that averages over time. Varying the start of the trial window shows that the harm comes through the first second after the cue. A preregistered test on an independent dataset confirmed two of the three post hoc conclusions it tested (Section 4.5).

The case is one recipe and one model, and we do not estimate how often shared recipes are biased. What may generalise is the mechanism, which we tested for one crop at one magnitude, and the checks that would have found it.

# 2 Related work

**Compact decoders and how they are compared.** ShallowConvNet (Schirrmeister et al., 2017), EEGNet (Lawhern et al., 2018), MI-BMInet (Wang et al., 2024) and CSOANet (Gao and Diniz, 2026) were each published with their own training recipe. Benchmarking efforts have standardised much of the surrounding pipeline: MOABB (Jayaram and Barachant, 2018; Chevallier et al., 2024; Aristimunha et al., 2026b) fixes datasets and evaluation procedures, braindecode (Aristimunha et al., 2026a) provides reference implementations, and Wimpff et al. (2024) compared channel-attention modules inside one base architecture under a single protocol. SpeechBrain-MOABB (Borra et al., 2024) and a later protocol (Borra et al., 2025) also standardise hyperparameter search and evaluation over several seeds. The training recipe, however, is still chosen by whoever runs the comparison, and none of these efforts checks whether it treats the compared architectures alike.

**Pipeline choices interact with models.** Kessler et al. (2025) varied preprocessing systematically and found that its effect on decoding performance differed between classifiers; Hou et al. (2026) showed that preprocessing choices can flip up to 42 % of single-trial predictions; and Del Pup et al. (2025) found that minimal preprocessing is often as good as elaborate pipelines for deep networks. Rommel et al. (2022) compared 13 augmentations on sleep staging and motor imagery and found that their benefit depends on the task, the transformation and the amount of training data. These studies vary the pipeline for a fixed set of models; they do not ask whether one shared pipeline favours some architectures over others.

**Equal treatment outside EEG.** Elsewhere in machine learning, apparent architectural progress has shrunk once older models received the same tuning effort: in language models (Melis et al., 2018), GANs (Lucic et al., 2018), metric learning (Musgrave et al., 2020) and recommender systems (Ferrari Dacrema et al., 2019). A modern recipe alone raised a 2015 ResNet-50 to the accuracy of later models (Wightman et al., 2021). Random seeds add variance comparable to many reported differences (Henderson et al., 2018; Bouthillier et al., 2021; Picard, 2021), and methods tend to do best under the conditions in which they were developed (Sculley et al., 2018; Dehghani et al., 2021). These studies concern unequal tuning. Our case is subtler: every model is treated equally, but under a recipe developed together with one of them.

**Augmentations that make training and test inputs differ.** In image classification, random cropping and rescaling in training, combined with centre cropping at test, changes the apparent size of objects, and correcting this discrepancy alone improves accuracy (Touvron et al., 2019). In EEG, cropped training (Schirrmeister et al., 2017) avoids the problem by applying the same crops at test and averaging their predictions. Whether such discrepancies affect architectures differently, and can therefore bias comparisons, has not been examined.

# 3 Methods

## 3.1 Design, data and training

Four architectures are each trained under four recipes, with three seeds per cell. Two public datasets, loaded through MOABB 1.7.2 with left- and right-hand trials only, are evaluated across subjects with 5 folds: Lee2019-MI (54 subjects; Lee et al., 2019) and Cho2017 (52 subjects; Cho et al., 2017). This cross-subject evaluation is the confirmatory one (family F1 of the preregistration). A secondary within-subject evaluation (F2: Lee2019-MI, trained on session 1 and tested on session 2, 500 epochs) is summarised in Section 4.1.

Preprocessing is identical for every cell: common-average reference; band-pass 1–40 Hz; resampling to 250 Hz; epoch 0–4 s after the cue (0–3 s for Cho2017); per-channel standardisation estimated on training data. Subjects with fewer than 80 % of the nominal number of trials are excluded (Supplementary S2). Subjects are split into 5 folds with one split seed, and 10 % of each fold's training subjects (about four per dataset) form the validation set used for checkpoint selection. A run whose loss becomes non-finite is retried once with seed + 100; it is flagged as a training failure, for a sensitivity analysis only, if the loss is still non-finite or its training accuracy at the selected checkpoint is ≤ 55 %.

**Architectures** are EEGNet-8,2 (3.8 k parameters for the Lee2019-MI input), ShallowConvNet (105 k), MI-BMInet (6.7 k) and CSOANet-v2 (3.8 k), each with the weight constraints of its implementation under every recipe (Supplementary Table S10.1); our ShallowConvNet had none. Before the confirmatory runs, each baseline was checked against a reference figure on BCI IV 2a, with a tolerance of ±3 points. EEGNet and MI-BMInet passed. ShallowConvNet missed by 5.9 points, because it lacked the max-norm constraints that its original training procedure applied (Schirrmeister et al., 2017). We kept the unconstrained definition, as the letter of our decision rule allowed; that decision turned out to matter (Appendix A; Sections 4.2, 5.5).

**Recipes** are applied identically to every architecture (Table 1). Cross-subject runs use 100 epochs and batch 64 unless a recipe sets its own batch size. R1's crop keeps 90 % of the window at one random offset per batch, moves it to the start and zero-fills the rest; test windows are never cropped (Figure 1). The recipes differ in several components at once; only R1 against R4 isolates one, augmentation and label smoothing together. The *own recipe* of an architecture is the one it was published with: R2 for EEGNet, R3 for MI-BMInet and R1 for CSOANet-v2. Only the last is exact: EEGNet's published 500 epochs were shortened to 100, and R3 was published for a different MI-BMInet configuration (Supplementary S1).

![**Figure 1.** R1's random crop and the three post hoc variants (schematic; synthetic signal, 4-s window). Under R1, a training window keeps 90 % of its samples from a random offset (here the largest, 10 % of the window), shifted to the start, with the last 10 % set to zero; test windows are not cropped. R1ns keeps the segment in place and zeroes the rest; R1ct also crops validation and test windows, at the middle offset; R1nc does not crop.](figs/fig1_crop_schematic_JNE_V1.0.png)

**Table 1.** Training recipes (constant across architectures).

| Recipe | Optimiser / schedule | Loss / augmentation | Model selection | Origin |
|---|---|---|---|---|
| R1 — heavy augmentation | AdamW, lr 1e-3, weight decay 1e-3, cosine to 1e-5 | CE with mixup 0.2 and label smoothing 0.1; Gaussian noise 0.02; circular time shift ±5 samples; random crop 90 % (one offset per batch, shifted to the window start, last 10 % zero-filled; not applied at test); channel dropout 10 % | early stopping on validation accuracy, patience 15 (cross-subject) / 80 (within-subject) | CSOANet 2026 |
| R2 — plain, constant lr | Adam, lr 1e-3, constant | CE, no augmentation | lowest validation loss | EEGNet (Lawhern et al., 2018) |
| R3 — plain, step schedule | Adam, lr 1e-2, ×0.1 at 40 % and 80 % of epochs; batch 16 | CE, no augmentation | lowest validation loss | MI-BMInet (Wang et al., 2024) |
| R4 — R1 without augmentation | as R1 | CE, no augmentation | as R1 | control |

**Outcome and implementation.** The primary outcome is seed-averaged subject-level float32 balanced accuracy. Every model was also evaluated after int8 post-training quantisation, and an equal-budget search (condition T) was run; both are secondary (Supplementary S5, S9). Networks were trained in PyTorch 2.6.0 with mixed precision (autocast with a gradient scaler); data were loaded with MOABB 1.7.2 and MNE 1.11.0. CSOANet-v2 is defined in the CSOANet2026 repository (Code availability). Mixed models were fitted with statsmodels 0.15 and other statistics computed with NumPy and SciPy. Training and analysis scripts were written, and the statistical analyses run, with an AI assistant (Claude, Anthropic) from the authors' specifications; the authors checked the code and every reported number against the result files (Acknowledgements).

## 3.2 Registered analysis

The study was registered on 1 November 2026 (OSF 8st47). Amendments 1 and 2, which freeze the code and add an analysis-plan addendum, were public before the datasets were downloaded on 15 November. Appendix A gives the timeline, the pilots and the baseline check; Supplementary S4 lists every change after the code freeze, none of which alters a hypothesis or threshold.

**Model.** Accuracy (seed-averaged, per subject and cell) is modelled with fixed effects for dataset, architecture, recipe and architecture × recipe, and a random intercept per subject; fixed effects are tested by likelihood-ratio tests. Interaction terms are sum-coded, so each is the double-centred residual of its cell. The smallest effect size of interest (SESOI) is 2 points, fixed at registration; seed variability turned out larger (median subject-level seed SD above 2 points in 13 of 16 cells; Supplementary S3), so the SESOI is a convention, not an estimate of noise.

**Hypotheses.** H1, H2 and H2b are Holm-corrected within the family (Holm, 1979).

- **H1:** recipe main effect.
- **H2:** recipe × architecture interaction.
- **H2b:** per subject, (EEGNet under R2 − under R1) − (CSOANet-v2 under R2 − under R1). Supported only if significant and positive.
- **H3:** each of the 6 architecture pairs under each recipe gets a Bonferroni-adjusted 99.79 % interval. An interval that excludes zero is *better* (for one side); one that includes zero and lies within ±2 is *equivalent*; any other is *inconclusive*. H3 is supported if a pair falls into two different definitive categories under two recipes. Outcome labels (Amendment 1): **A**, support with a sign reversal; **A′**, support only from *equivalent* ↔ *better* changes; **B1**, no support with ≥ 16 of 24 intervals definitive; **B2**, fewer than 8 definitive; otherwise **intermediate**.
- **H4 (secondary):** the H3 classification applied to R1 against condition T, an equal-budget search of 24 configurations per architecture (Supplementary S1), with Kendall's τ between the two orders.

**Own-recipe analysis (secondary).** The own-recipe advantage of an architecture is the interaction residual of its own-recipe cell. If CSOANet-v2's is significantly positive, the result is read as consistent with co-adaptation; if it is equivalent to zero (TOST against ±2; Schuirmann, 1987) and its residual range is the smallest, as robustness; otherwise as unresolved.

## 3.3 Post hoc analyses

Everything in this section was defined after the registered results were known and is exploratory.

**Corrected design.** Two choices in the registered design shaped some of its results (Section 4.2). R1's crop was applied in training but not at test and shifted the kept segment to the window start; we had not examined it before the results. ShallowConvNet lacked the max-norm constraints of its original training procedure; we knew this before the confirmatory runs and kept it. The corrected design replaces R1 by R1nc (R1 without the crop) and ShallowConvNet by ShallowConvNet-MN (max-norm 2.0 on the convolutional filters and 0.5 on the dense layer, as in the original training procedure and the Keras reference); all other cells are the registered runs, and the registered tests are repeated on it. A third source of interaction, CSOANet-v2's failure to train under R3, is not corrected: it arises under a published recipe, although choices of ours contribute to it (R3 was published for a different MI-BMInet configuration, and CSOANet-v2's max-norm of 0.25 is our own; Section 4.4).

**Post hoc runs** (Appendix B) are all cross-subject, with the registered folds and seeds. Follow-up runs supplied the corrected cells, two variants of the crop (R1ct, R1ns) and a variant of R2 (R2va). After the independent test (Section 3.4), we ran a head swap (EEGNet with a global-average head, and CSOANet-v2 with a flatten-and-dense head, each under R1 and R1nc); an occlusion analysis of retained models, in which each 0.5-s segment of the test window and each scalp region was set to zero in turn; diagnostic runs for the training failures under R3; and R5, the recipe published with EEG Conformer (Song et al., 2023), a model not compared here. After a further internal review, we repeated the head swap on Dreyer2023, retrained on trial windows starting 0.5 s and 1 s after the cue, and decoded the EOG and EMG channels of Dreyer2023.

**Training runs as clusters.** All test subjects of a cross-subject fold are scored by the same networks, so their errors are correlated within each dataset × fold cluster (10 clusters), and the registered model, with a subject intercept only, is anti-conservative. H1 and H2 are therefore also fitted with crossed random effects for subject and training run. Single contrasts are tested with a wild cluster bootstrap over the 10 clusters (Cameron et al., 2008; Webb, 2023), whose 95 % interval is obtained by inverting the test, so p and interval always agree. The H3 categories are also computed with cluster intervals and t(9) critical values. The main tests are repeated on the logit scale; the percentage scale is primary, as registered. Exploratory contrasts are Holm-adjusted within families defined by question; we give unadjusted intervals and state where a conclusion does not survive adjustment (Appendix C).

## 3.4 Independent test

After the analyses of the corrected design, we preregistered a test of the three non-neutralities on Dreyer2023 (Dreyer et al., 2023), a left/right-hand motor-imagery dataset with 87 participants and 27 EEG channels (Amendments 3 and 4). On 28 November 2026, the driver and analysis were frozen (tag v2.2-independent-frozen), Amendment 4 was made public, and only then was the dataset downloaded (Table A1). The amendments declare that the two authors of the study at that time had not accessed the dataset; the third author, who joined on that day, has confirmed the same. The test used the corrected design with five recipes (R1, R1nc, R2, R3 and R4), 10 cross-subject folds and three subject splits with one training seed each (600 runs), with the preprocessing, exclusion rule and failure flag of the main study and a 0–5 s window. The three primary hypotheses were Holm-adjusted together:

- **HA.** Removing the crop widens EEGNet's lead over CSOANet-v2 (the change in the EEGNet − CSOANet-v2 difference from R1 to R1nc is positive).
- **HB.** Relative to R4, R1nc costs ShallowConvNet-MN more than the mean of the other three architectures.
- **HC.** Relative to R4, R3 costs CSOANet-v2 more than the mean of the other three architectures.

The rest of the corrected design was examined by an equivalence analysis of the nine 2 × 2 contrasts among EEGNet, MI-BMInet and CSOANet-v2 and the recipes R1nc, R2 and R4 (two one-sided tests against the SESOI), reported without a single decision. Estimates are means over the three splits with a conservative standard error and t(9) critical values; the registered power for HA, HB and HC was 0.89, 0.56 and 0.95 (Appendix C).

# 4 Results

## 4.1 Registered analysis

The cross-subject evaluation comprised 106 subjects and 480 runs. Forty-one runs, all under R3, were flagged as training failures: all 30 ShallowConvNet runs, which reached a non-finite loss after 12–34 epochs (also after the registered retry; the checkpoints selected before that point had training accuracies of 71–83 %, so the runs were scored), and 11 CSOANet-v2 runs that failed to learn.

![**Figure 2.** Subject-level float32 balanced accuracy in each architecture × recipe cell of the cross-subject evaluation (○ Lee2019-MI, △ Cho2017; N = 106). Black: cell mean with 95 % CI; dashed line: chance; framed panels: own-recipe cells; filled markers: the subject's cell contains a flagged run.](figs/fig2_cells_JNE_V1.0.png)

**H1 and H2** were supported. The recipe changed accuracy (χ²(3) = 160.5, Holm p = 2.9 × 10⁻³⁴), and the change depended on the architecture (χ²(9) = 414.7, Holm p = 3.0 × 10⁻⁸³). R1 was the worst recipe for every baseline, and R3 for CSOANet-v2 (Table 2; Figure 3, top).

**H2b** was supported: from R1 to R2, EEGNet gained 5.29 points and CSOANet-v2 1.79, so c̄ = 3.50 (95 % CI 2.29, 4.71; Holm p = 9.8 × 10⁻⁸; Figure 4, left).

**Own recipe.** CSOANet-v2's own-recipe residual was 3.55 (3.03, 4.07), so the registered reading is "consistent with co-adaptation".

**H3** was supported with outcome A′: 20 of 24 intervals were definitive, and the one definitive change was EEGNet − MI-BMInet, *better* for MI-BMInet under R1 (−2.62) and *equivalent* under the other recipes (Table 3, first letter). No pair reversed; by the registered rules, A′ is not described as a change of ranking.

**H4.** Condition T changed one definitive category, the same pair as in H3, with no reversal and the same order of the four architectures (τ = 1). int8 quantisation and the registered sensitivity analyses left every decision unchanged (Appendix D.1).

**Within subjects** (Lee2019-MI, 54 subjects), no registered hypothesis reached significance, H2 only narrowly: H1 χ²(3) = 7.6 (Holm p = 0.11), H2 χ²(9) = 20.2 (Holm p = 0.0501) and H2b c̄ = 0.78 (−3.05, 4.62). The order of the architectures differed from the cross-subject one: CSOANet-v2 had the highest cell mean under three recipes (Appendix D.1). The rest of this section concerns the cross-subject evaluation.

**Table 2.** Cell means, cross-subject evaluation, float32 (%). Registered: R1–R4 for the four registered architectures (own-recipe cells in bold). Post hoc: R1ct, R1ns, R1nc, R2va, R5 and ShallowConvNet-MN (Appendix B). The corrected design uses R1nc, R2, R3, R4 and ShallowConvNet-MN. — = not run.

| | R1 | R1ct | R1ns | R1nc | R2 | R2va | R3 | R4 | R5 |
|:------------------|:------|:------|:------|:------|:------|:------|:------|:------|:------|
| EEGNet | 70.6 | 73.9 | 75.1 | 76.5 | **75.9** | 77.4 | 76.6 | 76.8 | 75.6 |
| ShallowConvNet | 69.8 | 70.5 | 71.3 | 73.8 | 71.9 | 74.4 | 71.6 | 74.4 | — |
| ShallowConvNet-MN | 69.7 | — | — | 73.6 | 75.3 | — | 76.0 | 75.4 | 75.3 |
| MI-BMInet | 73.2 | 74.8 | 75.5 | 77.0 | 76.1 | 77.2 | **76.9** | 76.6 | 76.1 |
| CSOANet-v2 | **69.1** | 70.2 | 69.8 | 70.2 | 70.9 | 71.6 | 59.3 | 70.1 | 70.2 |

![**Figure 3.** Cell means of the cross-subject evaluation (left) and interaction residuals of the 4 × 4 table (right; framed: own-recipe cells). Top: as registered. Bottom: corrected design (post hoc), with R1nc (R1 without the crop) and ShallowConvNet with max-norm constraints; all other cells are the registered runs.](figs/fig3_registered_vs_corrected_JNE_V1.0.png)

![**Figure 4.** Per-subject H2b contrast c[s] (circles Lee2019-MI, triangles Cho2017) with the registered R1 (left) and with R1nc in its place (right, post hoc). Diamonds: mean with wild cluster bootstrap 95 % CI (post hoc; the registered interval for the left contrast is 2.29 to 4.71). Shaded band: ±2-point SESOI.](figs/fig4_h2b_JNE_V1.0.png)

**Table 3.** Pairwise categories and raw mean differences (points), cross-subject evaluation, float32. First letter: registered category (subjects independent, 99.79 % intervals). Second letter: post hoc category with training-run clusters (random intercept per dataset × fold, t(9), Bonferroni over 24 intervals; interval centres differ from the raw means by at most 0.12). A = first better, B = second better, E = equivalent within ±2 points, I = inconclusive. Registered design: 20 of 24 definitive as registered (A′), 13 with clusters (intermediate). Corrected design (post hoc): 18 (B1) and 14 (intermediate); no definitive category change under either standard.

| Pair | R1 | R2 | R3 | R4 |
|:----------------------------|:-----------|:-----------|:-----------|:-----------|
| ***Registered*** | | | | |
| EEGNet − ShallowConvNet | I / I +0.79 | A / A +4.05 | A / A +4.98 | A / I +2.46 |
| EEGNet − MI-BMInet | B / I −2.62 | E / I −0.18 | E / I −0.33 | E / E +0.25 |
| EEGNet − CSOANet-v2 | I / I +1.49 | A / A +4.99 | A / A +17.30 | A / A +6.70 |
| ShallowConvNet − MI-BMInet | B / I −3.41 | B / B −4.23 | B / B −5.30 | B / I −2.21 |
| ShallowConvNet − CSOANet-v2 | I / I +0.70 | I / I +0.94 | A / A +12.33 | A / I +4.24 |
| MI-BMInet − CSOANet-v2 | A / A +4.12 | A / A +5.17 | A / A +17.63 | A / A +6.45 |
| ***Corrected*** | *R1nc* | *R2* | *R3* | *R4* |
| EEGNet − ShallowConvNet-MN | A / I +2.87 | I / I +0.56 | I / I +0.58 | I / I +1.45 |
| EEGNet − MI-BMInet | E / I −0.50 | E / I −0.18 | E / I −0.33 | E / E +0.25 |
| EEGNet − CSOANet-v2 | A / A +6.28 | A / A +4.99 | A / A +17.30 | A / A +6.70 |
| ShallowConvNet-MN − MI-BMInet | B / B −3.37 | I / I −0.74 | I / I −0.91 | I / I −1.21 |
| ShallowConvNet-MN − CSOANet-v2 | A / A +3.41 | A / A +4.43 | A / A +16.72 | A / A +5.25 |
| MI-BMInet − CSOANet-v2 | A / A +6.78 | A / A +5.17 | A / A +17.63 | A / A +6.45 |

## 4.2 What produced the registered effects

All results from here to Section 4.4 are post hoc.

**Shared training runs and the R3 cell.** With crossed subject and training-run effects, the registered tests fall to χ²(3) = 29.1 and χ²(9) = 95.3 (both p < 10⁻⁵; logit 31.9 and 75.4). Most of the interaction comes from one cell: CSOANet-v2's residual under R3 is −6.69, and without R3 the interaction falls to χ²(6) = 21.0 (Table 4). H2b's interval becomes (1.45, 5.63) (p = 0.002; logit 0.22; 0.11, 0.33), and that of CSOANet-v2's own-recipe residual (2.44, 4.68). The raw means do not support co-adaptation, however: CSOANet-v2's best recipe was R2, not R1, and its residual under R1 is raised by its residual under R3, since residuals in a row sum to zero. The same cell inflates MI-BMInet's own-recipe residual (2.60), because R3 is its own recipe. With t(9) critical values for the ten clusters, only 13 of 24 H3 intervals stayed definitive, the registered change was lost, and the outcome became intermediate (Table 3, second letter).

**The crop.** Switching off only the crop (R1nc − R1) raised every baseline: EEGNet by 5.86 (3.64, 8.08), ShallowConvNet by 3.98 (2.56, 5.36) and MI-BMInet by 3.74 (2.02, 5.45). CSOANet-v2 changed by 1.07 (−0.05, 2.25). R1nc was within 0.6 points of R4 for every registered architecture (Table 2). Removing the crop widened EEGNet's lead over CSOANet-v2 by 4.78 points (2.75, 7.01; logit 0.26, 0.13 to 0.39). In the crop family of five contrasts, the three baseline effects and the gap change survive Holm adjustment; CSOANet-v2's does not (p = 0.062). The crop also accounts for the one registered H3 change (EEGNet − MI-BMInet: −2.62 under R1, −0.50 under R1nc). Two variants of the crop indicate that, for EEGNet and MI-BMInet, most of the harm comes from moving the kept segment in time, which misaligns time-locked information between training and test; for ShallowConvNet, about a third does (Appendix D.2). On PhysioNet-MI (two seeds), removing the crop raised every architecture by 2.3–3.7 points, and the EEGNet − CSOANet-v2 gap changed by 1.20 (−3.68, 6.08; 5 clusters).

**ShallowConvNet's constraints.** Adding the max-norm constraints changed nothing under R1 (−0.10; −0.71, 0.47) or R1nc (−0.20; −0.87, 0.49), and raised ShallowConvNet by 1.01 (0.35, 1.64) under R4, 3.48 (1.85, 4.99) under R2 and 4.39 (2.50, 6.22) under R3; all three survive Holm adjustment within the family of five. Under R2, the constraints moved the selected checkpoint from a median epoch of 6.5 to 64: R2 selects the checkpoint with the lowest validation loss, which the unconstrained network reached after a few epochs. Under R3, the non-finite losses were half-precision overflow: they disappeared with the constraints and in full precision (Appendix D.3). With the constraints, ShallowConvNet was no longer behind EEGNet and MI-BMInet under R2, R3 and R4 (Table 3).

**Corrected design.** With R1nc in place of R1 and ShallowConvNet-MN in place of ShallowConvNet (Table 2; Figure 3, bottom):

- **H1 and H2** remained significant with crossed effects (χ²(3) = 14.6, p = 0.002; χ²(9) = 99.5, p = 2 × 10⁻¹⁷; logit 11.1 and 74.4). The interaction did not shrink (95.3 as registered), because CSOANet-v2's failure under R3, which the corrections do not touch, dominates it in every design (Table 4). Without R3, the interaction fell from χ²(6) = 21.0 as registered to 9.9 when only the crop was removed, and was 10.2 with the constraints added: the crop produced the interaction among R1, R2 and R4, and the constraints changed which architecture carried the interaction, not its size. With ten clusters, a non-significant test shows only that nothing was detected.
- **H3.** With subjects treated as independent, as registered, 18 of 24 intervals were definitive and no pair moved between definitive categories (outcome B1); with t(9) cluster intervals, 14 were definitive, still with no definitive change (**intermediate**; Table 3). CSOANet-v2 was behind every other architecture under every recipe, and EEGNet and MI-BMInet were never distinguishable.
- **H2b** was no longer positive. On the percentage scale it was −1.29 (−2.23, −0.34; p = 0.015; −2.43 to −0.15 with the subject-level standard error). On the logit scale it was −0.04 (−0.11, 0.05; p = 0.34). The registered effect disappeared; whether it changed direction depends on the scale, and the estimate is smaller than the 2-point SESOI.
- **Own recipe.** CSOANet-v2's own-recipe residual was 2.20 (1.15, 3.26), carried by its R3 cell (0.01; −0.44, 0.47 without R3). MI-BMInet's was 2.03 (0.90, 3.13), inflated by the same cell, and EEGNet's −1.15 (−1.61, −0.65), or −0.52 (−0.81, −0.23) without R3.

**Table 4.** Recipe × architecture interaction (H2) in four versions of the cross-subject design: likelihood-ratio χ² with crossed subject and training-run effects, percentage scale (logit scale in parentheses). First row: registered design; last row: corrected design. Post hoc.

| R1 variant | ShallowConvNet | With R3, χ²(9) | Without R3, χ²(6) |
|---|---|---:|---:|
| R1 (with crop) | unconstrained | 95.3 (75.4) | 21.0 (15.5); p = 0.002 |
| R1 (with crop) | max-norm | 109.1 (84.5) | 23.5 (18.1); p = 0.0006 |
| R1nc (no crop) | unconstrained | 82.7 (61.8) | 9.9 (4.9); p = 0.13 |
| R1nc (no crop) | max-norm | 99.5 (74.4) | 10.2 (8.2); p = 0.11 |

*All tests with R3 have p < 10⁻¹⁰.*

## 4.3 Why the crop spared CSOANet-v2

The crop moves the informative part of a training window by up to 10 % of its length relative to test. CSOANet-v2 ends in a global average over time before its classifier, so a shift changes little of what the classifier sees; EEGNet, ShallowConvNet and MI-BMInet end in layers whose weights depend on the time position (Table 5). We tested this explanation by swapping the heads (Figure 5b).

**Table 5.** Classification heads of the four architectures and of the two models with swapped heads (study implementations). A head whose weights depend on the time position is sensitive to where in the window a signal lies; a head that averages over time is not.

| Model | Last feature map | Classification head | Weights depend on time position |
|---|---|---|---|
| EEGNet-8,2 | 16 maps × T/32 time steps | flatten → linear | yes |
| ShallowConvNet(-MN) | 40 maps × pooled time steps | convolution spanning all pooled time steps (equivalent to flatten → linear) | yes |
| MI-BMInet | 32 maps × T/64 time steps | flatten → linear | yes |
| CSOANet-v2 | maps × remaining time steps | global average over time and space → linear | no |
| EEGNet-GAP (swapped) | as EEGNet | global average over time and space → linear | no |
| CSOANet-v2-flat (swapped) | as CSOANet-v2 | flatten → linear | yes |

**Head swap.** The crop's cost followed the head. With a global-average head, EEGNet lost 1.90 points to the crop (1.11, 2.65) instead of 5.86, a change of −3.95 (−5.89, −2.13; p = 0.0009). With a flatten head, CSOANet-v2 lost 3.83 (2.36, 5.34) instead of 1.07, a change of +2.76 (1.94, 3.56; p = 0.0002). Both survive Holm adjustment as a family of two and point the same way in each dataset, and none of the 120 runs was flagged (Supplementary S9.18). On the logit scale the changes were −0.24 (−0.36, −0.12) and +0.15 (0.08, 0.23). With the same head, the crop cost the two architectures similar amounts: the costs differed by 0.83 points (−0.36, 2.03) with global-average heads and by 2.02 (0.36, 3.83) with flatten heads. The head is the main reason for the asymmetry but not the only one: EEGNet with a global-average head still lost 1.90 points, and ShallowConvNet, whose classifier is also position-dependent, recovered least when the shift was removed (Appendix D.2). The heads also changed accuracy without the crop: under R1nc, CSOANet-v2 reached 75.7 % with a flatten head instead of 70.2 %, and EEGNet 71.3 % with a global-average head instead of 76.5 %. Two consequences follow. With a flatten head, CSOANet-v2 was within 0.8 points of EEGNet, so most of the accuracy difference between these two architectures in this study is a difference between heads. And across the six models the crop's cost rose with accuracy without the crop, so the swap does not separate the head itself from how much a model learns from the part of the window that the crop moves; only two of the four architectures were swapped.

**What the models use.** Occlusion (Figure 5a) showed that in three of the four datasets the first 0.5 s after the cue carried more information than any later segment: setting it to zero cost 16.2 points on average over the four architectures in Dreyer2023, 10.7 in PhysioNet-MI and 10.1 in Lee2019-MI; in Cho2017 the most informative segment was 0.5–1 s (10.4 points). Over the scalp, the central and temporal channels mattered most in Lee2019-MI and Cho2017 (13.9 and 11.4 points), as expected for motor imagery, but in Dreyer2023 the parietal channels did (16.9 points; frontal 2.0). In Dreyer2023, CSOANet-v2 relied less on the first segment than the other architectures (5.3 points against 17.5–22.6).

The first 0.5 s precedes most of the event-related desynchronisation that motor imagery produces (Pfurtscheller and Lopes da Silva, 1999), so much of what the models used there may have been evoked by the cue rather than produced by imagery, although we have not established its origin. It is also where the crop does most harm, because it lies within the 10 % of the window that the crop moves or removes. The crop's effect on the EEGNet − CSOANet-v2 gap followed the difference between the two models in their reliance on the most sensitive early segment: Dreyer2023 (19.3 against 5.3 points; gap effect 10.7), Lee2019-MI (12.2 against 4.8; 5.8), Cho2017, where that segment is 0.5–1 s (14.0 against 3.7; 3.7), and PhysioNet-MI (13.8 against 12.1; 1.2). This is a description, not a test: there are four datasets, the occluded models were trained under different recipes in different datasets (Figure 5), occlusion creates inputs unlike any seen in training, and occluding one segment cannot tell absent information in the others from redundant information.

**Head swap in the independent dataset.** We repeated the swap on Dreyer2023 (folds of split 0, one seed, 40 runs; Figure 5b). The crop cost EEGNet 15.23 points (13.35, 17.19) with its flatten head and 6.00 (4.39, 7.60) with a global-average head, a change of −9.24 (−12.01, −6.78); it cost CSOANet-v2 4.37 (2.12, 6.52) with its global-average head and 14.13 (12.43, 15.84) with a flatten head, a change of +9.76 (6.24, 13.39). On the logit scale the changes were −0.76 (−0.91, −0.61) and +0.83 (0.70, 0.97). With the same head, the costs of the two architectures did not differ detectably (1.63; −0.66, 3.83 with global-average heads, and 1.10; −0.08, 2.35 with flatten heads). Accuracy without the crop followed the head as well: 85.6 % and 85.2 % for the two models with flatten heads, 74.0 % and 72.2 % for the two with global-average heads. In this dataset, the comparison between the two architectures is a comparison between their heads.

**Window start.** If the crop acts on early, time-locked signal, its cost should fall when the window starts later. We retrained EEGNet and CSOANet-v2, with original and swapped heads, under R1 and R1nc on windows starting 0.5 s and 1 s after the cue (Figure 6a). In the main data, EEGNet's cost fell from 5.86 to 2.46 (1.25, 3.76) and 0.16 (−0.62, 1.06), and the crop's effect on the EEGNet − CSOANet-v2 gap from 4.78 to 2.00 (0.97, 3.06) and 0.18 (−0.91, 1.35). In Dreyer2023 (original heads), EEGNet's cost fell from 15.23 to 3.60 (2.11, 5.05) and 2.33 (1.26, 3.49), and the gap effect from 10.86 to 2.32 (0.22, 4.24) and 2.53 (1.13, 3.98). Most of the crop's bias therefore came through the first second after the cue; in Dreyer2023 a smaller bias remained. Accuracy without the crop fell too. From the full window to a start at 1 s, EEGNet lost 7.41 points in the main data (3.92, 10.87) and 16.35 in Dreyer2023 (14.38, 18.41; from 85.6 % to 69.3 %), and CSOANet-v2 3.28 (1.72, 4.87) and 6.20 (3.74, 8.67), so EEGNet's lead under R1nc shrank from 6.28 to 2.14 points (1.46, 2.97) and from 13.40 to 3.24 (1.79, 4.62). One model did not follow the pattern fully: with a flatten head, CSOANet-v2 still lost 1.24 points to the crop (0.53, 1.86) at 1 s in the main data.

**Is the early information ocular?** Dreyer2023 includes three EOG and two EMG channels, which the study had not used. With a shrinkage linear discriminant on binned amplitudes and log-variance, trained across subjects with the folds of split 0, the first 0.5 s gave 63.1 % (60.9, 65.3) from the 27 EEG channels, 52.6 % (48.9, 56.1) from the EOG channels and 49.2 % from the EMG channels (Figure 6b); from the whole window, the EOG channels reached 52.3 % (50.3, 54.2). Later EEG segments gave 55–58 % each. Eye and muscle activity recorded by these channels therefore does not account for the early information, although a linear classifier bounds only what is linearly available. Whether that information is an evoked response to the cue or early activity related to imagery, we cannot say.

![**Figure 5.** Mechanism of the crop's asymmetry (post hoc). (a) Drop in balanced accuracy when one 0.5-s segment of the test window is set to zero, by segment centre, for models trained without the crop (Dreyer2023: R4; Lee2019-MI and Cho2017: R2va, and R4 for ShallowConvNet-MN; PhysioNet-MI: R1nc). Shaded bands: 95 % intervals over the retained models. (b) Cost of the crop (R1nc − R1) with the original and swapped (*) classification heads, in the main datasets and in Dreyer2023 (wild cluster bootstrap 95 % CIs).](figs/fig5_mechanism_JNE_V1.1.png)

![**Figure 6.** The first second after the cue (post hoc). (a) Cost of the crop (R1nc − R1) for trial windows starting 0, 0.5 and 1 s after the cue; filled markers, flatten heads; open markers, global-average heads (wild cluster bootstrap 95 % CIs). (b) Balanced accuracy of a linear classifier trained across subjects on single 0.5-s segments of the EEG, EOG and EMG channels of Dreyer2023 (95 % CIs with folds as clusters; dotted line, chance).](figs/fig6_window_eog_JNE_V1.0.png)

## 4.4 Other non-neutralities

**R3 and CSOANet-v2.** R3 uses Adam at a learning rate of 10⁻², ten times that of the other recipes. We count a run as failed when its test accuracy is at or below 55 %, in the main data and the independent test alike, and give the registered flag (training accuracy ≤ 55 %) beside it. Across subjects, 14 of CSOANet-v2's 30 runs under R3 failed (11 flagged): 10 of 15 in Lee2019-MI and 4 of 15 in Cho2017, where 7 more learned only partly (test accuracy 56–61 %). The 9 runs that learned fully were 1.0 points below R4 on average, so the mean contrast mixes two populations and the failure rate describes the effect better: relative to R4, CSOANet-v2 lost 11.08 points more under R3 than the mean of the other three architectures (−15.78, −6.48; Holm p = 0.004). The failure did not occur within subjects, where CSOANet-v2 had the highest cell mean under R3 (66.1 %), or in the cross-subject PhysioNet-MI pilot (Supplementary S3, S7.1). Diagnostic runs showed an early collapse to a constant output, which any one of four changes to R3 (a lower learning rate, a warm-up, a larger batch or a looser max-norm) removed in Lee2019-MI and reduced in Cho2017. Mixed precision was not the cause: in full precision, 9 of the 15 Lee2019-MI runs failed, though not the same runs (Appendix D.3). In the independent test, 25 of 30 runs failed by the same criterion (Section 4.5).

**R1's other augmentations and ShallowConvNet-MN.** Without the crop, R1 still combines mixup, noise, time shift, channel dropout and label smoothing, and R4 differs from R1nc in nothing else. Relative to R4, R1nc changed EEGNet by −0.35, MI-BMInet by +0.40 and CSOANet-v2 by +0.07 points, but ShallowConvNet-MN by −1.77 (−3.00, −0.60). Its change differed from the mean of the other three by −1.81 (−3.05, −0.62; Holm p = 0.010 within the family of two). The effect appears only with the constraints (R1nc − R4 was −0.56 for the unconstrained ShallowConvNet), so it is a dependence among augmentation, weight constraint and architecture. It is smaller than the 2-point SESOI, which augmentation is responsible is not known, and the independent test was inconclusive about it (Section 4.5).

**R2's checkpoint rule.** Selecting R2's checkpoint by validation accuracy instead of validation loss raised the four architectures by 1.45 points on average (0.27, 2.73; Appendix D.4).

**An independently developed recipe (R5).** None of the 120 runs under R5 failed. Cell means were 75.6 % for EEGNet, 75.3 % for ShallowConvNet-MN, 76.1 % for MI-BMInet and 70.2 % for CSOANet-v2. Relative to R4, R5 changed EEGNet by −1.24 points (−2.69, 0.07), MI-BMInet by −0.49 (−1.51, 0.56), ShallowConvNet-MN by −0.10 (−1.12, 0.95) and CSOANet-v2 by +0.05 (−1.12, 1.22). No architecture's change differed detectably from the mean of the other three (largest: EEGNet's, −1.06; −2.81, 0.40; Holm p = 0.67). EEGNet's lead over CSOANet-v2 was 5.41 points (3.01, 7.49) against 6.70 under R4, a change of −1.29 (−3.13, 0.49). At the Bonferroni level of Table 3, the other three architectures were each ahead of CSOANet-v2 by 5.1–5.9 points, with subjects or training runs as clusters, and were not distinguishable from one another. R5 thus reproduced the ordering of the corrected design but did not show neutrality: the intervals for EEGNet's change, for its difference from the other three and for the change in its lead over CSOANet-v2 all reach beyond −2 points.

## 4.5 Independent test

All 600 runs completed. One subject had too few trials and was excluded, leaving 86. Two of the three primary hypotheses were supported (Table 6; Figure 7). Removing the crop widened EEGNet's lead over CSOANet-v2 by 10.73 points (7.28, 14.18; Holm p = 0.0001), and relative to R4, R3 cost CSOANet-v2 20.01 points more than the other three architectures (−26.07, −13.96; Holm p = 0.0001); 25 of its 30 runs under R3 failed, and these were the only flagged runs. Both effects were similar in the three splits and held on the logit scale. HB was inconclusive: relative to R4, R1nc cost ShallowConvNet-MN 0.80 points more than the others (−2.15, 0.54; Holm p = 0.21), an estimate compatible with the main-data one (−1.81) and, like it, smaller than the SESOI (90 % interval −1.89 to 0.29).

The crop lowered every architecture, by more than in the main datasets: EEGNet by 14.61 points (71.1 % under R1, 85.7 % under R1nc), MI-BMInet by 7.13, ShallowConvNet-MN by 6.41 and CSOANet-v2 by 3.88. The registered H2b contrast, computed post hoc on these data, was +7.50 (3.62, 11.38) with the crop and −3.23 (−6.94, 0.48) against R1nc, the same pattern as in the main data (+3.50 and −1.29). Without the crop, EEGNet, MI-BMInet and ShallowConvNet-MN reached 84–87 % under every recipe, including R3, and CSOANet-v2 72–76 % outside R3 (Table D1).

The equivalence analysis was uninformative: of the nine neutrality contrasts, one was equivalent within ±2 points, two had 95 % intervals excluding zero and six were neither, because the standard errors were larger than those assumed from the main data (Appendix D.5). The two contrasts whose intervals excluded zero concerned R2 against R4: relative to R4, R2 favoured CSOANet-v2 by 3.44 points (0.05, 6.83) against EEGNet and by 4.58 (0.23, 8.94) against MI-BMInet. These are two of nine unadjusted contrasts, neither is significant on the logit scale, and the main data show the same direction with smaller size (1.71 and 1.28; Table 3). With training-run clusters, 11, 13 and 11 of the 24 pairwise conclusions were definitive in the three splits.

**Table 6.** Independent test (Dreyer2023, 86 subjects, three subject splits; percentage points). Estimates are means over splits; 95 % CIs use the conservative standard error (t, 9 df). Primary hypotheses are Holm-adjusted together; the per-architecture effects are descriptive.

| Contrast | Predicted | Estimate | 95 % CI | Splits 0 / 1 / 2 | Holm p | Decision |
|---|---|---:|---|---|---:|---|
| HA: (EEGNet − CSOANet-v2), R1nc minus R1 | > 0 | +10.73 | 7.28, 14.18 | +10.86 / +9.85 / +11.48 | 0.0001 | supported |
| HB: ShallowConvNet-MN (R1nc − R4) minus others | < 0 | −0.80 | −2.15, 0.54 | −0.49 / −1.07 / −0.84 | 0.21 | inconclusive |
| HC: CSOANet-v2 (R3 − R4) minus others | < 0 | −20.01 | −26.07, −13.96 | −20.68 / −18.03 / −21.34 | 0.0001 | supported |
| R1nc − R1, EEGNet | | +14.61 | 11.74, 17.48 | +15.23 / +13.72 / +14.89 | | |
| R1nc − R1, ShallowConvNet-MN | | +6.41 | 4.21, 8.61 | +6.61 / +6.94 / +5.67 | | |
| R1nc − R1, MI-BMInet | | +7.13 | 5.60, 8.66 | +6.71 / +7.26 / +7.42 | | |
| R1nc − R1, CSOANet-v2 | | +3.88 | 1.59, 6.17 | +4.37 / +3.88 / +3.41 | | |
| R3 − R4, CSOANet-v2 | | −19.04 | −25.31, −12.78 | −19.54 / −17.22 / −20.37 | | |

![**Figure 7.** Independent test (Dreyer2023): the estimates of Table 6 with 95 % CIs (diamonds and bars) and the three subject splits (circles). Top: the three registered hypotheses. Bottom: effects by architecture (descriptive). Shaded band: ±2-point SESOI.](figs/fig7_independent_JNE_V1.0.png)

# 5 Discussion

## 5.1 Was the shared recipe neutral?

As registered, no: the recipe developed with our model narrowed that model's gap to EEGNet by 3.5 points relative to a published recipe, and the interval stays clear of zero when shared training runs are taken into account. The registered interaction, however, was dominated by a different non-neutrality: a published recipe, R3, often failed to train our model. Post hoc, the narrowing came from a defect in R1, a crop that shifts the kept segment in training only: without it, the H2b contrast disappeared (−1.3 points; −0.04 on the logit scale). The independent test confirmed both effects that concern our own model, with larger sizes (10.7 points for the crop; under R3, 25 of 30 runs failed, against 14 of 30). It was inconclusive about the small effect against the constrained ShallowConvNet and could not show that the rest of the design is neutral; nor could R5, a recipe developed independently of all four models, although it reproduced the corrected ordering.

The broader point is how the bias arose. The defect was in the recipe developed with one of the compared models, and that model was the one least harmed by it, because its classification head averages over time; nothing in that model's own results revealed it. We suggest, as a hypothesis, that such defects are least likely to be noticed in the recipe a model was developed with.

## 5.2 The crop, the classification head and the first second

The head swap supports a mechanism for the crop's asymmetry: the same augmentation cost a flatten head 3.8–5.9 points and a global-average head 1.1–1.9, whichever of the two architectures carried the head. The swap gave the same result, more than twice as large, in Dreyer2023, and the window-start runs locate the effect: the crop harms a flatten head because that head uses signal locked to the first second after the cue, which the crop displaces. Convolutional networks are known not to be invariant to translation, and their later layers can use absolute position (Zhang, 2019; Azulay and Weiss, 2019; Kayhan and van Gemert, 2020); a flatten-and-dense head makes that use explicit. These results are post hoc, and they do not show that the head matters apart from that early signal. We therefore offer as a hypothesis, not a finding, that augmentations which move the signal in time relative to test (a random crop with offset, a time shift, a rearrangement of segments) are not neutral between architectures with different heads when the window contains time-locked signal. We tested one crop at one magnitude; R1nc keeps a circular shift of up to 5 samples (0.5 % of the Lee2019-MI window), under which we saw no comparable effect. Three of the four architectures compared here end in a flatten-and-dense layer. A train/test consistency check would have caught only part of the effect (Appendix D.2). The check that found the defect here is to switch each augmentation off, one at a time, for every compared architecture, not only for the proposed one.

The occlusion results suggest why the effect varied between datasets (1.2 points on PhysioNet-MI, 4.8 in Lee2019-MI and Cho2017, 10.7 on Dreyer2023): the models relied heavily on the first 0.5 s after the cue, which the crop moves or removes, and how heavily differed by dataset and architecture. This concerns any decoder trained on such windows. Starting the window 1 s after the cue cost EEGNet 16 points on Dreyer2023 and 7 in the main data and cut its lead over CSOANet-v2 to 2–3 points, so the 84–87 % reached on Dreyer2023, and much of the difference between flatten and global-average heads, rest on the first second. The EOG channels do not explain that signal, and we do not know what it is. The trial window is therefore a recipe decision that can favour some architectures, and a benchmark that reports one window cannot tell a better decoder of imagery from a better detector of cue-locked activity.

## 5.3 The training run as a unit of uncertainty

The registered H3 result held when subjects were treated as independent and was lost under the small-sample correction for ten clusters; the same correction moved the corrected design from B1 to intermediate. That cross-validation estimates are correlated and their naive variances too small is well known (Nadeau and Bengio, 2003; Bengio and Grandvalet, 2004). Cross-subject EEG benchmarks add a specific source: all test subjects of a fold are scored by one trained network, and in a pairwise difference the subject variance cancels while this training-run component does not. Intervals that treat subjects as independent are therefore too narrow, and so were the registered power calculations (Supplementary S8). With only ten clusters, the cluster-robust standard error is itself noisy (Appendix C), and the clusters are not independent, since two folds of one dataset share about three quarters of their training subjects; repeated splits reduce this, and the independent test used three.

## 5.4 Conflict of interest and the earlier CSOANet study

The first author developed CSOANet and R1; the other authors were not involved in either. To limit the influence of this interest, we registered the direction of H2b and all thresholds in advance, included two recipes published by others, and made the own-recipe rules asymmetric against our model. CSOANet-v2 had the lowest mean under every recipe in the cross-subject evaluation, registered or corrected; within subjects it had the highest under three recipes (Section 4.1).

The crop implementation comes from the code of the original CSOANet study (Gao and Diniz, 2026). Re-reading that code, we found that its comparison had the problem this study examines, and more: the proposed model was trained with a different and more extensive recipe than the baselines (AdamW, label smoothing and augmentation, against Adam without augmentation), the published Methods described a single recipe for all, and in its within-subject analysis every model's checkpoint was selected on the evaluation fold. Together with José Miguel Diniz, its co-author, who agrees with this account, we are preparing a correction to that journal.

## 5.5 Limitations

- **Most conclusions are post hoc.** The corrected design, the head swap, the occlusion analysis and the diagnostic runs were defined after the registered results were known. Only the independent test was preregistered; it confirmed two of the three effects it tested. The mechanism has not been tested on data the authors had not seen, nor at any other shift magnitude. The models drew most of their information from the first second after the cue (Section 4.3), and both the 84–87 % reached on Dreyer2023 and the size of the crop's effect there rest on it; most of the crop's effect, and much of the accuracy of the models with flatten heads, depend on it. The EOG and EMG channels of Dreyer2023 do not explain it, but we have not established what it is, and it was examined with auxiliary channels in one dataset only.
- **Mixed precision and non-determinism.** All runs except the full-precision checks used mixed precision, which caused ShallowConvNet's non-finite losses under R3. Full-precision checks on Lee2019-MI left the cell means under R4 within 0.5 points and did not remove CSOANet-v2's failures under R3, but single runs moved by up to 3.9 points (Appendix D.3). The crop contrasts were the same in full precision on Lee2019-MI. Rerunning with identical seeds changed the outcome of at least 2 of 15 CSOANet-v2 runs under R3 in each dataset; a reproduction should expect the same near a training failure.
- **We kept a baseline we knew to be handicapped** (Appendix A). That judgement was wrong for R2 and R3. A failed reference check should stop a comparison until the baseline matches its original training procedure.
- **Scope.** Two-class motor imagery, two main datasets and four compact convolutional architectures, one of them ours. The mechanism predicts an asymmetry within subjects too; none was detected there (H2b 0.78; −3.05, 4.62, an interval that includes the cross-subject estimate), and the corrected design was not run within subjects. There are no FBCSP or Riemannian baselines and no more recent architectures such as EEG-TCNet (Ingolfsson et al., 2020).
- **Recipes are packages.** R1, R2 and R3 differ in several components at once; only R1 against R4 and the post hoc variants isolate one, the variants only approximately. R2 and R3 are the own recipes of EEGNet and MI-BMInet and R4 derives from R1; R5, the only recipe developed independently of the compared models, was added post hoc, shortened from 2,000 to 100 epochs and run on the two main datasets only. EEGNet's published 500 epochs were shortened to 100, and MI-BMInet's dropout is not stated in its paper (Supplementary S1).
- **Splits, validation and seeds.** One split seed in the main datasets; about four validation subjects per fold, with no sensitivity analysis (R5, which does not use the validation set to select a checkpoint, gave the same ordering); three seeds per cell, with seed variability larger than the SESOI in most cells. The confirmatory driver did not retain trained models; all later models are retained.

# 6 Conclusion

As registered, the shared recipe changed this comparison of four compact motor-imagery decoders across subjects and favoured the model it was developed with; within subjects, no registered hypothesis was supported. Post hoc, the favour came from a defect in that recipe, a crop that shifts the signal in training only, and swapping classification heads indicated why it spared our model: the crop displaces signal locked to the first second after the cue, which a flatten head uses and a global-average head largely ignores. The swap gave the same result in the independent dataset, and the crop's effect faded when the window started after that second; these analyses were not preregistered. A preregistered test on an independent dataset confirmed the crop's bias with a larger effect, and confirmed that a published recipe, R3, often failed to train our model. The test was inconclusive about a small effect against the constrained ShallowConvNet, and the neutrality of the rest of the design could not be shown.

Our data support three recommendations for comparisons of compact decoders:

- switch each augmentation off, one at a time, for every compared architecture, and treat any augmentation that moves the signal in time as suspect when the architectures' heads differ, and report accuracy also for a window that excludes the first second after the cue;
- reproduce each baseline's original training procedure, including weight constraints, and do not proceed while a reference check fails;
- treat the training run, not only the subject, as a unit of uncertainty, and report difference-in-differences with intervals rather than only changes of category.

We also suggest, as good practice that this study did not test, checking numerical precision and early training before attributing a recipe's failure to an architecture, stating who designed the shared recipe, and including a recipe developed independently of every compared model.

# Declarations

**Data availability.** All datasets are public. Lee2019-MI, Cho2017 and Dreyer2023 were accessed through MOABB 1.7.2, BCI Competition IV 2a (baseline check) through MOABB 1.5.0, the version installed at that time (Supplementary S4), and PhysioNet-MI (pilots and diagnostic runs) through MNE 1.11.0. All per-subject, per-seed results (float32 and int8) of the registered, follow-up, mechanism, diagnostic and independent-test runs are released in the OSF project (osf.io/hfnkm) and in the code repository. Models from the registered runs were not retained; they can be regenerated with the frozen code and the registered seeds, with the run-to-run variation described in Section 5.5. Models from all later runs are retained and will be archived with the code.

**Code availability.** All code is in the first author's GitHub account (jabarrick). Confirmatory code: github.com/jabarrick/recipe-x-arch, tag v1.0-frozen (commit a44e5933); confirmatory driver, tag v1.1-frozen (commit 1a7ba7b8; Amendment 2); independent test, tag v2.2-independent-frozen (commit 6186a000; Amendment 4). The scripts for the post hoc analyses are listed in Supplementary S4. CSOANet-v2 and the pilot code are in github.com/jabarrick/CSOANet2026, branch csoanet-v2-deploy. The code and retained models are archived at Zenodo under the MIT licence (https://doi.org/10.5281/zenodo.24891638) [DOI reserved; the record is to be published before submission].

**Preregistration.** OSF 8st47, DOI 10.17605/OSF.IO/8ST47, registered 1 November 2026. Amendment 1 (code freeze and analysis-plan addendum) and Amendment 2 (freeze of the confirmatory driver) were public on 13 and 15 November 2026, before the first confirmatory download on 15 November. Amendments 3 and 4 (independent test) were public on 28 November 2026, before Dreyer2023 was downloaded. A dated timeline is in Appendix A; deviations are logged in Supplementary S4.

**Author contributions (CRediT).** Yu Gao: conceptualisation, methodology, software, investigation, formal analysis, writing — original draft. Yimin Zhang: validation, writing — review and editing. Ricardo P. M. Cruz: validation, writing — review and editing, supervision.

**Competing interests.** The first author developed CSOANet and the R1 training recipe evaluated in this study; the other authors were not involved in either. The study was preregistered with directional hypotheses and decision thresholds set before data access, to limit the influence of this interest (Sections 3.2 and 5.4). The preregistered own-recipe analysis returned the reading unfavourable to the authors' model, and the authors' model had the lowest mean across subjects under every recipe. No other competing interests.

**Acknowledgements and use of AI tools.** During the preparation of this work, the authors used Claude (Anthropic; Claude Opus 5.5) to write and check analysis and training scripts, to run the statistical analyses from the authors' specifications, and to draft and edit the manuscript text, and Claude Fable 5.2 (Anthropic) for an internal critical review of a draft before submission. The authors reviewed, validated and critically assessed all AI-assisted outputs, checked every reported number against the result files and every reference against its source, and take full responsibility for the content. [To be confirmed by all authors.]

**Funding.** No funding was received for this work.

**Ethics.** The study uses only publicly available, anonymised datasets; no new data were collected.

# Appendix A. Preregistration, pilots and the baseline check

**Table A1.** Timeline of the study (2026; times in UTC). OSF times are the submission timestamps of the registration and its amendments; tag and commit times are from the repository; download times are those of the first files written. Deviations after the code freeze are logged in Supplementary S4; none alters a hypothesis or threshold.

| Date | Event | Public record |
|---|---|---|
| Before 1 Nov | Four-class pilots (PhysioNet-MI, BCI Competition IV 2a) | Supplementary S7 |
| 1 Nov, 11:08 | Registration | OSF 8st47 |
| 8 Nov, 09:09 | Decision rules and analysis code first committed, including the rule for a failed baseline check (reference figures added at 09:26) | commits f3fc1449, 558ac92 |
| 9–10 Nov | Binary pilot (PhysioNet-MI) | commit fcc1834; Supplementary S7.1 |
| 12–13 Nov | Baseline check failed for ShallowConvNet; diagnostic run with max-norm constraints | commits 588d023, a44e5933; Supplementary S7.2 |
| 13 Nov | Code frozen (10:36); Amendment 1 public (16:26) | tag v1.0-frozen (a44e5933); OSF |
| 15 Nov | Confirmatory driver frozen (11:26); Amendment 2 public (16:37); download of Cho2017 and Lee2019-MI began (16:48) | tag v1.1-frozen (1a7ba7b8); OSF |
| 17–24 Nov | Confirmatory runs and registered analysis | OSF hfnkm |
| 24–28 Nov | Post hoc analyses, follow-up runs, corrected design | Supplementary S4 |
| 28 Nov | First freeze of the independent test (12:05); Amendment 3 public (12:23); third author joined (12:31); driver and analysis refrozen (15:07 and 15:12, the second because a dry run on pilot data exposed an error in the analysis script); Amendment 4 public (15:16:06); download of Dreyer2023 began (15:16:40) | tags v2.0, v2.1 and v2.2-independent-frozen (6186a000); OSF; commit f31cd3f |
| 28 Nov – 4 Dec | Independent test: runs (to 2 Dec) and analysis | Supplementary S11 |
| From 29 Nov | Diagnostic runs, head swap, occlusion, R5, full-precision checks, window-start runs, EOG check (to 9 Dec) | Supplementary S4 |

**Pilots.** Three pilots preceded the confirmatory runs (Supplementary S7). Two four-class pilots motivated the hypotheses; their recipe contrasts used R1 with the crop, so they cannot be separated from the crop effect. A binary pilot on PhysioNet-MI, where CSOANet-v2 was developed, was run after the decision rules were committed; its H2b contrast (+0.29 points, one seed, subject-level 95 % interval about −1.8 to 2.4) lowered our prior for H2b but changed no rule. The decision rules named Dreyer2023 as a possible third dataset, to be added if the registered power analysis gave a probability of outcome B2 above 0.5; it gave 0.496, so the dataset was not added and later served for the independent test.

**Baseline check.** The reference figures and the ±3-point tolerance were named in the decision rules. For a failed check, the rule required one documented check for an implementation error and kept the implementation if none was found. ShallowConvNet missed its reference by 5.9 points, and no implementation error was found: our model is numerically identical to the ShallowFBCSPNet of braindecode 2.0. A diagnostic run then showed that the whole gap came from max-norm constraints, which the original training procedure applied during training rather than in the model definition (Schirrmeister et al., 2017) and which the Keras reference also applies: with them, the model reached the reference (74.2 % against 66.4 %, higher in all 18 subject × session units; Supplementary S7.2). We kept the unconstrained definition, following the letter of a rule that defined an error too narrowly, and also because the model had performed comparably in the binary pilot, a use of the pilot the rules did not provide for (logged as a deviation in Supplementary S4).

# Appendix B. Post hoc runs

All runs are cross-subject on Lee2019-MI and Cho2017 unless stated, use the registered folds and seeds, and retain their models. The follow-up runs preceded the independent test; the others followed it.

- **Follow-up runs:** R1nc for every architecture; ShallowConvNet-MN under R1, R1nc, R2, R3 and R4; R1ct (R1 with the same crop also applied to validation and test windows, at the middle offset); R1ns (R1 with the crop applied in place, so the kept segment is not shifted and the samples outside it are zeroed); and R2va (R2 with the checkpoint chosen by the highest validation accuracy instead of the lowest validation loss).
- **Head swap** (Supplementary S9.18): EEGNet-GAP is EEGNet with its flatten-and-dense head replaced by a global average over time and a dense layer on the 16 features; CSOANet-v2-flat is CSOANet-v2 with its global average replaced by flatten and dense over the remaining time steps. Each keeps its architecture's constraints. Both were trained under R1 and R1nc (120 runs) and compared with the original heads. Later, the swap was repeated on Dreyer2023 (folds of split 0, seed 0; 40 runs), and the four models were retrained on windows starting 0.5 s and 1 s after the cue (Lee2019-MI and Cho2017, 480 runs; Dreyer2023, original heads, 80 runs).
- **Occlusion** (S9.18): on retained models trained without the crop, each 0.5-s segment of the test window, and each scalp region, was set to zero in turn (after standardisation, that is, to the channel mean), and the drop in balanced accuracy recorded. The EOG and EMG channels of Dreyer2023 were epoched with the study's preprocessing, without re-referencing, and decoded segment by segment with a shrinkage linear discriminant. Models: Dreyer2023, R4 (10 per architecture); Lee2019-MI and Cho2017, R2va, and R4 for ShallowConvNet-MN (15 each); PhysioNet-MI, R1nc (10; time segments only).
- **Diagnostic runs** (S9.17): batch-normalisation statistics of the retained models re-estimated on clean training windows, without retraining; R1 and R1nc on PhysioNet-MI with two seeds; CSOANet-v2 under R3 with one change each (learning rate 3 × 10⁻³, a 5-epoch linear warm-up, batch 64, or its max-norm constraint relaxed from 0.25 to 1.0), and unchanged with the registered seeds, with per-epoch logs; and full-precision reruns on Lee2019-MI of ShallowConvNet under R3 and of the four architectures of the corrected design under R4 (60 runs) of CSOANet-v2 under R3 (15 runs), and of EEGNet and CSOANet-v2 under R1 and R1nc (60 runs); a first full-precision attempt at R5 was stopped after 15 runs because of its cost and is not analysed.
- **R5** (S9.20): the training recipe published with EEG Conformer (Song et al., 2023): Adam (learning rate 2 × 10⁻⁴, β = 0.5, 0.999), cross-entropy, batches of 100 trials plus 100 synthetic trials made by segmentation and reconstruction (each assembled from 8 time segments of same-class training trials, each segment kept at its position), and the weights of the last epoch. Its 2,000 epochs were shortened to 100, as for every recipe. It was run for the four architectures of the corrected design (120 runs).

# Appendix C. Statistical details

**Crossed effects.** H1 and H2 are refitted with crossed random effects for subject and training run (one level per dataset × fold × architecture × recipe), taking the best converged fit over four optimisers.

**Wild cluster bootstrap.** Single contrasts are tested over the 10 dataset × fold clusters (Cameron et al., 2008), with Webb's six-point weights (Webb, 2023) and 9,999 draws. p comes from the restricted bootstrap, and the 95 % interval is the set of values that this test does not reject. Bootstrap seeds are fixed by the data, so an identical contrast gives an identical interval wherever it is reported; the Monte Carlo error of a p near 0.05 is about ±0.004. With ten clusters, the cluster-robust standard error is noisy and can fall below the subject-level one. Where it does, we also compute the interval with the subject-level standard error and t(9), and draw a conclusion only if both agree; this applied to ten contrasts and changed no conclusion (Supplementary S9.16).

**Pairwise categories and logit scale.** The H3 categories are also computed with a random intercept per dataset × fold and t(9) critical values. Because interactions on bounded accuracies depend on where each architecture sits on the scale, the main tests are repeated on the empirical logit of each subject's seed-averaged correct count.

**Multiplicity.** Exploratory contrasts are grouped by question, with Holm's adjustment within each family: the crop (R1nc − R1 for each architecture and the EEGNet − CSOANet-v2 gap change; five contrasts), ShallowConvNet's constraints (one per recipe; five), the remaining non-neutralities (two), the R2 checkpoint rule (one) and the head swap (two). The crop variants and per-architecture R2va effects are descriptive. The registered H2b is not part of any exploratory family. All contrasts are listed in Supplementary S9.16.

**Independent test.** Each split gives a mean and a cluster-robust standard error over its 10 folds; the estimate is the mean over the three splits and its standard error the mean of the three standard errors, which is conservative because the splits share all subjects (t with 9 degrees of freedom). The registered power (0.89, 0.56 and 0.95 for HA, HB and HC) assumed the main-data effect sizes and is optimistic, because those effects were selected after the fact. The registration expected 6.5 of the 9 neutrality contrasts to be found equivalent if all were zero, and 3.7 if they equalled the main-data estimates.

# Appendix D. Additional results

## D.1 Within-subject evaluation and secondary registered analyses

Within subjects (Lee2019-MI, 54 subjects, session 1 → session 2), cell means were 58–66 %, 124 of 2,592 subject-level runs were flagged, and 9 of 24 pairwise intervals were definitive (outcome intermediate). CSOANet-v2 had the highest cell mean under R1, R3 and R4 and varied by less than 1 point across recipes, while EEGNet was lowest under three recipes (Supplementary Table S10.5). Every subject has their own trained networks here, so training-run clustering does not arise. These runs used the registered R1 and the unconstrained ShallowConvNet and were not repeated with the corrected design.

Across subjects, condition T raised every architecture over R1 but gained nothing over R4 (−1.0 to +0.03 points). int8 quantisation left every registered decision unchanged, and so did the registered sensitivity analyses, including an aligned-rank-transform ANOVA (Wobbrock et al., 2011) (Supplementary S5, S9.3).

## D.2 Crop variants

Cropping validation and test windows as well (R1ct) left EEGNet, ShallowConvNet and MI-BMInet 2.1–3.3 points below R1nc, while CSOANet-v2 was unaffected (+0.03; −0.56, 0.52). Not shifting the kept segment (R1ns) recovered 4.48 of EEGNet's 5.86 points, 2.26 of MI-BMInet's 3.74 and 1.47 of ShallowConvNet's 3.98 (Figure D1). The variants each differ from R1 in more than one respect, so they do not decompose the harm into additive parts. Zero-filled samples entering the batch-normalisation statistics do not explain the harm: re-estimating those statistics on clean windows changed accuracy by at most 0.5 points, in crop-trained and non-augmented models alike (Supplementary S9.17).

![**Figure D1.** Change from R1 under the three crop variants, by architecture (cross-subject; wild cluster bootstrap 95 % CIs; post hoc, descriptive). R1ct: the same crop also applied to validation and test windows. R1ns: crop applied in place, without shifting the kept segment. R1nc: no crop.](figs/figD1_crop_variants_JNE_V1.1.png)

## D.3 Training failures under R3

**ShallowConvNet.** Our implementation clamps the input of the logarithm at 10⁻⁶, as braindecode does, so the non-finite values arise elsewhere. Rerun in full precision, none of the 15 Lee2019-MI runs reached a non-finite loss, all ran for 100 epochs, and their test accuracy was 3.34 points higher (1.50, 5.18) than with mixed precision, although the largest gradient norms still reached about 50. The non-finite losses were therefore half-precision overflow, caused by R3's large steps on an unconstrained network; with the max-norm constraints, none of 30 runs diverged. Under R4 on Lee2019-MI, full precision changed the cell means of the corrected design by −0.15 (EEGNet), −0.13 (ShallowConvNet-MN), +0.44 (MI-BMInet) and +0.43 points (CSOANet-v2); every t(4) interval over the five folds included zero, and no run failed. EEGNet's lead over CSOANet-v2 was 8.12 points in full precision and 8.70 with mixed precision (difference −0.58; −2.53, 1.37). Single runs differed by up to 3.9 points of test accuracy between the two precisions. The crop contrasts were also unchanged: in full precision the crop cost EEGNet 6.97 points (3.68, 10.31; t(4)) against 7.92 with mixed precision, and CSOANet-v2 1.56 against 2.10; its effect on the gap between them was 5.42 (1.62, 9.27) against 5.82, and no difference between the precisions had an interval excluding zero.

**CSOANet-v2.** In each failed run the training loss stayed at ln 2 from the first epoch, validation accuracy never exceeded 55 % and the largest gradient norm stayed small (median 0.84): the network had collapsed to a constant output. Rerun with the registered seeds, 12 of 15 Lee2019-MI runs and 6 of 15 Cho2017 runs failed, against 10 and 4 originally, so GPU non-determinism changed the outcome of at least 2 of 15 runs in each dataset. Changing one component of R3 (a learning rate of 3 × 10⁻³, a 5-epoch warm-up, a batch of 64, or CSOANet-v2's max-norm relaxed from 0.25 to 1.0) left 0 of 15 failed runs in Lee2019-MI (mean test accuracy 65.8–70.1 %, against 71.6 % under R4) and 1–3 in Cho2017. The failure is therefore an early collapse under R3's large steps on small batches, made more likely by CSOANet-v2's tight constraint. Full precision did not remove it: on Lee2019-MI, 9 of 15 full-precision runs failed (cell mean 58.2 %, against 57.4 % in the registered runs), and the outcome matched that of the registered run in only 8 of 15 cases, against 13 of 15 for the mixed-precision repetition.

## D.4 The R2 checkpoint rule

Selecting R2's checkpoint by validation accuracy (R2va) raised the four architectures by 1.45 points on average (0.27, 2.73; p = 0.008, a family of one): EEGNet 1.47, ShallowConvNet 2.57, MI-BMInet 1.09 and CSOANet-v2 0.66 (only ShallowConvNet's interval excludes zero). With R2va in place of R2, the ShallowConvNet − CSOANet-v2 contrast between R4 and R2 fell from 3.30 (2.19, 4.63) to 1.38 (−0.12, 2.82).

## D.5 Independent test: cell means and equivalence analysis

Equivalence at ±2 points requires a standard error below 1.09, even for an estimate of exactly zero. The achieved standard errors of the nine neutrality contrasts were 0.76–2.28 (median 1.64), larger than those assumed from the main data, and only one was below that bound, that of the one contrast found equivalent.

**Table D1.** Cell means on Dreyer2023 (%, float32, mean over the three splits).

| | R1 | R1nc | R2 | R3 | R4 |
|---|---:|---:|---:|---:|---:|
| EEGNet | 71.1 | 85.7 | 85.9 | 87.1 | 85.8 |
| ShallowConvNet-MN | 77.6 | 84.0 | 85.3 | 86.0 | 85.0 |
| MI-BMInet | 79.2 | 86.3 | 85.7 | 87.3 | 86.7 |
| CSOANet-v2 | 68.3 | 72.2 | 75.7 | 53.0 | 72.1 |

# References

Aristimunha, B., Guetschel, P., Wimpff, M., Gemein, L., Rommel, C., Banville, H., et al., & Schirrmeister, R. T. (2026a). *Braindecode: toolbox for decoding raw electrophysiological brain data with deep learning models* (Version 2.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.8214376

Aristimunha, B., Carrara, I., Guetschel, P., Sedlar, S., et al., & Chevallier, S. (2026b). *Mother of all BCI Benchmarks* (Version 1.7.2) [Software]. Zenodo. https://doi.org/10.5281/zenodo.10034223

Azulay, A., & Weiss, Y. (2019). Why do deep convolutional networks generalize so poorly to small image transformations? *Journal of Machine Learning Research*, 20(184), 1–25.

Bengio, Y., & Grandvalet, Y. (2004). No unbiased estimator of the variance of K-fold cross-validation. *Journal of Machine Learning Research*, 5, 1089–1105.

Borra, D., Paissan, F., & Ravanelli, M. (2024). SpeechBrain-MOABB: an open-source Python library for benchmarking deep neural networks applied to EEG signals. *Computers in Biology and Medicine*, 182, 109097. https://doi.org/10.1016/j.compbiomed.2024.109097

Borra, D., Magosso, E., & Ravanelli, M. (2025). A protocol for trustworthy EEG decoding with neural networks. *Neural Networks*, 182, 106847. https://doi.org/10.1016/j.neunet.2024.106847

Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems*, 3, 747–769.

Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *The Review of Economics and Statistics*, 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414

Chevallier, S., Carrara, I., Aristimunha, B., Guetschel, P., Sedlar, S., Lopes, B., Velut, S., Khazem, S., & Moreau, T. (2024). The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. arXiv:2404.15319.

Cho, H., Ahn, M., Ahn, S., Kwon, M., & Jun, S. C. (2017). EEG datasets for motor imagery brain–computer interface. *GigaScience*, 6(7), gix034. https://doi.org/10.1093/gigascience/gix034

Dehghani, M., Tay, Y., Gritsenko, A. A., et al. (2021). The benchmark lottery. arXiv:2107.07002.

Del Pup, F., Zanola, A., Tshimanga, L. F., Bertoldo, A., & Atzori, M. (2025). The more, the better? Evaluating the role of EEG preprocessing for deep learning applications. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 33, 1061–1070. https://doi.org/10.1109/TNSRE.2025.3547616

Dreyer, P., Roc, A., Pillette, L., Rimbert, S., & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. *Scientific Data*, 10, 580. https://doi.org/10.1038/s41597-023-02445-z

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. In *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)* (pp. 101–109). ACM. https://doi.org/10.1145/3298689.3347058

Gao, Y., & Diniz, J. M. (2026). From perception to imagination: a robust deep learning architecture for real-time EEG decoding and neurophysiological validation. *Computer Methods in Biomechanics and Biomedical Engineering: Imaging & Visualization*, 14(1), 2684109. https://doi.org/10.1080/21681163.2026.2684109

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1). https://doi.org/10.1609/aaai.v32i1.11694

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

Hou, D., Wu, Z., Jiang, L., Li, Z., Lin, F., & Yamada, K. D. (2026). Same brain, different prediction: how preprocessing choices undermine EEG decoding reliability. arXiv:2605.07212.

Ingolfsson, T. M., Hersche, M., Wang, X., Kobayashi, N., Cavigelli, L., & Benini, L. (2020). EEG-TCNet: an accurate temporal convolutional network for embedded motor-imagery brain–machine interfaces. In *2020 IEEE International Conference on Systems, Man, and Cybernetics (SMC)* (pp. 2958–2965). https://doi.org/10.1109/SMC42975.2020.9283028

Jayaram, V., & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011. https://doi.org/10.1088/1741-2552/aadea0

Kayhan, O. S., & van Gemert, J. C. (2020). On translation invariance in CNNs: convolutional layers can exploit absolute spatial location. In *2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 14262–14273). https://doi.org/10.1109/CVPR42600.2020.01428

Kessler, R., Enge, A., & Skeide, M. A. (2025). How EEG preprocessing shapes decoding performance. *Communications Biology*, 8, 1039. https://doi.org/10.1038/s42003-025-08464-3

Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013. https://doi.org/10.1088/1741-2552/aace8c

Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., Kim, H.-K., Lee, Y.-E., Williamson, J., Fazli, S., & Lee, S.-W. (2019). EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5), giz002. https://doi.org/10.1093/gigascience/giz002

Lucic, M., Kurach, K., Michalski, M., Gelly, S., & Bousquet, O. (2018). Are GANs created equal? A large-scale study. In *Advances in Neural Information Processing Systems 31* (pp. 700–709).

Melis, G., Dyer, C., & Blunsom, P. (2018). On the state of the art of evaluation in neural language models. In *6th International Conference on Learning Representations (ICLR 2018)*.

Musgrave, K., Belongie, S., & Lim, S.-N. (2020). A metric learning reality check. In *Computer Vision – ECCV 2020*, Lecture Notes in Computer Science, vol. 12370 (pp. 681–699). Springer. https://doi.org/10.1007/978-3-030-58595-2_41

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281. https://doi.org/10.1023/A:1024068626366

Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clinical Neurophysiology*, 110(11), 1842–1857. https://doi.org/10.1016/S1388-2457(99)00141-8

Picard, D. (2021). torch.manual_seed(3407) is all you need: on the influence of random seeds in deep learning architectures for computer vision. arXiv:2109.08203.

Rommel, C., Paillard, J., Moreau, T., & Gramfort, A. (2022). Data augmentation for learning predictive models on EEG: a systematic comparison. *Journal of Neural Engineering*, 19(6), 066020. https://doi.org/10.1088/1741-2552/aca220

Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W., & Ball, T. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 38(11), 5391–5420. https://doi.org/10.1002/hbm.23730

Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680. https://doi.org/10.1007/BF01068419

Song, Y., Zheng, Q., Liu, B., & Gao, X. (2023). EEG Conformer: convolutional transformer for EEG decoding and visualization. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 31, 710–719. https://doi.org/10.1109/TNSRE.2022.3230250

Sculley, D., Snoek, J., Wiltschko, A., & Rahimi, A. (2018). Winner's curse? On pace, progress, and empirical rigor. In *6th International Conference on Learning Representations (ICLR 2018), Workshop Track Proceedings*.

Touvron, H., Vedaldi, A., Douze, M., & Jégou, H. (2019). Fixing the train-test resolution discrepancy. In *Advances in Neural Information Processing Systems 32* (pp. 8252–8262).

Wang, X., Hersche, M., Magno, M., & Benini, L. (2024). MI-BMInet: an efficient convolutional neural network for motor imagery brain–machine interfaces with EEG channel selection. *IEEE Sensors Journal*, 24(6), 8835–8847. https://doi.org/10.1109/JSEN.2024.3353146

Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. *Canadian Journal of Economics*, 56(3), 839–858. https://doi.org/10.1111/caje.12661

Wightman, R., Touvron, H., & Jégou, H. (2021). ResNet strikes back: an improved training procedure in timm. arXiv:2110.00476.

Wimpff, M., Gizzi, L., Zerfowski, J., & Yang, B. (2024). EEG motor imagery decoding: a framework for comparative analysis with channel attention mechanisms. *Journal of Neural Engineering*, 21(3), 036020. https://doi.org/10.1088/1741-2552/ad48b9

Wobbrock, J. O., Findlater, L., Gergle, D., & Higgins, J. J. (2011). The aligned rank transform for nonparametric factorial analyses using only ANOVA procedures. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems* (pp. 143–146). https://doi.org/10.1145/1978942.1978963

Zhang, R. (2019). Making convolutional networks shift-invariant again. In *Proceedings of the 36th International Conference on Machine Learning*, Proceedings of Machine Learning Research, 97, 7324–7334.
