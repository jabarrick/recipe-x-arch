---
title: "Is a shared training recipe neutral? Registered and post hoc analyses of compact motor-imagery EEG decoders under four recipes"
author:

  - Yu Gao (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto; Doctoral Programme in Health Data Science (HEADS), Faculty of Medicine, University of Porto)
  - Yimin Zhang (Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto)
  - Ricardo P. M. Cruz (INESC TEC, Faculty of Engineering, University of Porto)
date: "Manuscript V1.22 — 4 December 2026 (independent test and diagnostic runs)"
---

# Abstract

Compact motor-imagery EEG decoders are often compared under one shared training recipe. We tested whether the choice of shared recipe changes such a comparison, in a case where one candidate recipe had been developed with one of the compared models. EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were each trained under four shared recipes: (R1) the recipe developed with CSOANet, which combines several augmentations with label smoothing; (R2) the recipe published with EEGNet; (R3) the recipe published with MI-BMInet; and (R4) R1 without augmentation or label smoothing. Data were Lee2019-MI and Cho2017 (106 subjects, cross-subject, three seeds), and hypotheses and decision rules were preregistered (OSF 8st47). As registered, the recipe effect differed across architectures, and R1 narrowed EEGNet's lead over CSOANet-v2 by 3.5 points of balanced accuracy (95% CI 1.4–5.6, training runs as clusters). Post hoc, most of this came from a crop in R1 applied in training but not at test, and part from a ShallowConvNet without the weight constraints of its original training procedure, which we had kept knowingly. After both were corrected, two smaller non-neutralities remained: R1's other augmentations cost ShallowConvNet 1.8 points relative to the other architectures, and R3 left CSOANet-v2 at or below 55% in 14 of 30 runs. In a preregistered test on an independent dataset (Dreyer2023, 86 subjects, three subject splits), the crop narrowed EEGNet's lead by 10.7 points (7.3–14.2) and R3 cost CSOANet-v2 20.0 points more than the other architectures (14.0–26.1); the ShallowConvNet effect was not replicated (−0.8; −2.2 to 0.5), and neutrality of the rest of the design was not shown. Augmentations and baselines should be checked for every compared architecture, and the training run treated as a unit of uncertainty.

**Keywords.** motor imagery; EEG decoding; training recipe; data augmentation; benchmarking; preregistration; compact neural networks.

# 1 Introduction

Motor-imagery brain–computer interfaces (BCIs) turn imagined movements, decoded from the EEG, into commands, for example for communication or neurorehabilitation. They mostly use compact decoders, convolutional networks with roughly 100 k parameters or fewer, because EEG datasets are small and decoders often have to run in real time on embedded hardware. Comparing such decoders is fragile. EEG has a low signal-to-noise ratio, so accuracies are modest (about 70–77 % for two classes in most of our conditions) and architectures differ by a few points. That is about the size of the effect of the training recipe (EEGNet moved by 6.2 points across our four recipes) and of the seed-to-seed variation in a subject's accuracy (Supplementary S3). Whether a new decoder is better therefore cannot be judged unless the comparison controls for the recipe.

EEG decoders are compared in one of two ways. Either each model is trained with its published recipe, so that architecture and recipe change together, or all models share one recipe chosen by whoever runs the comparison (Wimpff et al., 2024). A recipe here means everything that is not the model or the data: optimiser, schedule, augmentation and model-selection rule. The shared recipe is presented as the fairer choice, because it removes the proposer's tuning advantage. It assumes, however, that the recipe treats all architectures alike. If it does not, a shared recipe does not remove a bias; it chooses one.

The question is sharpest when the shared recipe was developed together with one of the compared models. That is our situation. The first author developed CSOANet (Gao and Diniz, 2026), a convolutional decoder of about 3 k parameters whose cross-scale oscillatory attention module weights three dilated temporal filters and their pairwise products. It was proposed for distinguishing visual perception from imagination in the EEG, where it was reported to match networks with 3 to 100 times more parameters with a latency of a few milliseconds; that comparison is itself affected by the problem studied here (Section 5.4). CSOANet-v2, used in this study, is a variant for int8 deployment on microcontrollers, developed on the PhysioNet-MI motor-imagery data. It projects the channels before the temporal convolution, bounds the attention terms and replaces the per-trial attention gate by fixed learned weights. Both versions were trained with a recipe the first author also developed, R1, which combines several augmentations, including a random crop, with label smoothing. We built the study around this case because it is the one in which a shared recipe is most likely to be biased and least likely to be checked; CSOANet-v2's own accuracy is not the point of the study.

In our four-class pilots (PhysioNet-MI across 105 subjects, and BCI Competition IV 2a within 9 subjects), changing only the recipe moved EEGNet by 6.6–8.7 points and the other architectures by less; those pilot contrasts included R1's crop (Section 3.4). A later binary pilot did not show the asymmetry clearly (H2b contrast +0.29 points, single seed), but could not rule it out. We therefore preregistered a test on two datasets none of the authors had analysed, with the direction of the main contrast and the decision rules set against our own model.

We ask three questions:

- **RQ1.** Does the recipe change accuracy?
- **RQ2.** Does the change depend on the architecture, and does a recipe developed with one compared model favour that model?
- **RQ3.** Do pairwise conclusions change with the recipe?

The registered analysis answered yes to all three. Post hoc, we traced most of this to the random crop in R1, which was applied in training but not at test, and part to our ShallowConvNet, which lacked weight constraints that its original training procedure applied; we had known before the confirmatory runs that this mattered for that architecture, and had kept it. We report the registered analysis as it was run, show how these two choices produced most of its positive results, and then repeat the registered tests on a corrected design. The corrected design is post hoc, and so is everything we conclude from it; a preregistered test on an independent dataset confirmed two of the three post hoc conclusions it tested (Section 4.6).

# 2 Related work

**Compact decoders and how they are compared.** Compact convolutional networks are the most common deep-learning decoders for motor imagery. ShallowConvNet (Schirrmeister et al., 2017) mirrors the filter-bank common spatial patterns pipeline, with a temporal and a spatial convolution followed by squaring, average pooling and a logarithm. EEGNet (Lawhern et al., 2018) factorises the convolution into temporal, depthwise and separable steps, which reduces the network to a few thousand parameters. MI-BMInet (Wang et al., 2024) adds channel selection to fit embedded hardware, and CSOANet (Gao and Diniz, 2026) adds an attention module over dilated temporal filters. Each was published with its own training recipe. Benchmarking efforts have standardised much of the surrounding pipeline: MOABB (Jayaram and Barachant, 2018; Chevallier et al., 2024; Aristimunha et al., 2026) fixes datasets and evaluation procedures, braindecode (Aristimunha et al., 2025) provides reference implementations, and Wimpff et al. (2024) compared channel-attention modules inside one base architecture trained under a single protocol. The training recipe, however, is still chosen by whoever runs the comparison, and none of these efforts checks whether it treats the compared architectures alike.

**Pipeline choices interact with models.** In EEG decoding, the choices around a model can matter as much as the model itself. Kessler et al. (2025) varied preprocessing systematically and found that its effect on decoding performance differed between classifiers. Hou et al. (2026) showed that preprocessing choices can flip up to 42 % of single-trial predictions, and Del Pup et al. (2025) found that minimal preprocessing is often as good as elaborate pipelines for deep networks. For augmentation, Rommel et al. (2022) compared 13 transformations on sleep staging and motor imagery and found that their benefit depends on the task, on the transformation and its strength, and on the amount of training data. These studies vary the pipeline for a fixed set of models. They do not ask whether a single shared pipeline favours some architectures over others, which is the question of this paper.

**Equal treatment outside EEG.** In other areas of machine learning, apparent architectural progress has shrunk once older models received the same tuning effort. Well-tuned LSTMs matched or beat more recent language models (Melis et al., 2018), most GAN variants reached similar scores given enough hyperparameter search (Lucic et al., 2018), and many reported gains in metric learning (Musgrave et al., 2020) and recommender systems (Ferrari Dacrema et al., 2019) disappeared under fair comparison. The training procedure alone can bridge a generation of architectures: a modern recipe raised a 2015 ResNet-50 to the accuracy of later models (Wightman et al., 2021). Random seeds add variance comparable to many reported differences (Henderson et al., 2018; Bouthillier et al., 2021; Picard, 2021), and methods tend to do best under the conditions in which they were developed (Sculley et al., 2018; Dehghani et al., 2021). These studies concern unequal tuning. The case examined here is subtler: every model is treated equally, but under a recipe that was developed together with one of them.

**Augmentations that make training and test inputs differ.** One way a recipe can favour a model is through an augmentation that makes training inputs systematically different from test inputs. In image classification, random cropping and rescaling during training, combined with centre cropping at test, changes the apparent size of objects; correcting this discrepancy alone improves accuracy (Touvron et al., 2019). In EEG, cropped training (Schirrmeister et al., 2017) avoids the problem by applying the same crops at test and averaging their predictions. Whether such discrepancies affect architectures differently, and can therefore bias comparisons, has not been examined.

**Correlated errors in cross-validation.** That folds of a cross-validation share training data, so that their errors are correlated and naive variance estimates too small, is long established (Nadeau and Bengio, 2003; Bengio and Grandvalet, 2004). Our contribution on this point is narrower: in cross-subject EEG benchmarks, the test subjects of a fold also share one trained network, and treating them as independent understates the uncertainty of pairwise comparisons (Section 5.3).

# 3 Methods

## 3.1 Design, data and training

Four architectures are each trained under four recipes, with three seeds per cell. Two public datasets, loaded through MOABB 1.7.2 with left- and right-hand trials only, are evaluated across subjects with 5 folds: Lee2019-MI (54 subjects; Lee et al., 2019) and Cho2017 (52 subjects; Cho et al., 2017). This cross-subject evaluation is the confirmatory one; a secondary within-subject evaluation (Lee2019-MI, session 1 → session 2) is reported in Section 4.5. In the preregistration, the two are the families F1 and F2. Unless stated otherwise, results refer to the cross-subject evaluation.

Preprocessing is identical for every cell: common-average reference; band-pass 1–40 Hz; resampling to 250 Hz; epoch 0–4 s after the cue (0–3 s for Cho2017); per-channel standardisation estimated on training data.

**Splits.** Subjects are split into 5 folds with seed 0, and 10 % of each fold's training subjects (about four per dataset) form the validation set used for checkpoint selection. One split seed was used, so split variance is not estimated.

**Failures.** A run whose loss becomes non-finite is retried once with seed + 100. It is flagged as a training failure, for a sensitivity analysis only, if the loss is still non-finite or its training accuracy at the selected checkpoint is ≤ 55 %.

**Architectures** are EEGNet-8,2 (3.8 k parameters), ShallowConvNet (105 k), MI-BMInet (6.7 k) and CSOANet-v2 (3.8 k). Each keeps its own weight constraints under every recipe (Supplementary Table S10.1). Before the confirmatory runs, each baseline was checked against a pre-named reference figure on BCI IV 2a, with a tolerance of ±3 points. EEGNet and MI-BMInet passed. ShallowConvNet missed by 5.9 points. The registration required one documented check. It showed that our model is numerically identical to the current braindecode ShallowFBCSPNet, and a diagnostic run on 12–13 November showed that the gap came from max-norm constraints: with them, the model reached the reference (74.2 % against 66.4 %, higher in all 18 subject × session units; Supplementary S7.2). The Keras reference applies these constraints, and so did the original training procedure (Schirrmeister et al., 2017), through a constraint applied during training rather than in the model definition. Before the confirmatory runs, we kept the unconstrained definition, because it had shown no disadvantage in the binary pilot. That decision turned out to matter (Sections 4.2, 5.5).

**Recipes** are applied identically to every architecture (Table 1): (R1) the recipe developed with CSOANet, which combines several augmentations with label smoothing; (R2) the recipe published with EEGNet; (R3) the recipe published with MI-BMInet; and (R4) R1 without augmentation or label smoothing. Cross-subject runs use 100 epochs and batch 64 unless a recipe sets its own batch size. R1's crop keeps 90 % of the window at one random offset per batch, moves it to the start and zero-fills the rest; test windows are never cropped (Figure 1). The recipes differ in several components at once; only R1 against R4 isolates one (augmentation).

**Own-recipe pairs.** These are EEGNet + R2, MI-BMInet + R3 and CSOANet-v2 + R1, each architecture with the recipe it was published with. Only the last is exact: protocol unification shortened EEGNet's published 500 epochs to 100, and R3 was published for a different MI-BMInet configuration (Supplementary S1).

![**Figure 1.** R1's random crop and the two post hoc variants used to analyse it (schematic; synthetic signal, 4-s window). Under R1, a training window keeps 90 % of its samples from a random offset (here the largest, 0.4 s), shifted to the start, with the last 10 % set to zero; test windows are not cropped, so the informative segment (dashed line) appears up to 0.4 s later at test than in training. R1ns keeps the segment in place and zeroes the rest; R1ct also crops validation and test windows, at the middle offset. R1nc does not crop.](/home/claude/work/s4/figs/fig1_crop_schematic_V0.1.png)

**Table 1.** Training recipes (constant across architectures).

| Recipe | Optimiser / schedule | Loss / augmentation | Model selection | Origin |
|---|---|---|---|---|
| R1 — heavy augmentation | AdamW, lr 1e-3, weight decay 1e-3, cosine to 1e-5 | CE with mixup 0.2 and label smoothing 0.1; Gaussian noise 0.02; circular time shift ±5 samples; random crop 90 % (one offset per batch, shifted to the window start, last 10 % zero-filled; not applied at test); channel dropout 10 % | early stopping on validation accuracy, patience 15 (cross-subject) / 80 (within-subject) | CSOANet 2026 |
| R2 — plain, constant lr | Adam, lr 1e-3, constant | CE, no augmentation | lowest validation loss | EEGNet (Lawhern et al., 2018) |
| R3 — plain, step schedule | Adam, lr 1e-2, ×0.1 at 40 % and 80 % of epochs; batch 16 | CE, no augmentation | lowest validation loss | MI-BMInet (Wang et al., 2024) |
| R4 — R1 without augmentation | as R1 | CE, no augmentation | as R1 | control |

**Outcome.** The primary outcome is seed-averaged subject-level float32 balanced accuracy. Every model was also evaluated after int8 post-training quantisation, and an equal-budget search (condition T) was run; both are secondary and reported in Supplementary S5 and S9.

## 3.2 Registered and corrected designs

The **registered design** is the 4 × 4 table above. Two choices in it drove most of its positive results (Section 4.2). R1's crop was applied in training but not at test, and the shift of the kept segment to the window start harmed some architectures even when training and test were consistent; we had not examined it before the results. ShallowConvNet lacked the max-norm constraints of its original training procedure; we knew before the confirmatory runs that this made it about 8 points worse in the reference setting, and kept it (Section 3.1). What we learned only from the results is how much each choice mattered under each recipe.

The **corrected design** replaces R1 by R1nc (R1 without the crop, otherwise identical) and ShallowConvNet by ShallowConvNet-MN (with the constraints of the original training procedure and the Keras reference: convolutional filters 2.0, dense layer 0.5). All other cells are the registered runs. The registered tests (H1–H3 and the own-recipe analysis) are repeated on it, and so is the training-run correction of Section 3.3. Because the corrected design was defined after the results were known, all its results are exploratory. CSOANet-v2's failure under R3 is not corrected: it is part of the recipe × architecture interaction, and the corrected design keeps it.

**Follow-up runs** (cross-subject, same folds and seeds, all models retained) supplied the corrected cells and three diagnostic variants:

- R1nc for every architecture, and ShallowConvNet-MN under R1, R1nc, R2, R3 and R4;
- R1ct: R1 with the same crop applied to validation and test windows, at the middle offset;
- R1ns: R1 with the crop applied in place, so the kept segment is not shifted and the samples outside it are zeroed;
- R2va: R2 with the checkpoint chosen by the highest validation accuracy instead of the lowest validation loss.

**Diagnostic runs** (after the independent test; descriptive; Supplementary S9.17) addressed questions raised by the results: re-estimation of the batch-normalisation statistics of the retained models on clean training windows, without retraining; R1 and R1nc on PhysioNet-MI with two seeds; CSOANet-v2 under R3 with one change each (learning rate 3 × 10⁻³, a 5-epoch linear warm-up, batch 64, or its max-norm constraint relaxed from 0.25 to 1.0), and unchanged with the registered seeds, with per-epoch logs; and ShallowConvNet under R3 in full precision on Lee2019-MI.

## 3.3 Statistical analysis

**Registered model.** Accuracy is modelled with fixed effects for dataset, architecture, recipe and architecture × recipe, and a random intercept per subject; fixed effects are tested by likelihood-ratio tests. Interaction terms are sum-coded, so each is the double-centred residual of its cell. The smallest effect size of interest (SESOI) is 2 points, fixed at registration; seed variability turned out larger (median subject-level seed SD above 2 points in 13 of 16 cells; Supplementary S3), so the SESOI is a convention, not an estimate of noise.

**Hypotheses.** H1, H2 and H2b are Holm-corrected within the family (Holm, 1979).

- **H1:** recipe main effect.
- **H2:** recipe × architecture interaction.
- **H2b:** per subject, (EEGNet under R2 − under R1) − (CSOANet-v2 under R2 − under R1). Supported only if significant and positive.
- **H3:** each of the 6 architecture pairs under each recipe gets a Bonferroni-adjusted 99.79 % interval. An interval that excludes zero is *better* (for one side); one that includes zero and lies within ±2 is *equivalent*; any other is *inconclusive*. H3 is supported if a pair falls into two different definitive categories under two recipes. Outcome labels (Amendment 1): **A**, support with a sign reversal; **A′**, support only from *equivalent* ↔ *better* changes; **B1**, no support with ≥ 16 of 24 intervals definitive (stable); **B2**, fewer than 8 definitive; otherwise **intermediate**.

**Own-recipe analysis (secondary).** The own-recipe advantage of an architecture is the interaction residual of its own-recipe cell. If CSOANet-v2's is significantly positive, the result is read as consistent with co-adaptation; if it is equivalent to zero (TOST against ±2; Schuirmann, 1987) and its residual range is the smallest, as robustness; otherwise as unresolved.

**Training runs as clusters (post hoc).** All test subjects of a cross-subject fold are scored by the same networks, so their errors are correlated within each dataset × fold cluster (10 clusters). H1 and H2 are therefore also fitted with crossed random effects for subject and training run, taking the best converged fit over four optimisers. Single contrasts are tested with a wild cluster bootstrap (Webb weights, 9,999 draws; Cameron et al., 2008): p from the restricted bootstrap and 95 % intervals from the unrestricted bootstrap-t, so a bound near zero and a p near 0.05 can disagree. Bootstrap seeds are fixed by the data, so an identical contrast gives an identical interval wherever it is reported, and the Monte Carlo error of a p near 0.05 is about ±0.004. All numbers in Sections 4.2–4.4 come from two scripts (Supplementary S4, rows 23 and 24).

**Logit scale (post hoc).** Interactions on bounded accuracies depend on where each architecture sits on the scale, so the main tests are repeated on the empirical logit of each subject's seed-averaged correct count. The percentage scale is primary, as registered; we report both wherever they disagree.

**Pairwise categories with training-run clusters (post hoc).** The H3 categories are also computed with intervals from a random intercept per dataset × fold and t(9) critical values, for both designs; where the two standards disagree, we report both.

**Multiplicity.** Exploratory contrasts are grouped by question, and Holm's adjustment is applied within each family: the crop (R1nc − R1 for each architecture and the EEGNet − CSOANet-v2 gap change; five contrasts), ShallowConvNet's constraints (five, one per recipe), the remaining non-neutralities (two) and the R2 checkpoint rule (the average effect; one). The crop variants and per-architecture R2va effects are descriptive and reported with intervals only. The registered H2b is not part of any exploratory family. All contrasts are listed in Supplementary S9.16. We give unadjusted intervals in the text and state where a conclusion does not survive adjustment.

## 3.4 Preregistration, pilots and deviations

The registration (1 November 2026) and Amendments 1 and 2 (13 and 15 November) were public before the datasets were downloaded on 15 November. Amendments 3 and 4 (28 November) register the independent test (Section 3.5). Two pilots preceded the study (Supplementary S7). Four-class pilots (PhysioNet-MI and BCI Competition IV 2a) motivated the hypotheses; its recipe contrasts used R1 with the crop, so they cannot be separated from the crop effect. A binary pilot on PhysioNet-MI, the dataset on which CSOANet-v2 was developed and first trained with R1, was run after the decision rules were committed; in it, the H2b contrast was +0.29 points, which lowered our prior for H2b but changed no rule. The pilot had one seed and 105 subjects (H2b SD 10.83; a subject-level 95 % interval of roughly −1.8 to 2.4 points, wider with clusters), so it did not show the asymmetry but could not exclude it; R4 − R1 there was +3.85 points for EEGNet and +1.99 for CSOANet-v2. R1 and R1nc were rerun on PhysioNet-MI with two seeds (Section 4.2). Supplementary S4 lists every change after the code freeze; none alters a hypothesis or threshold.

## 3.5 Independent test

After the analyses above, we preregistered a test of the three non-neutralities on Dreyer2023 (Dreyer et al., 2023), a left/right-hand motor-imagery dataset that none of the authors had analysed (OSF 8st47, Amendments 3 and 4). The amendments were made public on 28 November 2026, the day of the analyses that motivated them; the code was frozen before, and the dataset downloaded after, that date. The test used the corrected design with five recipes (R1, R1nc, R2, R3 and R4), 10 cross-subject folds and three subject splits with one training seed each, 600 runs in all, with the preprocessing, exclusion rule and failure flag of the main study. The three primary hypotheses were Holm-adjusted together:

- **HA.** Removing the crop widens EEGNet's lead over CSOANet-v2 (the change in the EEGNet − CSOANet-v2 difference from R1 to R1nc is positive).
- **HB.** Relative to R4, R1nc costs ShallowConvNet-MN more than the mean of the other three architectures.
- **HC.** Relative to R4, R3 costs CSOANet-v2 more than the mean of the other three architectures.

The rest of the corrected design was examined by an equivalence analysis of the nine 2 × 2 contrasts among EEGNet, MI-BMInet and CSOANet-v2 and the recipes R1nc, R2 and R4 (two one-sided tests against the 2-point SESOI), reported without a single decision. Each split gives a mean and a cluster-robust standard error over its 10 folds; the estimate is the mean over the three splits, and its standard error the mean of the three standard errors, which is conservative because the splits share all subjects (t with 9 degrees of freedom). Under the effect sizes observed in the main datasets, the power for HA, HB and HC was 0.89, 0.56 and 0.95, which is optimistic because those effects were selected after the fact; if every neutrality contrast were zero, 6.5 of the 9 would be expected to be found equivalent.

# 4 Results

## 4.1 Registered analysis

The cross-subject evaluation comprised 106 subjects and 480 runs. Forty-one runs, all under R3, were flagged. All 30 ShallowConvNet runs reached a non-finite loss after 12–34 epochs, also after the registered retry. The checkpoints selected before that point had training accuracies of 71–83 %, so these runs were scored, but the flag stands. Our implementation clamps the input of the logarithm at 10⁻⁶, as braindecode does, so the non-finite values arise elsewhere; with the max-norm constraints none of 30 runs diverged (Section 4.2). All training used mixed precision. Rerun in full precision, none of the 15 Lee2019-MI runs reached a non-finite loss, all ran for 100 epochs, and their test accuracy was 3.34 points higher (1.50, 5.18) than with mixed precision, although the largest gradient norms still reached about 50 (Supplementary S9.17). The non-finite losses were therefore half-precision overflow, caused by R3's large steps on an unconstrained network. The other 11 flagged runs were CSOANet-v2 runs that failed to learn (Section 4.4). No run was flagged under the other three recipes. Both instabilities arose from R3, a recipe with a learning rate of 10⁻² published for MI-BMInet, applied to architectures it was not developed for, and neither is a property of EEG decoding in general.

![**Figure 2.** Subject-level float32 balanced accuracy in each architecture × recipe cell of the cross-subject evaluation (○ Lee2019-MI, △ Cho2017; N = 106). Black: cell mean with 95 % CI; dashed line: chance; framed panels: own-recipe cells; filled markers: the subject's cell contains a flagged run.](/home/claude/work/s4/figs/fig1_cells_V0.2.png)

**H1 and H2** were supported. The recipe changed accuracy (χ²(3) = 160.5, Holm p = 2.9 × 10⁻³⁴), and the change depended on the architecture (χ²(9) = 414.7, p = 3.0 × 10⁻⁸³). These registered tests treat subjects as independent; with crossed subject and training-run effects they fall to χ²(3) = 29.1 and χ²(9) = 95.3 (both p < 10⁻⁵), and on the logit scale to 31.9 and 75.4. R1 was the worst recipe for every baseline, and R3 for CSOANet-v2 (Table 2; Figure 3, top).

**H2b** was supported: from R1 to R2, EEGNet gained 5.29 points and CSOANet-v2 1.79, so c̄ = 3.50 (95 % CI 2.29, 4.71; Holm p = 9.8 × 10⁻⁸). With shared training runs accounted for, the interval is (1.38, 5.61) (wild cluster bootstrap, p = 0.002); on the logit scale c̄ = 0.22 (0.11, 0.33) (Figure 4, left).

**Own recipe.** CSOANet-v2's own-recipe residual was 3.55 (2.41, 4.67), so the registered reading is "consistent with co-adaptation". The raw means do not support co-adaptation, however: CSOANet-v2's best recipe was R2, not R1, and its residual was raised by its −6.69 residual under R3 (residuals in a row sum to zero).

**H3** was supported with outcome A′: 20 of 24 intervals were definitive, and the one definitive change was EEGNet − MI-BMInet, *better* for MI-BMInet under R1 (−2.62) and *equivalent* under the other recipes. No pair reversed. With t(9) critical values for the ten clusters (post hoc), only 13 intervals stayed definitive and the outcome became intermediate, so the registered change did not survive accounting for shared training runs (Table 3).

**Secondary results** (Supplementary S5 and S9). The within-subject evaluation is summarised in Section 4.5. int8 left every decision unchanged. Condition T kept the R1 order and gained nothing against R4. Registered sensitivity analyses, including an aligned-rank-transform ANOVA (Wobbrock et al., 2011), left the decisions unchanged.

**Table 2.** Cell means, cross-subject evaluation, float32 (%). Registered recipes R1–R4 for the four registered architectures (own-recipe cells in bold). Post hoc: R1ct (crop also at validation and test), R1ns (crop without shifting the kept segment), R1nc (no crop), R2va (R2 with the checkpoint chosen by validation accuracy) and ShallowConvNet-MN (with max-norm constraints). The corrected design uses R1nc, R2, R3, R4 and ShallowConvNet-MN in place of ShallowConvNet. — = not run.

| | R1 | R1ct | R1ns | R1nc | R2 | R2va | R3 | R4 |
|:------------------|:------|:------|:------|:------|:------|:------|:------|:------|
| EEGNet | 70.6 | 73.9 | 75.1 | 76.5 | **75.9** | 77.4 | 76.6 | 76.8 |
| ShallowConvNet | 69.8 | 70.5 | 71.3 | 73.8 | 71.9 | 74.4 | 71.6 | 74.4 |
| ShallowConvNet-MN | 69.7 | — | — | 73.6 | 75.3 | — | 76.0 | 75.4 |
| MI-BMInet | 73.2 | 74.8 | 75.5 | 77.0 | 76.1 | 77.2 | **76.9** | 76.6 |
| CSOANet-v2 | **69.1** | 70.2 | 69.8 | 70.2 | 70.9 | 71.6 | 59.3 | 70.1 |

![**Figure 3.** Cell means of the cross-subject evaluation (left; subject-level intervals are omitted because they say nothing about paired comparisons; see Tables 2 and 3) and interaction residuals of the 4 × 4 table (right; framed: own-recipe cells). Top: as registered. Bottom: corrected design, with R1 without the crop and ShallowConvNet with max-norm constraints; all other cells are the registered runs.](/home/claude/work/s4/figs/fig2_registered_vs_corrected_V0.7.png)

![**Figure 4.** Per-subject H2b contrast c[s] (circles Lee2019-MI, triangles Cho2017) with the registered R1 (left) and with R1 without the crop (right). Diamonds: mean with wild cluster bootstrap 95 % CI. Shaded band: ±2-point SESOI.](/home/claude/work/s4/figs/fig3_h2b_V0.7.png)

## 4.2 The crop and ShallowConvNet's constraints

**The crop.** Switching off only the crop (R1nc − R1) raised every baseline: EEGNet by 5.86 (3.71, 8.08), ShallowConvNet by 3.98 (2.55, 5.33) and MI-BMInet by 3.74 (2.01, 5.45). CSOANet-v2 changed by 1.07 (−0.06, 2.18). R1nc was within 0.6 points of R4 for every registered architecture (Table 2). Removing the crop widened EEGNet's lead over CSOANet-v2 by 4.78 points (2.66, 6.88; logit 0.26, 0.12 to 0.39), most of the 5.20-point narrowing that R1 produced relative to R4. Within the crop family of five contrasts (Section 3.3), the three baseline effects and the gap change survive Holm adjustment; CSOANet-v2's does not (p = 0.062). On PhysioNet-MI, with two seeds, removing the crop raised every architecture by 2.3–3.7 points (EEGNet 3.68, CSOANet-v2 2.48), and the EEGNet − CSOANet-v2 gap changed by 1.20 (−3.68, 6.08; 5 clusters); on Dreyer2023 it changed by 10.73 (Section 4.6).

**How the crop does harm** (descriptive; intervals only; Figure 5). Cropping validation and test windows as well (R1ct) left EEGNet, ShallowConvNet and MI-BMInet 2.1–3.3 points below R1nc, while CSOANet-v2 under R1ct was indistinguishable from R1nc (+0.03; −0.46, 0.52). Not shifting the kept segment (R1ns) recovered most of the baselines' loss (EEGNet 4.48 of 5.86 points). The shift moves the kept segment by up to 0.4 s. CSOANet-v2 ends in a global average over time before its classifier, so a shift changes little of what the classifier sees; EEGNet, ShallowConvNet and MI-BMInet end in layers whose weights depend on the time position (Supplementary Table S10.6). This difference in the classification head is the most direct explanation of CSOANet-v2's insensitivity that our data allow; we have not tested it directly. R1ct and R1ns each differ from R1 in more than one respect, so they do not decompose the harm into additive parts. Re-estimating the batch-normalisation statistics of the retained models on clean training windows changed their accuracy by at most 0.5 points, in crop-trained and non-augmented models alike (Supplementary S9.17), so zero-filled samples entering these statistics do not explain the harm.

**ShallowConvNet's constraints.** Adding the max-norm constraints changed nothing under R1 (−0.10; −0.66, 0.46) or R1nc (−0.20; −0.90, 0.48), and raised ShallowConvNet by 1.01 (0.34, 1.64) under R4, 3.48 (1.95, 5.01) under R2 and 4.39 (2.58, 6.26) under R3, where none of the 30 constrained runs diverged; all three survive Holm adjustment within the family of five. Under R2, the constraints moved the selected checkpoint from a median epoch of 6.5 to 64: R2 selects the checkpoint with the lowest validation loss, and the unconstrained network reached it after a few epochs. The R2 and R3 cells produced the interactions involving ShallowConvNet in the registered table, and the constraints changed its pairwise categories: against EEGNet and MI-BMInet it was clearly behind under R2–R4 in the registered table, and indistinguishable from them with the constraints (Table 3). As described in Section 3.1, we knew before the confirmatory runs that the constraints mattered for this architecture, and kept the unconstrained definition.

![**Figure 5.** Change from R1 under the three crop variants, by architecture (cross-subject; wild cluster bootstrap 95 % CIs; descriptive). R1ct: the same crop also applied to validation and test windows. R1ns: crop applied in place, without shifting the kept segment. R1nc: no crop.](/home/claude/work/s4/figs/fig4_crop_variants_V0.1.png)

## 4.3 Corrected design

With R1nc in place of R1 and ShallowConvNet-MN in place of ShallowConvNet (Table 2; Figure 3, bottom), all results below are post hoc.

- **H3 and the training-run correction.** With subjects treated as independent, as registered, 18 of 24 intervals were definitive and no pair moved between definitive categories (outcome B1). With t(9) cluster intervals, the standard that removed the registered A′ result, 14 of 24 were definitive, still with no definitive change, so the outcome is **intermediate**, not B1 (Table 3). Apart from R3, CSOANet-v2 was behind every other architecture under every recipe, and EEGNet and MI-BMInet were never distinguishable.
- **H1 and H2** remained significant with crossed effects (χ²(3) = 14.6, p = 0.002; χ²(9) = 99.5, p = 2 × 10⁻¹⁷; logit 11.1 and 74.4), mainly because of CSOANet-v2 under R3 (Section 4.4). Without R3, neither a recipe effect (χ²(2) = 1.1, p = 0.58) nor an interaction (χ²(6) = 10.2, p = 0.11) was detected. With ten clusters this means only that neither was detected; Section 4.4 shows a specific interaction that the omnibus test missed. The interaction statistic without R3 was about the same before the correction (χ²(6) = 9.9 with the unconstrained ShallowConvNet): the correction moved ShallowConvNet's interaction rather than removing it.
- **H2b** (registered contrast, not part of the exploratory families) reversed sign on the primary percentage scale: −1.29 (−2.23, −0.32; p = 0.015). On the logit scale it was −0.04 (−0.12, 0.05; p = 0.34). The direction is therefore uncertain: it depends on the scale.
- **Own recipe.** In the corrected design, CSOANet-v2's own-recipe residual was 2.20 (1.15, 3.29), carried by its R3 cell (0.01; −0.43, 0.46 without R3). MI-BMInet's was 2.03 (0.91, 3.15). EEGNet's was −1.15 (−1.63, −0.69), and −0.52 (−0.82, −0.22) without R3: EEGNet did relatively worse under its own published recipe, consistent with the cost of R2's checkpoint rule (Section 4.4).

**Table 3.** Pairwise categories, cross-subject evaluation, float32, with training-run clusters (random intercept per dataset × fold, t(9), Bonferroni over 24 intervals; A = first better, B = second better, E = equivalent within ±2 points, I = inconclusive) and the raw mean difference (points; the categories come from the random-intercept intervals, whose centres can differ from the raw means by up to 0.12 point). Top: registered design, 13 of 24 intervals definitive (20 with subjects treated as independent, as registered; outcome A′ as registered, intermediate with clusters). Bottom: corrected design, in which R1 is R1 without the crop and ShallowConvNet has max-norm constraints (post hoc): 14 of 24 definitive (18 with subjects independent); no definitive category change under either standard.

| Pair | R1 | R2 | R3 | R4 |
|:----------------------------|:-----------|:-----------|:-----------|:-----------|
| ***Registered*** | | | | |
| EEGNet − ShallowConvNet | I +0.79 | A +4.05 | A +4.98 | I +2.46 |
| EEGNet − MI-BMInet | I −2.62 | I −0.18 | I −0.33 | E +0.25 |
| EEGNet − CSOANet-v2 | I +1.49 | A +4.99 | A +17.30 | A +6.70 |
| ShallowConvNet − MI-BMInet | I −3.41 | B −4.23 | B −5.30 | I −2.21 |
| ShallowConvNet − CSOANet-v2 | I +0.70 | I +0.94 | A +12.33 | I +4.24 |
| MI-BMInet − CSOANet-v2 | A +4.12 | A +5.17 | A +17.63 | A +6.45 |
| ***Corrected*** | | | | |
| EEGNet − ShallowConvNet-MN | I +2.87 | I +0.56 | I +0.58 | I +1.45 |
| EEGNet − MI-BMInet | I −0.50 | I −0.18 | I −0.33 | E +0.25 |
| EEGNet − CSOANet-v2 | A +6.28 | A +4.99 | A +17.30 | A +6.70 |
| ShallowConvNet-MN − MI-BMInet | B −3.37 | I −0.74 | I −0.91 | I −1.21 |
| ShallowConvNet-MN − CSOANet-v2 | A +3.41 | A +4.43 | A +16.72 | A +5.25 |
| MI-BMInet − CSOANet-v2 | A +6.78 | A +5.17 | A +17.63 | A +6.45 |

## 4.4 Non-neutralities that remain after correction

**R1's other augmentations and ShallowConvNet-MN.** Without the crop, R1 still combines mixup, noise, time shift, channel dropout and label smoothing. Only R4 isolates them: it differs from R1nc in nothing else. Relative to R4, R1nc changed EEGNet by −0.35, MI-BMInet by +0.40 and CSOANet-v2 by +0.07 points, but ShallowConvNet-MN by −1.77 (−2.96, −0.49). ShallowConvNet-MN's change differed from the mean of the other three by −1.81 (−3.19, −0.50; p = 0.010, Holm within the family of two remaining non-neutralities). Against single architectures, with R4 as reference, the difference-in-differences was −1.42 (−2.83, −0.00; p = 0.088) relative to EEGNet and −2.17 (−3.82, −0.48; p = 0.016) relative to MI-BMInet. With R2 as reference, which also differs from R1nc in optimiser, schedule and checkpoint rule, the losses were 2.31 and 2.63 points; the interval of the first (1.82, 2.80) is the narrowest of its kind in the study, and its cluster-robust standard error (0.22) is smaller than the subject-level one (0.47), so we do not rely on it. The effect appears only with the constraints: for the unconstrained ShallowConvNet, R1nc − R4 was −0.56, because the constraints added 1.01 points under R4 but nothing under R1nc. It is therefore a dependence among augmentation, weight constraint and architecture, not a property of the augmentation alone. Which augmentation is responsible is not known, and the effect was not replicated in the independent test (Section 4.6).

**R3 and CSOANet-v2 across subjects.** R3 uses Adam at a learning rate of 10⁻², ten times that of the other recipes. Across subjects, CSOANet-v2's test accuracy was at or below 55 % in 14 of its 30 runs under R3. The failures differed by dataset: in Lee2019-MI, 10 of 15 runs stayed at chance and 9 were flagged by the registered rule (training accuracy ≤ 55 %), whereas in Cho2017, 4 of 15 runs were at or below 55 % and only 2 were flagged, and 7 learned partly (test accuracy 56–61 %). In 5 of the 10 folds, some seeds learned and others did not. Relative to R4, CSOANet-v2 lost 11.08 points more under R3 than the mean of the other three architectures (−15.75, −6.37; p = 0.002; Holm within its family, p = 0.004). This is a recipe × architecture interaction in these data. It did not occur elsewhere: within subjects, CSOANet-v2 under R3 reached 66.1 %, the highest cell under R3, with 2 of 162 subject-level runs flagged, and in the cross-subject PhysioNet-MI pilot it reached 76.4 % with no failure in its 5 runs (Section 4.5; Supplementary S3, S7.1). Diagnostic runs located the failure at the start of training (Supplementary S9.17). Rerun with the registered seeds, 12 of the 15 Lee2019-MI runs failed again, including all 10 that had failed before. In each of them the training loss stayed at ln 2 from the first epoch, validation accuracy never exceeded 55 % and the largest gradient norm stayed small (median 0.84): the network had collapsed to a constant output. Changing one component of R3 removed the failures in Lee2019-MI: a learning rate of 3 × 10⁻³, a 5-epoch warm-up, a batch of 64, or CSOANet-v2's max-norm constraint relaxed from 0.25 to 1.0 each left 0 of 15 runs at or below 55 % (mean test accuracy 65.8–70.1 %, against 71.6 % under R4). In Cho2017, where failures were rarer (6 of 15 in the rerun), each change left 1–3 such runs. The failure is therefore an early collapse under R3's large steps on small batches, made more likely by CSOANet-v2's tight constraint and prevented by any of the usual stabilisers. In the independent test it recurred in 25 of 30 runs (Section 4.6).

**The R2 checkpoint rule.** Selecting R2's checkpoint by validation accuracy (R2va) raised the four architectures by 1.45 points on average (0.27, 2.60; p = 0.008, a family of one): EEGNet 1.47, ShallowConvNet 2.57, MI-BMInet 1.09 and CSOANet-v2 0.66 (descriptive; only ShallowConvNet's interval excludes zero). With R2va in place of R2, the ShallowConvNet − CSOANet-v2 contrast between R4 and R2 fell from 3.30 (2.05, 4.53) to 1.38 (−0.11, 2.89), which is no longer significant but is not zero.

## 4.5 Within-subject evaluation

Within subjects (Lee2019-MI, 54 subjects, trained on session 1 and tested on session 2, 500 epochs), no registered hypothesis was supported: H1 χ²(3) = 7.6 (Holm p = 0.11), H2 χ²(9) = 20.2 (Holm p = 0.050) and H2b c̄ = 0.78 (95 % CI −3.05, 4.62). Accuracies were lower than across subjects (cell means 58–66 %), 124 of 2,592 subject-level runs were flagged, most of them EEGNet under R1 (42) and MI-BMInet (55 over the four recipes), and the pairwise intervals were wide (median half-width 4.6 points; 9 of 24 definitive; outcome intermediate). The order of the architectures also differed from the cross-subject one: CSOANet-v2 had the highest cell mean under R1, R3 and R4 and varied by less than 1 point across recipes, while EEGNet was lowest under three recipes (Supplementary Table S10.5). CSOANet-v2's own-recipe residual was 0.17 (−0.82, 1.16) and MI-BMInet's −1.42 (−2.52, −0.32). Here every subject has their own trained networks, so the training-run clustering of Section 3.3 does not arise. These runs used the registered R1, with the crop, and the unconstrained ShallowConvNet; they were not repeated with the corrected design.

## 4.6 Independent test

All 600 runs completed. One subject had too few trials and was excluded, leaving 86. Twenty-five runs were flagged, all of them CSOANet-v2 under R3 (8, 8 and 9 of the 10 runs in the three splits). Two of the three primary hypotheses were supported (Table 4). Removing the crop widened EEGNet's lead over CSOANet-v2 by 10.73 points (7.28, 14.18; Holm p = 0.0001), and relative to R4, R3 cost CSOANet-v2 20.01 points more than the other three architectures (−26.07, −13.96; Holm p = 0.0001). Both effects were similar in the three splits and held on the logit scale. HB was not supported: relative to R4, R1nc cost ShallowConvNet-MN 0.80 points more than the others (−2.15, 0.54; Holm p = 0.21).

The crop lowered every architecture, by more than in Lee2019-MI and Cho2017: EEGNet by 14.61 points (71.1 % under R1, 85.7 % under R1nc), MI-BMInet by 7.13, ShallowConvNet-MN by 6.41 and CSOANet-v2 by 3.88. Of the nine neutrality contrasts, one was equivalent within ±2 points, two differed from zero and six were neither. The two differences concerned R2 against R4: relative to R4, R2 favoured CSOANet-v2 by 3.44 points (0.05, 6.83) against EEGNet and by 4.58 (0.23, 8.94) against MI-BMInet; neither was significant on the logit scale. Without the crop, EEGNet, MI-BMInet and ShallowConvNet-MN reached 85–87 % under every recipe except R3, and CSOANet-v2 was again the least accurate (72–76 %). With training-run clusters, 11, 13 and 11 of the 24 pairwise conclusions were definitive in the three splits (Supplementary S11).

**Table 4.** Independent test (Dreyer2023, 86 subjects, three subject splits; percentage points). Estimates are means over splits; 95 % CIs use the conservative standard error (t, 9 df). Primary hypotheses are Holm-adjusted together; the per-architecture effects are descriptive.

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

# 5 Discussion

## 5.1 Was the shared recipe neutral?

As registered, no: the recipe developed with our model narrowed that model's gap to EEGNet by 3.5 points relative to a published recipe, and the interval stays clear of zero when shared training runs are taken into account. The rest of this section is post hoc. Most of the registered effect came from a defect in that recipe: a crop that harmed the other architectures more than ours. With the crop removed and the constrained ShallowConvNet, the large interaction disappeared, but two smaller non-neutralities remained in the cross-subject data. The rest of R1's augmentation cost the constrained ShallowConvNet about 1.8 points relative to the other three architectures. R3, the recipe published with MI-BMInet, left CSOANet-v2 at or near chance in 14 of 30 runs; this happened across subjects in Lee2019-MI and Cho2017, but not within subjects or in the cross-subject PhysioNet-MI pilot, so it depends on the data. In the rest of the design we detected no interaction, but with ten clusters we could not show its absence either. The independent test confirmed the crop's bias toward CSOANet-v2 and R3's failure with it, both with larger effects, did not confirm the ShallowConvNet-MN effect, and found that R2 favoured CSOANet-v2 relative to R4 by 3–5 points (Section 4.6).

The broader point is not that this recipe was biased, but how the bias arose. The crop was in the recipe developed with one of the compared models, and that model was the one least harmed by it, probably because of how its classification head pools over time, so the defect favoured its proposer without anything in that model's own results to reveal it. We suggest, as a hypothesis, that such defects are least likely to be noticed in the recipe a model was developed with. The study shows how a shared recipe can bias a comparison; it does not estimate how often this happens.

## 5.2 What the crop shows about augmentation checks

A train/test consistency check would have caught only part of the crop's effect. Under R1ct, with training and test windows cropped alike, the baselines still lost 2–3 points and CSOANet-v2 none (Figure 5). What remained was the shift of the kept segment, which matters to classifiers with position-dependent weights and little to one that averages over time (Section 4.2). A difference in temporal kernel length is not the reason, since EEGNet and CSOANet-v2 use the same 125-sample kernel. Of two other candidates, zero-filled samples entering the batch-normalisation statistics can be ruled out (Section 4.2); CSOANet-v2's lower training accuracy (76 % outside R3, against 80–86 % for the others) has not been tested. On its own development data, PhysioNet-MI, the crop cost CSOANet-v2 2.48 points and EEGNet 3.68 (two seeds): the asymmetry was small there, whereas on Dreyer2023 it was 10.7 points (Section 5.6). The practical check is the one that found the defect here: turn each augmentation off, one at a time, for every compared architecture, not only for the proposed one.

## 5.3 The training run as a unit of uncertainty

The registered H3 result survived when subjects were treated as independent and was lost under the small-sample correction appropriate for ten clusters, and the same correction moved the corrected design from B1 to intermediate. That cross-validation estimates are correlated and their naive variances too small is well known (Nadeau and Bengio, 2003; Bengio and Grandvalet, 2004). In cross-subject EEG benchmarks there is a further, specific source: all test subjects of a fold are scored by one trained network, and in a pairwise difference the subject variance cancels while this training-run component does not average out. Intervals that treat subjects as independent are therefore too narrow, and so were the registered power calculations (Supplementary S8). With only ten clusters the cluster-robust standard error is itself noisy and can fall below the subject-level one (Section 4.4). The ten clusters are also not independent, since two folds of one dataset share about three quarters of their training subjects; repeated splits would reduce this, and the independent test uses three.

## 5.4 Conflict of interest and the earlier CSOANet study

The first author developed CSOANet and R1; the other authors were not involved in either. To limit the influence of this interest, we registered the direction of H2b and all thresholds in advance, included two recipes published by others, and made the own-recipe rules asymmetric against our model. CSOANet-v2 was the least accurate architecture under every recipe in the cross-subject evaluation, registered or corrected.

The crop implementation comes from the code of the original CSOANet study (Gao and Diniz, 2026). Re-reading that code, we found that its comparison had the problem this study examines, and more: the proposed model was trained with a different and more extensive recipe than the baselines (AdamW, label smoothing and augmentation, against Adam without augmentation), the published Methods described a single recipe for all, and in its within-subject analysis every model's checkpoint was selected on the evaluation fold. We are submitting a correction to that journal [reference to be added on receipt; José Miguel Diniz, its co-author, to confirm that he has seen and agrees with this paragraph].

## 5.5 Limitations

- **Most conclusions are post hoc.** The corrected design was defined after the registered results were known, and its tests are exploratory; the independent test confirmed two of the three non-neutralities it tested. The corrected design's R2, R3 and R4 cells for EEGNet, MI-BMInet and CSOANet-v2 are the registered runs.
- **Mixed precision.** All runs used mixed precision. It caused ShallowConvNet's non-finite losses under R3 (Section 4.1) and may have affected other runs with large gradients; the registered results are reported as run.
- **We kept a baseline we knew to be handicapped.** Before the confirmatory runs, the documented reference check showed that our ShallowConvNet, which matches the current braindecode model definition, was 5.9 points below its reference because it lacked max-norm constraints, which the original training procedure applied (Schirrmeister et al., 2017). We kept it because it had shown no disadvantage in the binary pilot (Supplementary S7.2). That judgement was wrong for R2 and R3. A failed reference check should stop a comparison until the baseline matches its original training procedure.
- **Scope.** Two-class motor imagery, two datasets and four compact convolutional architectures, one of them ours and the least accurate. There are no FBCSP or Riemannian baselines and no more recent architectures such as EEG-TCNet (Ingolfsson et al., 2020).
- **Recipes are packages.** R1, R2 and R3 differ in several components at once. Only R1 against R4, and the post hoc variants of R1 and R2, isolate one, and the R1 variants do so only approximately. None of our recipes was developed independently of the compared models: R2 and R3 are the own recipes of EEGNet and MI-BMInet and R4 derives from R1.
- **Baseline implementations.** EEGNet's published 500 epochs were shortened to 100, and MI-BMInet's dropout is not stated in its paper (Supplementary S1).
- **Splits, validation and seeds.** One split seed in the main datasets (three in the independent test); about four validation subjects per fold; three seeds per cell, with seed variability larger than the SESOI in most cells.
- **Models.** The confirmatory driver did not retain trained models; all models from the follow-up runs are retained.

## 5.6 What the independent test adds

The independent test was the only confirmatory test of the post hoc conclusions. It confirmed the two that concern our own model, with larger effects than in the data that had suggested them: the crop favoured CSOANet-v2, and R3 often failed to train it. It did not confirm the effect against ShallowConvNet-MN, which had depended on the weight constraint and was the smallest of the three (power 0.56); we no longer claim it. The equivalence analysis could not establish that the rest of the design is neutral, as its power had led us to expect, and it showed a recipe dependence not seen in the main datasets, R2 against R4 for CSOANet-v2. The crop's effect on the EEGNet − CSOANet-v2 gap was 1.2 points on PhysioNet-MI, 4.8 in Lee2019-MI and Cho2017, and 10.7 on Dreyer2023. We do not know why it varies so much between datasets; one possibility is where in the window the motor-imagery response falls, which differs between paradigms.

# 6 Conclusion

As registered, the shared recipe changed this comparison of four compact motor-imagery decoders and favoured the model it was developed with. Post hoc, most of that came from a defect in that recipe, a crop that harmed the other architectures more than ours, and a preregistered test on an independent dataset confirmed this with a larger effect. The test also confirmed that a published recipe, R3, often failed to train our model; diagnostic runs traced this to an early collapse that a lower learning rate, a warm-up, a larger batch or a looser weight constraint each prevented. A third post hoc effect, against the constrained ShallowConvNet, was not replicated, and the neutrality of the rest of the design could not be shown.

Comparisons of compact decoders should:

- switch each augmentation off, one at a time, for every compared architecture, and check that it is applied consistently at training and test;
- reproduce each baseline's original training procedure, including weight constraints, and not proceed while a reference check fails;
- when a recipe fails for only some architectures, check numerical precision and early training before attributing the failure to the architecture;
- state who designed the shared recipe, and include a recipe developed independently of every compared model, which this study did not;
- treat the training run, not only the subject, as a unit of uncertainty, and report difference-in-differences with intervals rather than only changes of category.

# Declarations

**Data availability.** Lee2019-MI, Cho2017 and Dreyer2023 are public and were accessed through MOABB 1.7.2. All per-subject, per-seed results (float32 and int8) are released with the paper in the OSF project (osf.io/hfnkm). Models from the registered runs were not retained and can be regenerated with the frozen code and the registered seeds, up to GPU non-determinism; models from all follow-up runs are retained and will be archived with the code.

**Code availability.** All code is in the first author's GitHub account (jabarrick). Confirmatory code: github.com/jabarrick/recipe-x-arch, tag v1.0-frozen (commit a44e5933). The confirmatory driver is at tag v1.1-frozen (commit 1a7ba7b8; Amendment 2). The code is archived at Zenodo (DOI [to be minted at submission]). Pilot code: branch csoanet-v2-deploy of github.com/jabarrick/CSOANet2026.

**Preregistration.** OSF 8st47, DOI 10.17605/OSF.IO/8ST47, registered 1 November 2026:

- Amendment 1 (code freeze and analysis-plan addendum) was public on 13 November 2026.
- Amendment 2 (freeze of the confirmatory driver) was public on 15 November 2026.

- Both were public before the first confirmatory download, on 15 November 2026.

Deviations are listed in Supplementary S4.

**Author contributions (CRediT).** Yu Gao: conceptualisation, methodology, software, investigation, formal analysis, writing — original draft. Yimin Zhang: validation, writing — review and editing. Ricardo P. M. Cruz: validation, writing — review and editing, supervision.

**Competing interests.** The first author developed CSOANet and the R1 training recipe evaluated in this study; the other authors were not involved in either. The study was preregistered with directional hypotheses and decision thresholds set before data access, to limit the influence of this interest (Sections 3.3 and 5.4). The preregistered own-recipe analysis returned the reading unfavourable to the authors' model, and the authors' model was the least accurate under every recipe. No other competing interests.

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

Dreyer, P., Roc, A., Pillette, L., Rimbert, S., & Lotte, F. (2023). A large EEG database with users' profile information for motor imagery brain-computer interface research. *Scientific Data*, 10, 580. https://doi.org/10.1038/s41597-023-02445-z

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

Touvron, H., Vedaldi, A., Douze, M., & Jégou, H. (2019). Fixing the train-test resolution discrepancy. In *Advances in Neural Information Processing Systems 32* (pp. 8252–8262).

Wang, X., Hersche, M., Magno, M., & Benini, L. (2024). MI-BMInet: an efficient convolutional neural network for motor imagery brain–machine interfaces with EEG channel selection. *IEEE Sensors Journal*, 24(6), 8835–8847. https://doi.org/10.1109/JSEN.2024.3353146

Wightman, R., Touvron, H., & Jégou, H. (2021). ResNet strikes back: an improved training procedure in timm. arXiv:2110.00476.

Wimpff, M., Gizzi, L., Zerfowski, J., & Yang, B. (2024). EEG motor imagery decoding: a framework for comparative analysis with channel attention mechanisms. *Journal of Neural Engineering*, 21(3), 036020. https://doi.org/10.1088/1741-2552/ad48b9

Wobbrock, J. O., Findlater, L., Gergle, D., & Higgins, J. J. (2011). The aligned rank transform for nonparametric factorial analyses using only ANOVA procedures. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems* (pp. 143–146). https://doi.org/10.1145/1978942.1978963

