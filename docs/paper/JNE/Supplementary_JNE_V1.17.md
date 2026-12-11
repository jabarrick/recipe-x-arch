---
title: "Supplementary material — Is a shared training recipe neutral?"
subtitle: "Supplementary material for submission to Journal of Neural Engineering — V1.17 (11 December 2026), accompanying manuscript JNE V1.30 (author-year V1.41). Sections S9.18–S9.25 and S4 rows 29–34 are new in this version; since manuscript V1.24 the wild cluster bootstrap intervals of the main text are obtained by inverting the test, and S9.22 lists every exploratory contrast in that form (the tables of S9.12–S9.16 keep the earlier bootstrap-t intervals, which differ by at most 0.3 points). Labels such as V1.12 in this document refer to the author-year drafts of the manuscript (JNE V1.12 = author-year V1.23). F1 and F2 are the preregistered families: F1 is the cross-subject evaluation (Lee2019-MI and Cho2017; F1a and F1b), F2 the within-subject evaluation (Lee2019-MI). An architecture's *own recipe* is the recipe it was published with (EEGNet: R2; MI-BMInet: R3; CSOANet-v2: R1); the preregistration, the S4 log and the record quoted in S7.2 call it the *home* recipe, and keep that term."
---

**Title:** Supplementary methods and data

**Description:** Recipes and search space, exclusions, result files, deviations log, quantisation, reporting checklist, pilots, power simulation, all post hoc analyses, moved tables and the independent test.

# S1 Recipes and the condition-T search space

Registered recipes R1–R4 are given in the main text (Table 1). The search space and the 24 configurations below were fixed on 10 November 2026, before the T′ search was run, and are shared by all architectures.

The registration (OSF 8st47) and the outline name the dimensions of the condition-T search — *24 configurations drawn at random from a fixed space: optimiser, learning rate log-uniform [1e-4, 1e-2], schedule, batch size, each augmentation on/off, label smoothing, model-selection rule* — but do not enumerate the levels of each dimension. They are enumerated here, committed before any T′ run, and implemented in `train/configurable.py`. Recorded in S4 as a specification, not a change.

#### Levels

| Dimension | Levels | Sampling |
|---|---|---|
| Optimiser | Adam; AdamW (weight decay 1e-3) | uniform |
| Learning rate | [1e-4, 1e-2] | log-uniform (registered) |
| Schedule | constant; cosine to 0.01 × lr; step ×0.1 at 40 % and 80 % of epochs | uniform |
| Batch size | 16; 32; 64 | uniform |
| Gaussian noise (σ 0.02) | off; on | uniform |
| Circular time shift (±5 samples) | off; on | uniform |
| Random crop (90 %, zero-padded) | off; on | uniform |
| Channel dropout (10 %) | off; on | uniform |
| Mixup (α 0.2) | off; on | uniform |
| Label smoothing | 0; 0.1 | uniform |
| Model selection | early stopping on validation balanced accuracy, patience 15, best checkpoint; all epochs, lowest validation loss | uniform |

Epochs follow the protocol (cross-subject 100, within-subject 500). Augmentation magnitudes are those of R1. Weight constraints belong to the architecture and are not searched.

The four registered recipes are points of this space (R3's Adam ε = 1e-7 aside): R1 = AdamW, 1e-3, cosine, 64, all five augmentations, LS 0.1, early stopping; R2 = Adam, 1e-3, constant, 64, none, LS 0, lowest validation loss; R3 = Adam, 1e-2, step, 16, none, LS 0, lowest validation loss; R4 = AdamW, 1e-3, cosine, 64, none, LS 0, early stopping.

#### The 24 draws

Drawn once with `numpy.random.default_rng(20261101)` (the registration date), independently per dimension, and **the same 24 configurations are used for every architecture**, so the budget is equal and the search is paired across architectures. The registered recipes are not among the draws.

| id | optimiser | lr | schedule | batch | augmentations | ls | selection |
|---|---|---|---|---|---|---|---|
| 0 | adamw | 5.20e-04 | cosine | 32 | crop | 0.1 | val_acc_es |
| 1 | adam | 3.40e-04 | cosine | 32 | none | 0.0 | val_acc_es |
| 2 | adamw | 1.83e-03 | constant | 32 | noise+crop+chdrop+mixup | 0.1 | val_acc_es |
| 3 | adamw | 3.91e-03 | cosine | 16 | noise+shift+crop+mixup | 0.0 | val_acc_es |
| 4 | adamw | 8.22e-04 | step | 64 | noise+shift+mixup | 0.0 | val_acc_es |
| 5 | adam | 6.74e-04 | cosine | 32 | shift+crop | 0.0 | val_acc_es |
| 6 | adam | 8.28e-03 | cosine | 64 | shift+crop+mixup | 0.1 | val_acc_es |
| 7 | adam | 4.56e-03 | cosine | 64 | noise+shift+crop+chdrop+mixup | 0.0 | val_acc_es |
| 8 | adamw | 1.66e-04 | step | 32 | noise+crop+chdrop | 0.1 | val_loss_all |
| 9 | adamw | 1.85e-03 | cosine | 64 | noise | 0.0 | val_loss_all |
| 10 | adam | 3.06e-03 | step | 64 | noise+shift+chdrop | 0.0 | val_loss_all |
| 11 | adam | 6.95e-03 | step | 16 | noise+shift+crop+mixup | 0.0 | val_loss_all |
| 12 | adam | 1.02e-04 | constant | 32 | noise+shift+chdrop+mixup | 0.1 | val_loss_all |
| 13 | adamw | 2.53e-03 | step | 32 | noise | 0.0 | val_acc_es |
| 14 | adamw | 1.10e-04 | constant | 32 | noise+shift+mixup | 0.0 | val_acc_es |
| 15 | adamw | 5.00e-04 | cosine | 32 | shift+crop | 0.1 | val_acc_es |
| 16 | adam | 4.19e-04 | step | 32 | shift+chdrop+mixup | 0.0 | val_loss_all |
| 17 | adamw | 1.35e-04 | cosine | 16 | noise+shift+mixup | 0.1 | val_acc_es |
| 18 | adam | 6.71e-03 | constant | 16 | noise+shift+crop | 0.1 | val_acc_es |
| 19 | adamw | 9.88e-03 | step | 64 | noise+shift+chdrop | 0.1 | val_acc_es |
| 20 | adam | 3.53e-04 | constant | 64 | mixup | 0.0 | val_acc_es |
| 21 | adamw | 4.18e-03 | step | 16 | shift+crop | 0.1 | val_acc_es |
| 22 | adamw | 2.00e-04 | cosine | 64 | noise | 0.1 | val_loss_all |
| 23 | adam | 1.38e-04 | cosine | 16 | noise+shift+mixup | 0.0 | val_acc_es |

#### Scoring and selection




- **T′** (Amendment 1 §3.4): PhysioNet-MI left vs right (runs 4/8/12; S088, S092, S100, S104 excluded), fold 1 of the pilot split (`make_folds`, split seed 0, 10 % validation subjects). Each configuration is trained on fold 1's training subjects and scored on fold 1's validation subjects as the mean over seeds 0 and 1 of validation balanced accuracy at the selected checkpoint. Fold 1's test subjects are not used. The best configuration per architecture (ties: lower id) is T′ and is applied unchanged to every confirmatory cell.
- **T** (registration): the same 24 configurations and scoring rule on the training and validation subjects of fold 1 of each confirmatory cross-subject cell, or on session 1 of the 10 lowest-ID subjects in the within-subject cell.

- Disclosed: the validation subjects both stop training (under the early-stopping rule) and score the configuration, so the selected score is optimistic (winner's curse). This is the registered procedure.

### Fidelity of the own recipes

| Own-recipe pair | Published recipe | Change in this study | Reason |
|---|---|---|---|
| EEGNet + R2 | Adam (default lr 1e-3), 500 epochs, lowest validation loss; batch size not stated (Lawhern et al., 2018) | cross-subject E = 100, B = 64; within-subject E = 500, B = 32 | protocol unification, fixed at registration |
| MI-BMInet + R3 | cross-subject recipe: Adam 1e-2 → 1e-3 → 1e-4 at epochs 0 / 40 / 80, 100 epochs, batch 16, with N_k = 16, N_f = 128 (Wang et al., 2024, PhysioNet); within-subject recipe on BCI IV 2a was Adam 1e-3 constant, 500 epochs, batch 32 | cross-subject E = 100 (equal to published), batch 16 kept, schedule at 40 % / 80 % of epochs; network kept at N_k = 32, N_f = 64 (the authors' BCI IV 2a configuration); within-subject E = 500 under R3 is not the published within-subject recipe | protocol unification, fixed at registration |
| CSOANet-v2 + R1 | CSOANet recipe | none | derives from the recipe used for CSOANet in Gao and Diniz (2026); finalised for CSOANet-v2 in this project's pilot work |

### Configurations selected by condition T (confirmatory) and T′ (pilot data)

| unit   | architecture   |   config |   search_score |   test_mean |
|:-------|:---------------|---------:|---------------:|------------:|
| F1a    | EEGNet         |       13 |          86.69 |       80.30 |
| F1a    | ShallowConvNet |       10 |          83.25 |       76.25 |
| F1a    | MI-BMInet      |       19 |          85.25 |       80.10 |
| F1a    | CSOANet-v2     |       20 |          72.50 |       71.55 |
| F1b    | EEGNet         |       19 |          65.18 |       72.26 |
| F1b    | ShallowConvNet |       19 |          64.23 |       70.35 |
| F1b    | MI-BMInet      |       19 |          63.69 |       72.99 |
| F1b    | CSOANet-v2     |        4 |          58.21 |       68.63 |
| F2     | EEGNet         |       21 |          83.67 |       62.52 |
| F2     | ShallowConvNet |       23 |          83.45 |       63.71 |
| F2     | MI-BMInet      |        3 |          84.71 |       64.77 |
| F2     | CSOANet-v2     |        3 |          91.53 |       66.44 |

*Search score: mean validation balanced accuracy over scoring seeds 0 and 1 on the unit's tuning split. Test mean: mean test balanced accuracy of the selected configuration over all subjects and seeds. The two are computed on different subjects; their difference is not an estimate of the winner's curse (main text 4.3).*

T′ selections (PhysioNet-MI, before the code freeze): EEGNet #10; ShallowConvNet #1; MI-BMInet #13; CSOANet-v2 #10.

# S2 Subject exclusions, fold assignment and flagged runs

**Exclusions.** No subject was excluded in any unit (80 %-of-200-trials rule; MOABB 1.7.2). Lee2019-MI: 54 subjects × 200 trials (100 per session). Cho2017: 52 subjects, 49 with 200 trials and 3 with 240.

**Fold assignment, F1 (cross-subject, 5 folds; subject numbers within each dataset).** Fold 1 is the tuning fold of condition T.

| dataset    |   fold | subject                                               |
|:-----------|-------:|:------------------------------------------------------|
| Cho2017    |      1 | 005, 011, 012, 019, 024, 028, 029, 035, 036, 037, 039 |
| Cho2017    |      2 | 002, 003, 004, 007, 021, 022, 023, 025, 041, 044, 050 |
| Cho2017    |      3 | 001, 009, 017, 018, 020, 027, 031, 038, 046, 048      |
| Cho2017    |      4 | 010, 013, 014, 026, 033, 043, 045, 047, 049, 051      |
| Cho2017    |      5 | 006, 008, 015, 016, 030, 032, 034, 040, 042, 052      |
| Lee2019_MI |      1 | 005, 011, 012, 019, 024, 028, 029, 035, 036, 037, 046 |
| Lee2019_MI |      2 | 002, 003, 004, 007, 021, 022, 023, 025, 043, 051, 052 |
| Lee2019_MI |      3 | 001, 009, 017, 018, 020, 027, 031, 038, 044, 048, 050 |
| Lee2019_MI |      4 | 010, 013, 014, 026, 033, 039, 041, 045, 047, 049, 053 |
| Lee2019_MI |      5 | 006, 008, 015, 016, 030, 032, 034, 040, 042, 054      |

**Flagged runs, F1.** One row per (dataset, architecture, recipe, reason); 41 of 480 runs in total.

| dataset    | architecture   | recipe   | reason                               |   runs |
|:-----------|:---------------|:---------|:-------------------------------------|-------:|
| Cho2017    | ShallowConvNet | R3       | non-finite loss after seed+100 retry |     15 |
| Cho2017    | CSOANet-v2     | R3       | training bacc ≤ 55 %                 |      2 |
| Lee2019_MI | ShallowConvNet | R3       | non-finite loss after seed+100 retry |     15 |
| Lee2019_MI | CSOANet-v2     | R3       | training bacc ≤ 55 %                 |      9 |

**Flagged runs, F2 (subject-level runs; 124 of 2,592).**

| architecture   |   R1 |   R2 |   R3 |   R4 |
|:---------------|-----:|-----:|-----:|-----:|
| EEGNet         |   42 |    6 |    0 |    2 |
| ShallowConvNet |    7 |    0 |    3 |    1 |
| MI-BMInet      |   16 |   10 |   21 |    8 |
| CSOANet-v2     |    1 |    4 |    2 |    1 |

# S3 Results files and seed variability

Per-subject × architecture × recipe × seed results (float32 and int8 balanced accuracy, float32–int8 agreement, training and validation accuracy at the selected checkpoint, epochs, failure flag) are released as CSV files in the OSF project and the repository: `F1a_long.csv`, `F1b_long.csv`, `F2_long.csv`, and for conditions T and T′ `*_T_long.csv`, `*_Tprime_long.csv`, `*_T_search.csv`.

**Median subject-level seed SD per cell (points), F1.** The median exceeds the 2-point SESOI in 13 of 16 cells.

| architecture   |   R1 |   R2 |   R3 |   R4 |
|:---------------|-----:|-----:|-----:|-----:|
| EEGNet         | 2.29 | 1.80 | 2.27 | 1.76 |
| ShallowConvNet | 2.50 | 2.47 | 2.75 | 2.02 |
| MI-BMInet      | 2.48 | 2.54 | 2.57 | 1.89 |
| CSOANet-v2     | 2.36 | 3.25 | 3.94 | 2.75 |

**Median subject-level seed SD per cell (points), F2.** All 16 cells exceed 2 points.

| architecture   |   R1 |   R2 |   R3 |   R4 |
|:---------------|-----:|-----:|-----:|-----:|
| EEGNet         | 5.11 | 3.79 | 2.94 | 3.51 |
| ShallowConvNet | 4.02 | 3.61 | 3.51 | 3.89 |
| MI-BMInet      | 3.91 | 3.61 | 3.89 | 4.04 |
| CSOANet-v2     | 4.15 | 3.91 | 3.65 | 4.65 |

**Cell means, F2 (within-subject, Lee2019-MI, N = 54; float32 %).** No F2 hypothesis was supported. Unlike in F1, CSOANet-v2 has the highest cell mean under R1, R3 and R4.

| architecture   |   R1 |   R2 |   R3 |   R4 |
|:---------------|-----:|-----:|-----:|-----:|
| EEGNet         | 57.7 | 58.6 | 59.7 | 58.0 |
| ShallowConvNet | 61.3 | 62.1 | 58.3 | 61.4 |
| MI-BMInet      | 61.8 | 66.2 | 61.0 | 63.4 |
| CSOANet-v2     | 65.2 | 65.4 | 66.1 | 65.4 |

**Cell diagnostics, F1 (post hoc, V1.1).** Median selected epoch and median epochs run per run; mean training and validation balanced accuracy at the selected checkpoint (training accuracy on un-augmented training trials); mean test accuracy.

| architecture   | recipe   |   best_epoch |   epochs_run |   train_acc |   val_acc |   test |
|:---------------|:---------|-------------:|-------------:|------------:|----------:|-------:|
| EEGNet         | R1       |         23.0 |         38.0 |        74.7 |      71.3 |   70.6 |
| EEGNet         | R2       |         43.5 |        100.0 |        82.6 |      76.8 |   75.9 |
| EEGNet         | R3       |         60.0 |        100.0 |        82.1 |      76.9 |   76.6 |
| EEGNet         | R4       |         27.0 |         42.0 |        82.9 |      77.8 |   76.8 |
| ShallowConvNet | R1       |         18.0 |         33.0 |        83.1 |      70.9 |   69.8 |
| ShallowConvNet | R2       |          6.5 |        100.0 |        83.1 |      71.7 |   71.9 |
| ShallowConvNet | R3       |         11.0 |         25.5 |        77.4 |      72.2 |   71.6 |
| ShallowConvNet | R4       |         16.5 |         31.5 |        92.9 |      74.8 |   74.4 |
| MI-BMInet      | R1       |         39.0 |         54.0 |        81.4 |      73.9 |   73.2 |
| MI-BMInet      | R2       |         20.0 |        100.0 |        84.9 |      76.1 |   76.1 |
| MI-BMInet      | R3       |         24.5 |        100.0 |        85.2 |      77.5 |   76.9 |
| MI-BMInet      | R4       |         20.5 |         35.5 |        86.5 |      76.7 |   76.6 |
| CSOANet-v2     | R1       |         18.0 |         33.0 |        73.6 |      69.6 |   69.1 |
| CSOANet-v2     | R2       |         63.5 |        100.0 |        78.1 |      71.2 |   70.9 |
| CSOANet-v2     | R3       |         62.5 |        100.0 |        60.9 |      58.5 |   59.3 |
| CSOANet-v2     | R4       |         19.0 |         34.0 |        76.7 |      70.6 |   70.1 |

**CSOANet-v2 × R3, run level (post hoc, V1.2).** Training and validation balanced accuracy at the selected checkpoint and mean test accuracy of the run's test subjects. Flag = 1: training accuracy ≤ 55 % (registered rule). Nine unflagged runs have training accuracy of 55–62 %; their test accuracy is mostly near chance (50–61 %, one run 70 %).

| dataset    |   fold |   seed |   train_acc |   val_acc |   test |   training_failure |
|:-----------|-------:|-------:|------------:|----------:|-------:|-------------------:|
| Lee2019_MI |      5 |      1 |        50.0 |      52.9 |   52.8 |                  1 |
| Lee2019_MI |      1 |      2 |        50.0 |      50.0 |   50.0 |                  1 |
| Lee2019_MI |      4 |      0 |        50.0 |      50.0 |   50.0 |                  1 |
| Lee2019_MI |      2 |      0 |        50.9 |      50.8 |   51.3 |                  1 |
| Lee2019_MI |      2 |      1 |        51.0 |      49.6 |   50.0 |                  1 |
| Lee2019_MI |      3 |      2 |        51.4 |      49.2 |   50.2 |                  1 |
| Lee2019_MI |      4 |      2 |        51.9 |      52.0 |   51.6 |                  1 |
| Cho2017    |      4 |      1 |        52.6 |      54.9 |   55.6 |                  1 |
| Lee2019_MI |      4 |      1 |        52.7 |      51.9 |   52.5 |                  1 |
| Lee2019_MI |      3 |      0 |        52.9 |      51.4 |   50.0 |                  1 |
| Cho2017    |      3 |      2 |        54.8 |      59.7 |   53.4 |                  1 |
| Lee2019_MI |      1 |      1 |        55.2 |      53.0 |   52.8 |                  0 |
| Cho2017    |      3 |      1 |        55.7 |      58.8 |   50.2 |                  0 |
| Cho2017    |      4 |      0 |        56.8 |      50.6 |   60.8 |                  0 |
| Cho2017    |      5 |      2 |        57.1 |      51.7 |   53.2 |                  0 |
| Cho2017    |      3 |      0 |        58.7 |      55.4 |   51.2 |                  0 |
| Cho2017    |      1 |      0 |        59.4 |      53.5 |   56.2 |                  0 |
| Cho2017    |      1 |      2 |        59.6 |      55.1 |   58.3 |                  0 |
| Cho2017    |      1 |      1 |        59.7 |      51.9 |   60.2 |                  0 |
| Cho2017    |      4 |      2 |        61.7 |      55.0 |   70.2 |                  0 |
| Cho2017    |      5 |      1 |        65.5 |      54.0 |   57.4 |                  0 |
| Cho2017    |      2 |      1 |        71.6 |      71.1 |   75.7 |                  0 |
| Cho2017    |      2 |      0 |        72.1 |      68.9 |   76.0 |                  0 |
| Lee2019_MI |      1 |      0 |        73.3 |      69.2 |   75.7 |                  0 |
| Cho2017    |      5 |      0 |        73.5 |      70.5 |   60.4 |                  0 |
| Cho2017    |      2 |      2 |        74.1 |      72.6 |   75.9 |                  0 |
| Lee2019_MI |      3 |      1 |        74.3 |      78.1 |   68.1 |                  0 |
| Lee2019_MI |      5 |      0 |        75.4 |      70.4 |   71.8 |                  0 |
| Lee2019_MI |      2 |      2 |        75.6 |      69.4 |   70.1 |                  0 |
| Lee2019_MI |      5 |      2 |        78.0 |      72.5 |   65.8 |                  0 |

# S4 Preregistration deviations and post-freeze changes

Registration: OSF 8st47 (1 Nov 2026). Decision rules and analysis code first frozen at f3fc1449 (2026-11-08T09:09:39Z), before the binary pilot; the confirmatory code including training components frozen at tag v1.0-frozen (a44e5933, 2026-11-13); the confirmatory driver at tag v1.1-frozen (1a7ba7b, 2026-11-15, Amendment 2).
*Draft labels.* Labels such as V1.1–V1.6 in S4 and S9 refer to the internal drafts of this manuscript current when each analysis was added; references in those rows to sections or tables of a draft are kept as recorded and may not match the submitted numbering.

Every change to `docs/decision_rules.md` or to the analysis code after f3fc1449, and every post-download fix to data-loading code, is one row here. "Before results" = made before any confirmatory run.

| # | Date (UTC) | Commit | File(s) | Registered / frozen text | Change | Reason | Before results? | Affects a decision rule? |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-08 | 2312659 | docs/decision_rules.md | change-log row with a placeholder for the freeze hash | freeze commit hash and time recorded | self-reference only | yes | no |
| 2 | 2026-11-08 | 558ac92 | docs/decision_rules.md §5 | reference figures marked `[TO VERIFY]`; MI-BMInet recipe described only as "published recipe" | reference figures filled: EEGNet-8,2 60.46 % and ShallowConvNet 72.47 % from the MOABB benchmark (within-session 5-fold, BNCI2014-001); MI-BMInet 76.03 % from Wang et al. 2024 (session 1→2). Note added that R3 is MI-BMInet's cross-subject recipe, not its BCI IV 2a recipe | Lawhern 2018 gives no numeric within-subject figure; Schirrmeister 2017 figures are for cropped training; Wang 2024 uses different recipes for 2a and PhysioNet | yes | no — tolerance (±3) and handling rule unchanged; home mapping unchanged (defined on F1) |
| 3 | 2026-11-10 | 531c7fa | docs/S1_search_space.md, train/configurable.py | registration names the condition-T search dimensions (optimiser, lr log-uniform [1e-4, 1e-2], schedule, batch, each augmentation on/off, label smoothing, selection rule) without enumerating levels | levels enumerated; 24 configurations drawn once with seed 20261101 and shared across architectures; scoring = mean val balanced accuracy over seeds 0 and 1 | specification needed to run T′; made before any T′ or T run | yes | no — fills an unenumerated registered space; does not touch H1–H3 rules |
| 4 | 2026-11-10 | 531c7fa | train/baseline_repro.py | decision_rules §5: "protocol of the reference figure matched as closely as the pipeline allows" | MOABB reference protocol taken from the v1.1.2 Keras pipeline files (8–32 Hz, per-time-sample channel z-score, last-20 % validation, EarlyStopping/ReduceLROnPlateau patience 75, final weights); model definitions kept as in the study | makes "matched protocol" concrete before any baseline run | yes | no |
| 5 | 2026-11-11 | 588d023 | train/baseline_repro.py | decision_rules §5: if outside tolerance, "the implementation is checked once against the reference and the check is documented" | diagnostic option `ShallowConvNet+MOABB-maxnorm` added (study ShallowConvNet + MOABB Keras max-norm 2.0 / 0.5), reported descriptively in S7; study model unchanged | ShallowConvNet reproduced 66.62 vs 72.47 (−5.85), outside ±3; this is the documented check | yes (before any confirmatory run) | no — model, tolerance and handling unchanged |
| 6 | 2026-11-15 | 1a7ba7b (tag v1.1-frozen) | train/confirmatory.py (new) | Amendment 1 §2 states that tag v1.0-frozen (a44e5933) is the frozen confirmatory code | v1.0-frozen contained the analysis code, the recipes, models, constraints, training loop (train/configurable.py), quantisation and the pilot/T′/baseline drivers, but not the orchestration that runs the confirmatory units (MOABB loading of Lee2019-MI and Cho2017, F1/F2 folds and splits, seeds 0–2, T search per unit, T′ application, int8 export and operator coverage). That driver was written after v1.0-frozen, dry-run only on synthetic data, and frozen at tag v1.1-frozen before any confirmatory download; recorded on OSF as Amendment 2. Early stopping under R1/R4 uses validation balanced accuracy (pilot driver: plain accuracy); classes are balanced, and S1 already specifies balanced accuracy. | omission in the freezing order, noticed before any confirmatory data access | yes (no confirmatory data downloaded) | no — no rule, threshold or analysis changed |
| 7 | 2026-11-17 | c804e98 | train/confirmatory.py `load_unit` (data-loading layer, post-download) | registration: MOABB 1.7.2 | The local environment had MOABB 1.5.0, which returns only one of the two Lee2019-MI sessions (100 trials per subject), so every subject fell below the 80 % trial rule and the first Lee load excluded all 54. Fix: `load_unit` now refuses to run unless MOABB is 1.7.2, refuses caches not built with 1.7.2, prints the reason for every excluded subject, and stops with an explicit error if all subjects are excluded. The Cho2017 cache built under 1.5.0 is discarded and rebuilt under 1.7.2; no model was trained on it. | post-download fix confined to data loading (registration §3.9 of Amendment 1) | yes — no confirmatory training run had started | no |
| 8 | 2026-11-17 | — | environment record | registration: MOABB 1.7.2 | The BCI IV 2a baseline reproduction (S7) loaded BNCI2014_001 with MOABB 1.5.0, not 1.7.2. That check is descriptive and decides nothing; it is reported with this version. The PhysioNet-MI pilot and the T′ search used MNE's own loader and are unaffected. | discovered with row 7 | yes | no |
| 9 | 2026-11-18 | 5a6b37e | environment; README_confirmatory.md; tools/run_confirmatory.ps1 | registration: MOABB 1.7.2 | After the switch to MOABB 1.7.2 (row 7) the environment for the confirmatory runs is recorded in docs/environment_confirmatory.txt (numpy 2.5.3, MNE 1.11.0, torch 2.6.0+cu124, onnxruntime 1.30.0); numpy and MNE were upgraded as MOABB 1.7.2 dependencies after v1.1-frozen. Raw data are read with MOABB_DOWNLOAD_PROVIDER=upstream so that MOABB 1.7.2 reads the local GigaDB files instead of prefetching the NEMAR mirror (one subject was prefetched once; SHA-256 identical). A shell script runs the stages in the registered order; it calls the frozen driver unchanged. | environment and data source record | yes — before any confirmatory training run | no |
| 10 | 2026-11-18 | 6af6271 | tools/run_confirmatory.ps1 (wrapper only) | — | The wrapper set $ErrorActionPreference = "Stop". At 15:46Z, during F1a fold 0, a torch.onnx constant-folding UserWarning written to stderr was turned by Windows PowerShell into a terminating error and stopped the run after 24 completed runs (EEGNet and ShallowConvNet, R1–R4, seeds 0–2). The wrapper now uses "Continue", converts stderr lines to plain text, and still stops on a non-zero exit code. The frozen driver is unchanged; the stage resumes from its result files, so completed runs are kept and not repeated. No results were inspected. | operational fix to the run wrapper | n/a — during the confirmatory runs | no |
| 11 | 2026-11-21 | 1b5434c | analysis/run_confirmatory.py (failure-excluded sensitivity block only) | decision_rules.md §2.4 | First confirmatory run of the analysis (F1, 18:31Z) stopped in the training-failure sensitivity: ShallowConvNet × R3 is flagged as a training failure in every run (non-finite loss after the seed+100 retry, §3), so excluding failures leaves every subject with an incomplete table. §2.4 then prescribes the model path (>10 % incomplete), but the code still built the subject-drop tables, which were empty, and crashed. Fix: when the model path applies, h is taken from the sum-coded mixed model only; missing cells per architecture × recipe are reported; an H3 failure on incomplete tables is reported instead of raised. Primary analyses, rules and thresholds unchanged; the crashed output is kept in results/confirmatory/analysis_V1.0, the complete output in analysis_V1.1. | bug in a sensitivity branch exposed by the data | no (found when running the analysis) | no |
| 12 | 2026-11-23 | b11fe27 | analysis/run_h4.py (new) | Methods §3.6.3 H4; Amendment 1 §3.4 | The frozen tag contains the H4 decision function (`h3_classify.compare_conditions`, `count_changes`) but no driver that assembles R1, T, T′ and the fold-1-only subset from the result files. The driver was written after the T and T′ runs for F1 had finished and only sequences frozen functions; it adds no rule. Interval level: the frozen function uses Bonferroni over the 12 intervals of the R1-versus-T comparison (99.58 %); the result at 99.79 % (24 intervals, as for H3) is reported beside it and gives the same categories. Fold 1 of the registration is fold index 0 in the result files. | omission of a driver (sequencing only) | no — written after the F1 T/T′ runs, before running the H4 analysis | no |
| 13 | 2026-11-24 | 0c158fe, a370118 | analysis/section4_extra.py, analysis/figures_section4.py, tools/static_cost.py (new) | Section 4 template (2026-11-08); Amendment 1 §3.5 sensitivity list | The frozen driver does not compute several registered sensitivity analyses and table entries: dataset interactions and per-dataset analyses, fold as fixed effect, seed as random effect, ART-ANOVA, Table 5 entries, int8 agreement and operator coverage summaries, the Kendall τ interval and the T configurations. section4_extra.py computes them from the result files; figures_section4.py draws Figures 1–4 to the specifications fixed in the template. static_cost.py fills Table 11 with the CSOANet2026 repository's own ONNX profiler (deploy/profile_model.py); the first table (docs/static_cost_V1.0.csv) was computed in a separate environment (torch 2.15, onnx 1.23) and can be regenerated with the command in the script. ART is implemented in Python (aligned rank transform with an LRT on ranks with a subject random intercept), not with the R package ARTool. One analysis was added after the results were seen and is labelled post hoc exploratory: home residuals on the 4 × 3 table without R3 (4.7 d). | analyses registered but not implemented in the frozen code; one post hoc exploratory analysis | no — after the results | no — no registered decision depends on these scripts |
| 14 | 2026-11-24 | V1.1 commit | analysis/revision_v11.py (new); analysis/figures_section4.py; manuscript V1.1 | registered model: subject random intercept only; H3 intervals over subjects | After an internal review of manuscript V1.0: (a) training-run clustering — H1/H2 with crossed subject and training-run random effects, and H2b, home residuals and the 24 H3 intervals with a random intercept per dataset × fold cluster (t on 9 df, Bonferroni as registered); under this analysis 13 of 24 H3 intervals are definitive and no definitive ↔ definitive change remains, so H3 would not be supported, while H1, H2 and H2b remain supported; (b) H1/H2, variance shares and home residuals without R3; (c) difference-in-differences EEGNet − MI-BMInet; (d) condition T against R4; (e) per-cell training diagnostics; (f) regression of condition-T validation accuracy on the configuration dimensions. Figure 1 marks subjects whose cell contains a flagged run; Figure 4 uses a common axis. All reported as post hoc; the registered decisions are reported unchanged beside them. | post hoc analyses prompted by review | no — after the results | no — registered decisions unchanged |
| 15 | 2026-11-24 | 6b1c447; results in V1.3 | analysis/revision_v12.py, train/explore_r1_nocrop.py (new); analysis/figures_section4.py; manuscript V1.2 | as row 14 | After a second internal review: (a) small-sample sensitivity of the clustered H3 intervals (t(8) with dataset effect, normal critical value, cluster bootstrap, leave-one-fold-out) — the registered A′ holds under the normal critical value, the bootstrap and every leave-one-fold-out, and is lost only under t(9) and t(8); (b) difference-in-differences EEGNet − CSOANet-v2 for R3 and R4 against R1 (H2b is the R2 case); (c) search-space regression with standard errors clustered by configuration and a per-architecture cropping effect; (d) run-level training accuracy of CSOANet-v2 × R3; (e) exploratory F1 runs under R1 without cropping (120 runs, 24 Nov 2026): removing cropping alone brought every architecture to its R4 level (EEGNet +5.86, ShallowConvNet +3.98, MI-BMInet +3.74, CSOANet-v2 +1.07 points) and widened EEGNet − CSOANet-v2 by 4.78 [3.66, 5.90] points, reported as exploratory in manuscript V1.3; (f) Figure 4 overlays the clustered intervals. Abstract and conclusion reordered so that registered results come first. | post hoc analyses prompted by review | no — after the results | no — registered decisions unchanged |
| 16 | 2026-11-25 | V1.4 commit | analysis/revision_v14.py (new); manuscript V1.4 | as row 14 | After a third internal review: (a) additivity among {R1nc, R2, R4} — every interaction residual within ±1.0 point; interaction LRT χ²(6) = 23.7 with subjects as the unit, 4.6 (p = 0.60) with crossed subject and run effects; (b) H2b contrast with R1nc in place of R1: −1.29 [−2.29, −0.29]; (c) R1nc − R1 on the 22 fold-1 test subjects, who were not used by the search-space regression that suggested the cropping hypothesis; (d) F2 cell means added to S3; (e) timing of the R1nc scripts disclosed (run driver 24 Nov 11:24 UTC before any R1nc result; analysis script 20:11 UTC after the Lee2019-MI half was inspected); (f) disclosure of how the cropping implementation entered the original CSOANet paper; (g) wording: "confirmed" → "consistent with", small-sample treatment of the clustered intervals justified with reference to the few-cluster literature. | post hoc analyses prompted by review | no — after the results | no — registered decisions unchanged |
| 17 | 2026-11-25 | V1.5 commit | analysis/revision_v15.py (new); manuscript V1.5 | as row 14 | After a fourth internal review: (a) TOST against ±2 points, with a random intercept per dataset × fold cluster, for the 12 interaction residuals among {R1nc, R2, R4} — all 12 equivalent; (b) F2 descriptive ranking reported in the main text (Table 13) with its 24 subject-level intervals, cell means with flagged runs excluded, and flagged-run counts; (c) the Cho2017 half of the R1nc runs reported as a replication analysed with a fixed script; (d) share of condition-T configurations with cropping (11 of 24); (e) abstract, 5.1 and conclusion give one two-level answer to the title question; (f) disclosure of the confirmed ds005697 limitations in the paragraph on the original CSOANet paper. | post hoc analyses and wording prompted by review | no — after the results | no — registered decisions unchanged |
| 18 | 2026-11-25 | V1.6 commit | analysis/revision_v16.py (new); manuscript V1.6 | as row 14 | After a fifth internal review: the V1.5 equivalence test (row 17 a) compared single interaction residuals with the ±2-point SESOI, which was defined for pairwise differences; an interaction between two architectures and two recipes is a 2 × 2 difference-in-differences combining four residuals. Replaced by TOST on all 18 such contrasts among {R1nc, R2, R4}, cluster intercept, unadjusted and Bonferroni-adjusted (S9.11): 6 of 18 exclude zero (all involve R2; largest 3.29 [2.08, 4.50]); 7 equivalent unadjusted, 0 after adjustment. The V1.5 claim that all residuals were equivalent to zero is withdrawn. No other analysis added; analyses frozen until the independent test (main text 5.6; this commitment was not kept, see S9). | correction of a wrongly scaled post hoc test | no | no |
| 19 | 2026-11-25 | sixth-review commit | analysis/revision_v17.py (new); analysis/figures_section4.py (figure 2 redesign); manuscript V1.12 / JNE V1.1 | as row 14 | After a sixth internal review: (a) empirical-logit re-analysis of H1, H2, H2b and the {R1nc, R2, R4} table; (b) wild cluster bootstrap (Webb weights, 9,999 draws) for H2b and the key contrasts; (c) the crossed subject + run LRT on {R1nc, R2, R4} refitted with several optimisers: the value in row 16 (χ²(6) = 4.6) came from a non-converged fit; best converged χ²(6) = 9.9, p = 0.13; (d) Bonferroni count of the 18 contrasts reported (2 of 18 exclude zero). Results in S9.12. | sixth review | no | no |
| 20 | 2026-11-25 | sixth-review commit | train/explore_rev6.py, tools/run_rev6.ps1, train/independent_dreyer.py, analysis/independent_analysis.py (new) | as row 14 | Code for runs requested in the sixth review (R1 with crop at validation/test; crop in place; R2 with validation-accuracy checkpoint; ShallowConvNet with max-norm), all models retained; driver and analysis for the independent test on Dreyer2023 (OSF Amendment 3), to be frozen before that amendment is public. No results yet. | sixth review | no | no |
| 21 | 2026-11-27 | V1.13 commit | analysis/revision_v18.py (new); manuscript V1.13 / JNE V1.2 | as row 14 | Results of the row-20 runs on F1 (stages A–D of tools/run_rev6.ps1: R2va, ShallowConvNet-MN under R2 and R4, R1ct, R1ns; 420 runs, none flagged, all models retained). Wild cluster bootstrap contrasts in S9.13. Stage E (ShallowConvNet-MN under R1, R1nc, R3) still running. | sixth review | no | no |
| 22 | 2026-11-28 | V1.14 commit | analysis/revision_v18.py (extended); manuscript V1.14 / JNE V1.3 | as row 14 | Stage E of tools/run_rev6.ps1 finished (ShallowConvNet-MN under R1, R1nc, R3; 90 runs, none flagged; commit 0beec45). Contrasts added to S9.13. | sixth review | no | no |
| 23 | 2026-11-28 | V1.15 commit | analysis/revision_v19.py, analysis/figures_v115.py (new); manuscript V1.15 / JNE V1.4 | as row 14 | After a seventh internal review and supervisor comments: (a) corrected design (R1nc in place of R1, ShallowConvNet-MN in place of ShallowConvNet) analysed with the registered H1–H3 and home-recipe tests, with and without R3; (b) all exploratory contrasts recomputed by one script with wild-bootstrap seeds fixed by the data, Holm-adjusted over the 51-contrast set; (c) CSOANet-v2 × R3 diagnosis from training logs; (d) main text restructured around the corrected design; recovery percentages of V1.13 withdrawn. No new training runs. | seventh review | no | no |
| 24 | 2026-11-28 | V1.18 commit | analysis/revision_v20.py (new), analysis/figures_v115.py (Figure 4; Figure 2 without subject-level intervals); manuscript V1.18 / JNE V1.7 | as row 14 | After a third review of the corrected design: pairwise categories with training-run clusters for both designs (S9.15); contrasts naming the non-neutralities remaining after correction (ShallowConvNet-MN under R1nc; CSOANet-v2 under R3); main conclusion changed from 'neutral after correction' to 'two smaller non-neutralities remain; neutrality of the rest not shown'. Amendments 3 and 4 (independent test) posted on OSF before Dreyer2023 was downloaded. No new training runs. | third review of V1.6 | no | no |
| 25 | 2026-11-28 | V1.19 commit | analysis/families_v21.py, analysis/raw_pair_means.py (new); analysis/figures_v115.py (Figure 2 colour scale ±7, uncapped; Figure 3 label removed); manuscript V1.19 / JNE V1.8 | as row 14 | After a fourth review of the corrected design: (a) exploratory contrasts adjusted within four question-defined families instead of over all 51 (S9.16); (b) Table 3 shows raw mean differences; (c) S9.14 and S9.15 tables regenerated with family-wise Holm; (d) Table S10.6 (classification heads); (e) the account of the ShallowConvNet decision corrected: the cause was known before the confirmatory runs (S7.2), not found afterwards as V1.15–V1.18 stated. No new runs or estimates. | post hoc; see Change | no | no |
| 26 | 2026-11-29 | V1.20 commit | train/diag_r3.py, train/physionet_r1nc.py, train/bn_reestimate.py, tools/run_followup_v19.ps1, tools/run_independent_rest.ps1, analysis/fig_crop_schematic.py (new); manuscript V1.20 / JNE V1.9 | as row 14 | (a) Scripts for the follow-up runs announced in V1.19, not yet run (they wait for the independent test): batch-normalisation re-estimation on the 510 retained F1 models (no training); R1 and R1nc on PhysioNet-MI, four architectures, seeds 0 and 1 (80 runs); CSOANet-v2 under R3 with one change each (learning rate 3e-3, warm-up, batch 64, max-norm 1.0) and R3 rerun (150 runs), with per-epoch logs; ShallowConvNet under R3 without mixed precision (15 runs, Lee2019-MI), to test whether the non-finite losses of the registered R3 runs come from half-precision overflow (the logarithm's input is clamped at 1e-6, as in braindecode). (b) Text changes after comments of the third author: introduction and related work rewritten; F1/F2 replaced by cross-subject/within-subject in the main text; *home* renamed *own recipe*; Figure 1 (crop schematic, synthetic signal); main-text Section 4.5 (within-subject evaluation, from the registered outputs). No new estimates. | post hoc; see Change | no | no |
| 27 | 2026-12-04 | V1.22 commit | analysis/followup_v19.py (new); results of tools/run_followup_v19.ps1 and of the independent test; manuscript V1.22 / JNE V1.11 | as row 14 | (a) Independent test (Amendment 4) run on 28 November – 2 December 2026 with the code frozen at v2.2 (verified unchanged before the analysis); the frozen analysis was run unchanged (S11). (b) Diagnostic runs of row 26 run on 3–4 December 2026 and analysed descriptively (S9.17). (c) Text: results of both added (main text Sections 3.5, 4.6, 5.6); the ShallowConvNet-MN effect, not replicated, is no longer claimed. | post hoc; see Change | no | no |
| 28 | 2026-12-06 | static-cost correction | deploy/profile_model.py V1.1 (CSOANet2026 repository); tools/static_cost.py (description); docs/static_cost_V1.2.csv (new; V1.0 and V1.1 kept) | none | The profiler read tensor sizes from ONNX shape inference, which left the three convolutions that follow MI-BMInet's Pad nodes without a static shape; they were counted as 0 MACs and 0 bytes. MI-BMInet's MACs and streaming memory in S5 and Table S10.1 were underestimated (62 × 1000: 1.985 M / 31.3 kB, corrected 4.225 M / 64.5 kB; 64 × 750: 1.537 M / 23.5 kB, corrected 3.216 M / 48.9 kB); found during Study C3 and confirmed by a forward-hook count and by ST Edge AI Core 4.1.0. Other architectures and all other quantities unchanged. Equivalent lower-cost export forms of EEGNet and ShallowConvNet added to S5. Not used by any hypothesis or decision. | post hoc; see Change | no | no |
| 29 | 2026-12-05 | — | train/occlusion.py, train/headswap.py, train/indep_recipe.py, tools/run_review5.ps1 (new); results/occlusion, results/headswap, results/indep_recipe_amp, results/fp32_check, results/fp32_check_r3 | as row 14 | After a fifth internal review: occlusion of time segments and scalp regions on retained models; head swap (EEGNet-GAP, CSOANet-v2-flat; R1, R1nc; 120 runs); R5, the recipe published with EEG Conformer (120 runs; a first full-precision attempt stopped after 15 runs, kept, not analysed); full-precision checks on Lee2019-MI (R4, four architectures, 60 runs; CSOANet-v2 under R3, 15 runs). S9.18–S9.21. | post hoc; see Change | no | no |
| 30 | 2026-12-08 | — | analysis/review5_v29.py (new) | as row 14 | Analysis of row 29; wild cluster bootstrap intervals by test inversion. The analysis scripts written for manuscript V1.24 were not committed and were lost; analysis/revision_v34.py regenerates their numbers from the result files (S9.22) and reproduced the values of the main text. Deviation logged in manuscript Appendix A: the binary pilot was used in the decision to keep the unconstrained ShallowConvNet, a use the decision rules did not provide for. | post hoc; see Change | no | no |
| 31 | 2026-12-09 | — | train/review6.py, train/eog_dreyer.py, tools/run_review6.ps1, analysis/review6_v33.py, analysis/revision_v34.py, analysis/figures_v133.py (new); results/review6 | as row 14 | After a sixth internal review: trial windows starting 0.5 s and 1 s after the cue (R1, R1nc; original and swapped heads; Lee2019-MI and Cho2017, 480 runs; Dreyer2023, original heads, 80 runs); head swap on Dreyer2023 (40 runs); R1 and R1nc in full precision (Lee2019-MI, 60 runs); decoding of the EOG and EMG channels of Dreyer2023. A time-shift dose series and a preregistered replication on a further dataset were considered and not run. S9.18, S9.21. | post hoc; see Change | no | no |
| 32 | 2026-12-10 | — | train/review6b.py, tools/run_review6b.ps1, analysis/review6b_v36.py (new); results/review6/headswap_physionet, results/review6/within_r1nc | as row 14 | Last runs after the sixth internal review: head swap on PhysioNet-MI (EEGNet-GAP, CSOANet-v2-flat; R1, R1nc; two seeds; 40 runs) and the within-subject evaluation under R1nc for EEGNet and CSOANet-v2 (324 runs). Neither reproduced the cross-subject head-swap result (S9.23). | post hoc; see Change | no | no |
| 33 | 2026-12-11 | — | train/review6.py (options --tlen, --band, --input), tools/run_review7.ps1, analysis/review7_v38.py (new); results/review6/window_len, band_8_32, eog_cnn, eeg_minus_eog | as row 14 | After a seventh internal review: windows of equal length (0–3 s against 1–4 s; Cho2017 0–2 s against 1–3 s; 320 runs); band-pass 8–32 Hz instead of 1–40 Hz (160 runs; data caches rebuilt through MOABB 1.7.2 and checked trial by trial against the 1–40 Hz caches, correlation ≥ 0.999 after filtering; Cho2017 was downloaded again by MOABB from another mirror); on Dreyer2023, EEGNet on the three EOG channels alone and on the EEG with those channels regressed out per subject (50 runs). Manuscript title changed. S9.24. | post hoc; see Change | no | no |
| 34 | 2026-12-11 | — | train/occlusion_r1nc.py, tools/run_review8.ps1, analysis/review8_v40.py (new); results/review8 | as row 14 | Occlusion repeated with one recipe (R1nc) for every dataset: EEGNet, MI-BMInet and CSOANet-v2 retrained under R1nc on Lee2019-MI and Cho2017 with the registered folds and seeds and the models kept (90 runs, none flagged). **Correction:** train/occlusion.py (row 29) took the folds of Lee2019-MI and Cho2017 from a function that another module had replaced by the 10-fold split of the independent test, so the models of these two datasets, trained on 5 folds, were scored partly on subjects they had been trained or validated on. The occlusion values for Lee2019-MI and Cho2017 in manuscript V1.24–V1.39 and in S9.18 and S9.24 of earlier versions of this supplement were affected; those for Dreyer2023 and PhysioNet-MI were not, and no other analysis uses that script. The new script uses the registered split and checks each model's accuracy on the intact window against the accuracy recorded at training (largest difference 0.05 points over 160 models). A first run of the new script (results/review8/occlusion_r1nc) still had the error and is kept but not used; results/review8/occlusion_r1nc_v2 is the corrected run. S9.25. | post hoc; see Change | no | no |

# S5 Quantisation and static cost

**Procedure.** Post-training static quantisation with ONNX Runtime (QDQ format, per-channel symmetric int8 weights, MinMax calibration). The calibration set is 256 un-augmented training trials drawn without replacement with seed = fold index (cross-subject) or subject index (within-subject), the same for every architecture, recipe and seed in a fold or subject; the indices are saved with the models (`*_calibration_indices.json`). Operator coverage counts compute nodes wrapped in Q/DQ.

**Operator coverage and agreement.**

| architecture   | quantised_of_compute   | float32_ops      |   agreement_F1 |   f32_minus_int8_F1 |   agreement_F2 |
|:---------------|:-----------------------|:-----------------|---------------:|--------------------:|---------------:|
| EEGNet         | 5/9                    | AveragePool, Elu |          96.10 |                0.86 |          98.91 |
| ShallowConvNet | 6/6                    | —                |          94.05 |                0.94 |          96.70 |
| MI-BMInet      | 7/7                    | —                |          97.78 |                0.06 |          99.05 |
| CSOANet-v2     | 27/27                  | —                |          94.24 |                0.49 |          97.76 |

**Mean float32 − int8 loss per cell, F1 (points).**

| architecture   |    R1 |   R2 |    R3 |    R4 |
|:---------------|------:|-----:|------:|------:|
| EEGNet         |  0.06 | 0.11 |  3.21 |  0.07 |
| ShallowConvNet |  0.83 | 0.79 |  1.25 |  0.88 |
| MI-BMInet      |  0.16 | 0.06 | -0.00 |  0.03 |
| CSOANet-v2     | -0.07 | 0.54 |  1.51 | -0.03 |

**Static cost (full; Table S10.1 gives parameters and MACs).** Read off the exported ONNX graph with `deploy/profile_model.py` of the CSOANet2026 repository (`tools/static_cost.py`).

| dataset              | architecture   |   channels |   samples |   params_train |   params_deployed |   flash_kB |   MMACs |   peak_kB |   stream_kB |
|:---------------------|:---------------|-----------:|----------:|---------------:|------------------:|-----------:|--------:|----------:|------------:|
| Lee2019_MI (F1a, F2) | EEGNet         |         62 |      1000 |           3818 |              3762 |        3.8 |  63.181 |     544.9 |       500   |
| Lee2019_MI (F1a, F2) | ShallowConvNet |         62 |      1000 |         105202 |            105162 |      102.9 | 157.375 |    2424.3 |      2401.9 |
| Lee2019_MI (F1a, F2) | MI-BMInet      |         62 |      1000 |           6722 |              6562 |        6.5 |   4.225 |      91.9 |        64.5 |
| Lee2019_MI (F1a, F2) | CSOANet-v2     |         62 |      1000 |           3800 |              3634 |        3.6 |   2.082 |      76.3 |        23.5 |
| Cho2017 (F1b)        | EEGNet         |         64 |       750 |           3594 |              3538 |        3.5 |  48.909 |     421.9 |       386.7 |
| Cho2017 (F1b)        | ShallowConvNet |         64 |       750 |         107042 |            107002 |      104.7 | 120.839 |    1861.9 |      1843.4 |
| Cho2017 (F1b)        | MI-BMInet      |         64 |       750 |           6530 |              6370 |        6.3 |   3.216 |      70.4 |        48.9 |
| Cho2017 (F1b)        | CSOANet-v2     |         64 |       750 |           3704 |              3538 |        3.5 |   1.573 |      58.7 |        17.7 |

**Correction (V1.10 of this supplement).** Earlier versions gave MI-BMInet 1.985 M MACs and 31.3 kB streaming memory for Lee2019-MI, and 1.537 M and 23.5 kB for Cho2017. Those values counted only the first convolution: ONNX shape inference leaves the outputs of the three later convolutions without a static shape, because a padding node precedes them, and the profiler read their size as zero. The table above takes these shapes from a run of the graph. The other architectures are unaffected. The corrected count is within 1 % of the 4.26 M that ST Edge AI Core 4.1.0 reports for the quantised graph at 62 × 1000. The profiler (`deploy/profile_model.py`, V1.1) was corrected and the table regenerated (`docs/static_cost_V1.2.csv`) after the confirmatory runs (S4 row 28). No hypothesis, decision or result in this paper depends on these costs.

**Equivalent export forms (post hoc; added in V1.9 of this supplement).** The table above describes each architecture in the graph that was trained, exported and quantised in this study. For two of the baselines an export exists that computes the same function at a lower static cost, without retraining. In EEGNet the depthwise spatial convolution can be applied before the temporal convolution (class `EEGNetSpatialFirst` in the CSOANet2026 repository). In ShallowConvNet the temporal and the spatial convolution have no non-linearity between them and can be merged into one convolution. On the models retained from the follow-up runs (90 checkpoints per architecture; recipes R1ct, R1ns and R2va) the float32 predictions of the two forms agreed on every test trial. With int8 quantisation the mean balanced accuracy of the alternative form differed from that of the form above by −0.12 to +0.07 points for EEGNet and by −0.22 to +0.14 points for ShallowConvNet, across datasets and recipes. All int8 results reported in this paper were obtained with the forms in the table above. In its spatial-first form EEGNet needs about the same whole-window peak activation memory as CSOANet-v2 (76.2 against 76.3 kB at 62 × 1000). The static costs therefore belong to the exported graphs and should not be read as properties of the architectures.

| dataset | architecture | channels | samples | params_train | params_deployed | flash_kB | MMACs | peak_kB | stream_kB |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lee2019_MI (F1a, F2) | EEGNet, spatial-first export | 62 | 1000 | 3818 | 4754 | 4.7 | 3.181 | 76.2 | 31.3 |
| Lee2019_MI (F1a, F2) | ShallowConvNet, merged export | 62 | 1000 | 105202 | 66922 | 65.5 | 60.556 | 98.7 | 76.2 |
| Cho2017 (F1b) | EEGNet, spatial-first export | 64 | 750 | 3594 | 4530 | 4.5 | 2.409 | 58.6 | 23.5 |
| Cho2017 (F1b) | ShallowConvNet, merged export | 64 | 750 | 107042 | 67562 | 66.1 | 46.497 | 75.2 | 56.7 |

# S6 Minimal reporting checklist for comparisons of EEG decoders

1. **Recipe in full.** Optimiser and its parameters, learning rate and schedule, batch size, epochs, early stopping and model-selection rule, every augmentation with its magnitude, label smoothing, weight constraints. State which elements belong to the model definition and which to the recipe.
2. **Whose recipe.** State whether the shared recipe was developed with one of the compared models, and by whom.

3. **More than one recipe.** Report at least two recipes (one plain, one with augmentation) or an equal-budget search per model, with the budget stated.
4. **Intervals, not ranks.** Report every pairwise difference with an adjusted confidence interval at the subject level, and a margin below which differences are treated as equivalent.

5. **Seeds.** Report the number of seeds and the seed-to-seed SD per cell next to the pairwise differences.
6. **Failures.** Report runs that diverged or failed to learn, the rule used to flag them, and whether they were kept.

7. **Tuning data.** State which subjects or sessions were used for any hyperparameter choice and whether they are also test data.
8. **Deployment claims.** Make them on the quantised graph, under the recipe that will be deployed, with operator coverage and the calibration set reported.

9. **Cost.** Report parameters, MACs and peak activation memory of the deployed graph for each input shape used.
10. **Preregistration and deviations.** If preregistered, link the registration and list every deviation with its reason and timing.

# S7 Pilot results

The pilots were run on data the authors had used before and are disclosed as motivation, not evidence.

## S7.1 Binary pilot (PhysioNet-MI, left vs right hand)

PhysioNet-MI, left vs right hand imagery (runs 4/8/12; S088, S092, S100, S104 excluded), 105 subjects, 44.8 scored trials per subject (42–45).
4 architectures × 4 recipes, cross-subject 5-fold (split seed 0, 10 % validation subjects), one training seed (0), 100 epochs max, 1–40 Hz, 0–4 s, fixed per-channel gain.
Driver `train/pilot_binary.py` at commit 0eff2c8; run 9–10 Nov 2026, after the rules were frozen at f3fc1449. Raw rows: `pilot_binary_long.csv`; settings: `pilot_binary_settings.json`.

Training failures: 0 of 1,680 subject rows (0 of 80 runs); retries: 0.

#### Subject-level balanced accuracy, cell means (%)

| architecture   |    R1 |    R2 |    R3 |    R4 |
|:---------------|------:|------:|------:|------:|
| EEGNet         | 76.95 | 81.17 | 80.55 | 80.8  |
| ShallowConvNet | 78.88 | 81.81 | 80.26 | 81.08 |
| MI-BMInet      | 80.16 | 81.66 | 80.73 | 80.44 |
| CSOANet-v2     | 75.49 | 79.42 | 76.42 | 77.48 |

#### Interaction residuals (points; double-centred cell means)

| | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| EEGNet | −1.21 | **−0.13** | 0.77 | 0.56 |
| ShallowConvNet | 0.09 | −0.13 | −0.16 | 0.21 |
| MI-BMInet | 1.12 | −0.52 | **0.08** | −0.67 |
| CSOANet-v2 | **−0.00** | 0.79 | −0.69 | −0.09 |

Own-recipe cells in bold. H2b contrast (EEGNet R2−R1 minus CSOANet-v2 R2−R1): +0.29 points (SD 10.83, n = 105); four-class pilot was +3.95.

#### Training diagnostics (mean over folds)

|                          |   train_acc |   val_acc |   epochs |
|:-------------------------|------------:|----------:|---------:|
| ('CSOANet-v2', 'R1')     |        79.3 |      80.4 |     37.8 |
| ('CSOANet-v2', 'R2')     |        88.6 |      81.2 |    100   |
| ('CSOANet-v2', 'R3')     |        82.8 |      77.3 |    100   |
| ('CSOANet-v2', 'R4')     |        85.1 |      81.8 |     42   |
| ('EEGNet', 'R1')         |        78.8 |      78.4 |     30.4 |
| ('EEGNet', 'R2')         |        86   |      83   |    100   |
| ('EEGNet', 'R3')         |        85.6 |      82.2 |    100   |
| ('EEGNet', 'R4')         |        84.1 |      83.7 |     31.4 |
| ('MI-BMInet', 'R1')      |        87.9 |      83.3 |     52.8 |
| ('MI-BMInet', 'R2')      |        89.8 |      84.1 |    100   |
| ('MI-BMInet', 'R3')      |        86.7 |      83.7 |    100   |
| ('MI-BMInet', 'R4')      |        88.6 |      85.2 |     30   |
| ('ShallowConvNet', 'R1') |        90   |      82.6 |     30.6 |
| ('ShallowConvNet', 'R2') |        95.4 |      84.3 |    100   |
| ('ShallowConvNet', 'R3') |        86.4 |      82.9 |    100   |
| ('ShallowConvNet', 'R4') |        96.5 |      85.7 |     34.8 |

R1 and R4 stop early on validation accuracy (patience 15) at about 30–50 epochs; R2 and R3 run all 100 epochs and keep the lowest-validation-loss checkpoint.

#### Reading

Descriptive only. R1 (the authors' recipe) was the lowest recipe for every architecture; CSOANet-v2 (the authors' model) was the lowest architecture under every recipe. Both lower the authors' prior for H2b and for any CSOANet-v2 advantage. PhysioNet-MI is the development dataset of CSOANet-v2 and R1, so even this pattern is not independent evidence. No rule was changed after these results.

## S7.2 Baseline reproduction (BCI Competition IV 2a)

Driver `train/baseline_repro.py` at commit 531c7fa; reference figures and ±3-point tolerance fixed in decision_rules §5 (558ac92) before any run; protocols made concrete in S4 row 4 before any run. Three seeds per baseline.

| Baseline | Reference | Reproduced (mean of 3 seeds) | Per seed | Difference | Within ±3 | Protocol |
|---|---|---|---|---|---|---|
| EEGNet-8,2 | 60.46 (MOABB benchmark) | 61.8 | 62.14, 61.45, 61.83 | +1.34 | **yes** | MOABB within-session 5-fold, 8–32 Hz, 128 Hz |
| ShallowConvNet | 72.47 (MOABB benchmark) | 66.62 | 66.37, 66.9, 66.6 | -5.85 | **no** | MOABB within-session 5-fold, 8–32 Hz, 250 Hz |
| MI-BMInet | 76.03 (Wang et al. 2024) | 74.05 | 73.69, 74.65, 73.8 | -1.98 | **yes** | session 1 → 2, 0–3 s, 0.5–100 Hz |

Mean epochs run: EEGNet 249 of 300, ShallowConvNet 138 of 300 (early stopping on validation loss, patience 75), MI-BMInet 500 of 500.

#### Remaining protocol and definition differences




- EEGNet: our temporal kernel 65 / separable 17 at 128 Hz (MOABB Keras 64 / 16); max-norm 1 (depthwise) and 0.25 (classifier) as in Lawhern et al. (MOABB: 0.5 on the classifier); PyTorch default initialisation (Keras: Glorot uniform).
- ShallowConvNet: **no max-norm** (braindecode / study definition); MOABB's Keras version uses max-norm 2.0 per filter on both convolutions and 0.5 on the classifier. SafeLog clamps at 1e-6 (MOABB: clip to [1e-7, 1e4]). PyTorch default initialisation (Keras: Glorot uniform).

- MI-BMInet: all 288 trials per session used (the paper removes artefact-marked trials; MOABB does not expose the marks); 3 seeds (paper: 25 repetitions); fixed per-channel gain from session 1; dropout 0.5.

#### ShallowConvNet outside tolerance — pre-specified handling (decision_rules §5)

1. **Implementation check (done, documented).** `tests/test_shallow.py` shows the study's ShallowConvNet is numerically identical to braindecode 2.0 `ShallowFBCSPNet` (outputs equal to 1e-4 on three input shapes, same parameter count). No implementation error was found.
2. **Implementation kept.** The study's ShallowConvNet is not changed.

3. **Gap reported here.** −5.85 points against the MOABB reference.
4. **Home-residual flag:** not applicable — ShallowConvNet has no home recipe in the set. Because ShallowConvNet serves as descriptive side-evidence in mechanism module (i) [the registered reading of the home residuals as consistent with co-adaptation], its residual pattern will be reported with this gap attached.

5. **Diagnostic (descriptive, does not change the model):** the same protocol with MOABB's max-norm constraints added (`--archs ShallowConvNet+MOABB-maxnorm`, S4 row 5; seed 0 only; run 12–13 Nov 2026). Result: **74.15 %** (+1.68 against 72.47, within ±3), against 66.37 % for the study definition with the same seed. The constraint raised accuracy in all 18 subject × session units (by 3.1 to 17.1 points; median 6.9) and lengthened training (mean 243 vs 138 epochs before early stopping). The gap to the MOABB reference is therefore explained by the max-norm constraints of the Keras implementation that produced the reference figure, not by an implementation error.

**Implication recorded before the confirmatory runs.** The study's ShallowConvNet follows braindecode's definition (no max-norm); on BCI IV 2a within-session under the MOABB protocol this definition is about 8 points below the constrained variant. In the cross-subject binary pilot on PhysioNet-MI, the study definition was among the two best architectures under every recipe (S7_pilot_binary.md), so there is no sign of a comparable handicap in the confirmatory setting, but readers should know the size of the difference in this one.

**Note added in V1.19 (post hoc).** The judgement above was wrong for R2 and R3 (S9.13, S9.14). The model definition in braindecode omits max-norm, but the training procedure of Schirrmeister et al. (2017) applied it through a constraint in the training loop, and the MOABB Keras reference builds it into the layers. The decision to keep the unconstrained definition was therefore made knowingly, before the confirmatory runs, on the evidence of the binary pilot. Drafts V1.15–V1.18 of the manuscript stated wrongly that the cause of the shortfall was found after the results; it was found on 12–13 November, as recorded here.

## S7.3 Four-class pilot (registered motivation)

Subject-mean balanced accuracy (%) from the pilot result files on the csoanet-v2-deploy branch of the CSOANet2026 repository. Only summary files are retained. Variant names are those of the files. For the comparisons quoted in the main text: `eegnet` and `v2-longkt` are EEGNet and CSOANet-v2 (long kernel) under the shared heavy-augmentation recipe (R1); `eegnet-orig` and `v2-longkt-lawhern` are the same architectures under EEGNet's published recipe (R2). The other rows are development variants and are listed for completeness. The shared recipe of the pilot uses the same augmentation function as the registered R1: the same operations in the same order, and `train/configurable.py` reproduces it. `relaxed` denotes a weight-constraint variant (EEGNet's max-norm instead of CSOANet's), not a different recipe. The optimiser and schedule are also those of R1: the pilot script's defaults are AdamW at 1e-3 with weight decay 1e-3 and a cosine schedule to 1e-5, with batch 64 and patience 15 cross-subject, and batch 32 and patience 80 within-subject.

| pilot                                | variant           |   subjects |   acc_fp32 |   sd_fp32 |   acc_int8 |
|:-------------------------------------|:------------------|-----------:|-----------:|----------:|-----------:|
| PhysioNet-MI, 4-class, cross-subject | eegnet            |        105 |       52.7 |      13.8 |       52.7 |
| PhysioNet-MI, 4-class, cross-subject | eegnet-sf         |        105 |       52.7 |      13.8 |       52.6 |
| PhysioNet-MI, 4-class, cross-subject | eegnet-orig       |        105 |       59.3 |      14.6 |       59.2 |
| PhysioNet-MI, 4-class, cross-subject | v1                |        105 |       42.0 |      11.5 |       41.3 |
| PhysioNet-MI, 4-class, cross-subject | v2                |        105 |       44.7 |      12.3 |       44.6 |
| PhysioNet-MI, 4-class, cross-subject | v2-longkt         |        105 |       47.9 |      12.7 |       47.8 |
| PhysioNet-MI, 4-class, cross-subject | v2-longkt-relaxed |        105 |       48.6 |      13.9 |       48.5 |
| PhysioNet-MI, 4-class, cross-subject | v2-longkt-lawhern |        105 |       50.6 |      13.4 |       50.6 |
| PhysioNet-MI, 4-class, cross-subject | mibminet          |        105 |       58.2 |      14.6 |       58.2 |
| BCI IV 2a, 4-class, within-subject   | eegnet            |          9 |       58.4 |      17.7 |       58.4 |
| BCI IV 2a, 4-class, within-subject   | eegnet-sf         |          9 |       58.4 |      17.7 |       58.4 |
| BCI IV 2a, 4-class, within-subject   | eegnet-orig       |          9 |       67.1 |      16.5 |       67.1 |
| BCI IV 2a, 4-class, within-subject   | v1                |          9 |       62.6 |      15.0 |       62.6 |
| BCI IV 2a, 4-class, within-subject   | v2                |          9 |       65.2 |      13.4 |       65.6 |
| BCI IV 2a, 4-class, within-subject   | v2-longkt         |          9 |       66.9 |      16.9 |       66.9 |
| BCI IV 2a, 4-class, within-subject   | v2-longkt-lawhern |          9 |       69.6 |      16.7 |       69.9 |
| BCI IV 2a, 4-class, within-subject   | mibminet          |          9 |       70.5 |      16.4 |       70.3 |

# S8 Interval-width simulation (attached to Amendment 1)

*Limitation recorded in V1.12.* The simulation treats subjects as independent and omits the training-run variance component (main text 5.3). Its interval widths and the 3 % false-positive rate of the H3 rule are therefore optimistic for cross-subject designs in which test subjects share trained networks.

Pilot: 105 subjects, median 45 trials/cell; confirmatory n_trials = 200; SESOI = ±2.0; 2000 simulations per scenario; category precedence: better first.

#### Per-pair SD decomposition (points)

| pair                        | recipe   |   mean_diff_pilot |   sd_pilot |   sd_binom_pilot |   sd_between | truncated   |   sd_binom_conf |   sd_conf |
|:----------------------------|:---------|------------------:|-----------:|-----------------:|-------------:|:------------|----------------:|----------:|
| EEGNet - ShallowConvNet     | R1       |             -1.93 |      11.19 |             8.34 |         7.46 | False       |            3.95 |      8.44 |
| EEGNet - ShallowConvNet     | R2       |             -0.64 |       9.91 |             7.81 |         6.1  | False       |            3.69 |      7.13 |
| EEGNet - ShallowConvNet     | R3       |              0.29 |       7.68 |             7.99 |         0    | True        |            3.78 |      3.78 |
| EEGNet - ShallowConvNet     | R4       |             -0.28 |       9.25 |             7.88 |         4.84 | False       |            3.73 |      6.11 |
| EEGNet - MI-BMInet          | R1       |             -3.2  |       9.2  |             8.24 |         4.11 | False       |            3.9  |      5.66 |
| EEGNet - MI-BMInet          | R2       |             -0.48 |       5.88 |             7.83 |         0    | True        |            3.71 |      3.71 |
| EEGNet - MI-BMInet          | R3       |             -0.18 |       5.98 |             7.98 |         0    | True        |            3.77 |      3.77 |
| EEGNet - MI-BMInet          | R4       |              0.36 |       5.61 |             7.91 |         0    | True        |            3.74 |      3.74 |
| EEGNet - CSOANet-v2         | R1       |              1.46 |      10.52 |             8.6  |         6.05 | False       |            4.07 |      7.29 |
| EEGNet - CSOANet-v2         | R2       |              1.75 |      10.06 |             8.01 |         6.09 | False       |            3.79 |      7.18 |
| EEGNet - CSOANet-v2         | R3       |              4.13 |      10.38 |             8.28 |         6.25 | False       |            3.92 |      7.38 |
| EEGNet - CSOANet-v2         | R4       |              3.32 |      10.9  |             8.16 |         7.23 | False       |            3.86 |      8.19 |
| ShallowConvNet - MI-BMInet  | R1       |             -1.27 |       8.53 |             8.1  |         2.68 | False       |            3.83 |      4.67 |
| ShallowConvNet - MI-BMInet  | R2       |              0.15 |       8.99 |             7.78 |         4.5  | False       |            3.68 |      5.82 |
| ShallowConvNet - MI-BMInet  | R3       |             -0.48 |       7.53 |             7.99 |         0    | True        |            3.78 |      3.78 |
| ShallowConvNet - MI-BMInet  | R4       |              0.64 |       9.34 |             7.89 |         5.01 | False       |            3.73 |      6.25 |
| ShallowConvNet - CSOANet-v2 | R1       |              3.39 |       8.55 |             8.47 |         1.2  | False       |            4.01 |      4.18 |
| ShallowConvNet - CSOANet-v2 | R2       |              2.39 |       9.76 |             7.95 |         5.65 | False       |            3.76 |      6.79 |
| ShallowConvNet - CSOANet-v2 | R3       |              3.84 |       9.85 |             8.3  |         5.31 | False       |            3.92 |      6.6  |
| ShallowConvNet - CSOANet-v2 | R4       |              3.61 |       8.69 |             8.13 |         3.07 | False       |            3.85 |      4.92 |
| MI-BMInet - CSOANet-v2      | R1       |              4.67 |       8.89 |             8.37 |         3    | False       |            3.96 |      4.96 |
| MI-BMInet - CSOANet-v2      | R2       |              2.23 |       9.43 |             7.98 |         5.03 | False       |            3.78 |      6.29 |
| MI-BMInet - CSOANet-v2      | R3       |              4.32 |       9.98 |             8.28 |         5.58 | False       |            3.92 |      6.82 |
| MI-BMInet - CSOANet-v2      | R4       |              2.97 |      11.37 |             8.16 |         7.92 | False       |            3.86 |      8.81 |

#### Scenario grid

|   D |   G |   n |   P_A |   P_A_sign |   P_A_equiv_only |   P_B1 |   P_B2 |   mean_n_definitive |   mean_changes_def_def |   mean_changes_sign_rev |   mean_changes_inc_def |   median_halfwidth |
|----:|----:|----:|------:|-----------:|-----------------:|-------:|-------:|--------------------:|-----------------------:|------------------------:|-----------------------:|-------------------:|
|   1 |   0 | 106 | 0.028 |      0     |            0.028 |  0.001 |  0.768 |               5.74  |                  0.038 |                   0     |                  9.959 |              1.783 |
|   1 |   1 | 106 | 0.75  |      0.234 |            0.516 |  0     |  0.212 |               7.442 |                  1.731 |                   0.236 |                 15.02  |              1.784 |
|   1 |   2 | 106 | 1     |      0.996 |            0.003 |  0     |  0     |              10.34  |                  5.074 |                   1.917 |                 17.818 |              1.782 |
|   1 |   3 | 106 | 1     |      1     |            0     |  0     |  0     |              12.616 |                  8.11  |                   4.195 |                 18.612 |              1.786 |
|   2 |   0 | 106 | 0.034 |      0     |            0.034 |  0.003 |  0.614 |               6.692 |                  0.044 |                   0     |                  9.98  |              1.786 |
|   2 |   1 | 106 | 0.758 |      0.144 |            0.614 |  0     |  0.104 |               9.234 |                  1.716 |                   0.144 |                 16.794 |              1.783 |
|   2 |   2 | 106 | 1     |      0.996 |            0.004 |  0     |  0     |              10.57  |                  3.557 |                   1.399 |                 18.016 |              1.783 |
|   2 |   3 | 106 | 1     |      1     |            0     |  0     |  0     |              11.634 |                  4.938 |                   3.12  |                 18.634 |              1.784 |
|   3 |   0 | 106 | 0.033 |      0     |            0.033 |  0.052 |  0.108 |              10.981 |                  0.039 |                   0     |                  8.39  |              1.784 |
|   3 |   1 | 106 | 0.686 |      0.068 |            0.617 |  0.016 |  0.012 |              12.252 |                  1.294 |                   0.068 |                 15.301 |              1.783 |
|   3 |   2 | 106 | 0.989 |      0.975 |            0.014 |  0     |  0     |              12.906 |                  3.532 |                   1.238 |                 16.622 |              1.784 |
|   3 |   3 | 106 | 1     |      1     |            0     |  0     |  0     |              13.098 |                  3.66  |                   2.356 |                 17.495 |              1.785 |
|   1 |   0 | 193 | 0.234 |      0     |            0.234 |  0.403 |  0     |              16.052 |                  0.498 |                   0     |                  9.93  |              1.312 |
|   1 |   1 | 193 | 1     |      0.725 |            0.275 |  0     |  0     |              17.809 |                  9.676 |                   0.764 |                 12.905 |              1.312 |
|   1 |   2 | 193 | 1     |      1     |            0     |  0     |  0     |              18.257 |                 14.489 |                   3.232 |                 10.657 |              1.31  |
|   1 |   3 | 193 | 1     |      1     |            0     |  0     |  0     |              19.658 |                 17.076 |                   5.386 |                  9.962 |              1.311 |
|   2 |   0 | 193 | 0.4   |      0     |            0.4   |  0.284 |  0     |              15.994 |                  0.916 |                   0     |                 11.233 |              1.311 |
|   2 |   1 | 193 | 1     |      0.46  |            0.54  |  0     |  0     |              17.488 |                  8.264 |                   0.471 |                 13.582 |              1.311 |
|   2 |   2 | 193 | 1     |      1     |            0     |  0     |  0     |              17.946 |                 11.575 |                   2     |                 11.966 |              1.312 |
|   2 |   3 | 193 | 1     |      1     |            0     |  0     |  0     |              18.183 |                 11.809 |                   5.743 |                 12.825 |              1.312 |
|   3 |   0 | 193 | 0.413 |      0     |            0.413 |  0.475 |  0     |              17.824 |                  0.89  |                   0     |                  8.536 |              1.311 |
|   3 |   1 | 193 | 0.997 |      0.198 |            0.799 |  0.003 |  0     |              18.108 |                  4.998 |                   0.213 |                 11.468 |              1.311 |
|   3 |   2 | 193 | 1     |      1     |            0     |  0     |  0     |              18.698 |                 10.398 |                   1.86  |                 10.808 |              1.31  |
|   3 |   3 | 193 | 1     |      1     |            0     |  0     |  0     |              18.622 |                 10.459 |                   4.346 |                 11.625 |              1.31  |

#### Decision quantity (decision_rules.md §4)

P(B2 | G = 0, D ∈ {1,2,3}, n = 106) = **0.496** → do NOT add

P(A | G = 0) = 0.032 (family-wise false-positive rate of the registered H3 rule)

P(A_sign | G = 0) = 0.000 (sign reversals only)

P(A from equivalent ↔ better only | G = 0) = 0.032

Reading rule (Amendment 1 §3.2): if H3 support comes only from equivalent ↔ better changes with no sign reversal, it is reported as 'difference below SESOI with stable direction', not as a change in ranking.

![**Figure S8.1.** Outcome probabilities of the H3 rule by scenario, from the S8 simulation.](docs/S8/S8_outcome_probabilities.png)


# S9 Post hoc analyses

Every analysis in this section was added after the results were known, in response to internal reviews of the manuscript (S4 rows 14–27). None changes a registered decision. Earlier drafts stated that no further analyses would be added before the independent test; S9.12–S9.16 were added after that statement, in response to further review, and we no longer make it. From V1.15 the main text rests on the corrected design (S9.14), which is post hoc. The table gives each part, the draft that added it, its main result and whether that result still stands.

| Part | Draft | Analysis | Main result | Status |
|---|---|---|---|---|
| S9.1 | V1.1 | Training-run clustering (crossed subject + run; cluster intercept for H2b, own-recipe residuals, H3) | H1, H2, H2b hold; H3 A′ becomes intermediate under t(9) | stands |
| S9.2 | V1.1 | Registered analyses without R3 | H1, H2 hold; interaction share 30 % → 10 %; CSOANet-v2 own-recipe residual 1.32 | stands |
| S9.3 | V1.1 | Condition T and T′ against R4 | T gains −1.0 to +0.03 points over R4 | stands |
| S9.4 | V1.1 | Search-space regression | cropping −5.9, selection rule −1.8, batch 16 −1.6 points | stands; SEs replaced by S9.7 |
| S9.5 | V1.2 | Small-sample sensitivity of clustered H3 | A′ under normal/bootstrap; intermediate under t(9)/t(8) | stands |
| S9.6 | V1.1–V1.2 | Differences-in-differences | H2b clustered [1.39, 5.67]; EEGNet − MI-BMInet 2.3–2.9 | stands |
| S9.7 | V1.2 | Search regression, configuration-clustered SEs, cropping by architecture | EEGNet 9.5 … CSOANet-v2 1.4 points | stands |
| S9.8 | V1.2–V1.3 | F1 under R1 without cropping (R1nc; 120 runs) | cropping costs baselines 3.7–5.9, CSOANet-v2 1.1; R1nc ≈ R4 | stands (exploratory; hypothesis and test overlap) |
| S9.9 | V1.4 | Residuals among {R1nc, R2, R4}; H2b with R1nc; fold-1-only check | residuals within ±1; H2b −1.29; fold-1 effects smaller for EEGNet and MI-BMInet, larger for ShallowConvNet and CSOANet-v2 | residual reading superseded by S9.11; rest stands |
| S9.10 | V1.5 | F2 intervals; residual TOST; Cho2017 half (fixed-analysis check) | F2 descriptive; Cho2017 half +3.71 [1.93, 5.48] (same runs, not an independent replication) | residual TOST withdrawn (S9.11); rest stands |
| S9.11 | V1.6 | TOST on the 18 2 × 2 contrasts among {R1nc, R2, R4} | 6 of 18 exclude zero, all involving R2 (largest 3.29); 0 of 18 equivalent after adjustment | replaces the residual TOST |
| S9.12 | V1.12 | Logit scale; wild cluster bootstrap; converged crossed LRT | H2, H2b and the crop effect hold on the logit scale; remaining interaction n.s. (crossed χ²(6) = 9.9, p = 0.13; logit 4.9, p = 0.56) | corrects the crossed LRT of S9.9 |
| S9.13 | V1.13, V1.14 | Follow-up runs: R1ct, R1ns, R2va, ShallowConvNet-MN | with consistent test cropping the baselines still lose 2.1–3.3 points against R1nc and CSOANet-v2 none; R2va or max-norm reduces the R2 × ShallowConvNet interaction to non-significance; max-norm prevents all 30 ShallowConvNet divergences under R3 and does not change R1 or R1nc | intervals superseded by S9.14 (deterministic seeds); recovery percentages withdrawn |
| S9.14 | V1.15 | Corrected design (R1nc, ShallowConvNet-MN); all exploratory contrasts; CSOANet-v2 × R3 diagnosis | H3 B1 with subjects independent (intermediate with clusters, S9.15); without R3 no recipe effect (p = 0.58) or interaction (p = 0.11); H2b −1.29 | stands; the global Holm column of V1.15 is replaced by family-wise Holm (S9.16) |
| S9.15 | V1.18 | Clustered pairwise categories for both designs; remaining non-neutralities | corrected design: 14 of 24 definitive with clusters (intermediate, not B1); ShallowConvNet-MN loses 1.81 (−3.19, −0.50) under R1nc relative to the others; CSOANet-v2 loses 11.08 (−15.75, −6.37) under R3 | main text from V1.18 (post hoc) |
| S9.16 | V1.19 | Multiplicity families (crop, constraints, remaining non-neutralities, R2 checkpoint rule) | crop: 4 of 5 Holm p < 0.01 (CSOANet-v2 0.062); constraints: R2, R3, R4; remaining: HB-type 0.0098, HC-type 0.0042; R2va mean 0.0084 | new; no new estimation |
| S9.17 | V1.22 | Diagnostic runs: ShallowConvNet R3 in full precision; CSOANet-v2 R3 with one change each and rerun; BN re-estimation; PhysioNet-MI R1 / R1nc | non-finite losses were half-precision overflow; CSOANet-v2's R3 failure is an early collapse removed by any one change in Lee2019-MI; BN statistics do not explain the crop's harm; on PhysioNet-MI the crop's asymmetry is small | new |

## Part A. Analyses added in V1.1 and V1.2

Added after an internal review of manuscript V1.0 (S4 row 14; `analysis/revision_v11.py`).

## S9.1 Training-run clustering

Crossed random effects for subject and training run (dataset × fold × architecture × recipe, seed-averaged), ML fits. H1 χ²(3) = 29.1, p = 2.1e-06; H2 χ²(9) = 95.3, p = 1.4e-16. Variance components (points²): subject 117.0, training run 5.38, residual 15.04.

**H3 intervals with a random intercept per dataset × fold cluster** (10 clusters; t on 9 df; Bonferroni 99.79 %). Registered category beside the clustered one.

| pair                        | recipe   |   mean |     lo |    hi |   icc | registered   | category   |
|:----------------------------|:---------|-------:|-------:|------:|------:|:-------------|:-----------|
| EEGNet - ShallowConvNet     | R1       |   0.75 |  -4.68 |  6.18 |  0.33 | I            | I          |
| EEGNet - ShallowConvNet     | R2       |   4.02 |   0.09 |  7.96 |  0.12 | A            | A          |
| EEGNet - ShallowConvNet     | R3       |   4.91 |   0.28 |  9.54 |  0.26 | A            | A          |
| EEGNet - ShallowConvNet     | R4       |   2.47 |  -0.49 |  5.42 |  0.09 | A            | I          |
| EEGNet - MI-BMInet          | R1       |  -2.66 |  -6.25 |  0.93 |  0.21 | B            | I          |
| EEGNet - MI-BMInet          | R2       |  -0.19 |  -2.04 |  1.67 |  0.01 | E            | I          |
| EEGNet - MI-BMInet          | R3       |  -0.34 |  -2.37 |  1.69 |  0.08 | E            | I          |
| EEGNet - MI-BMInet          | R4       |   0.25 |  -1.18 |  1.68 |  0.02 | E            | E          |
| EEGNet - CSOANet-v2         | R1       |   1.41 |  -3.97 |  6.80 |  0.30 | I            | I          |
| EEGNet - CSOANet-v2         | R2       |   4.97 |   1.12 |  8.81 |  0.11 | A            | A          |
| EEGNet - CSOANet-v2         | R3       |  17.18 |   5.84 | 28.52 |  0.60 | A            | A          |
| EEGNet - CSOANet-v2         | R4       |   6.68 |   2.71 | 10.65 |  0.14 | A            | A          |
| ShallowConvNet - MI-BMInet  | R1       |  -3.41 |  -7.06 |  0.23 |  0.15 | B            | I          |
| ShallowConvNet - MI-BMInet  | R2       |  -4.23 |  -8.23 | -0.24 |  0.27 | B            | B          |
| ShallowConvNet - MI-BMInet  | R3       |  -5.26 | -10.20 | -0.32 |  0.30 | B            | B          |
| ShallowConvNet - MI-BMInet  | R4       |  -2.22 |  -5.19 |  0.75 |  0.14 | B            | I          |
| ShallowConvNet - CSOANet-v2 | R1       |   0.68 |  -2.51 |  3.87 |  0.07 | I            | I          |
| ShallowConvNet - CSOANet-v2 | R2       |   0.94 |  -3.09 |  4.96 |  0.19 | I            | I          |
| ShallowConvNet - CSOANet-v2 | R3       |  12.29 |   1.52 | 23.05 |  0.50 | A            | A          |
| ShallowConvNet - CSOANet-v2 | R4       |   4.21 |  -0.14 |  8.57 |  0.17 | A            | I          |
| MI-BMInet - CSOANet-v2      | R1       |   4.09 |   0.95 |  7.23 |  0.07 | A            | A          |
| MI-BMInet - CSOANet-v2      | R2       |   5.17 |   2.40 |  7.94 |  0.08 | A            | A          |
| MI-BMInet - CSOANet-v2      | R3       |  17.54 |   6.42 | 28.66 |  0.58 | A            | A          |
| MI-BMInet - CSOANet-v2      | R4       |   6.43 |   2.81 | 10.05 |  0.13 | A            | A          |

Definitive: 13 of 24; definitive ↔ definitive changes across recipes: 0; H3 would not be supported (outcome: intermediate).

## S9.2 Without R3

H1 χ²(2) = 183.4; H2 χ²(6) = 59.0, p = 7.1e-11; crossed subject + run: H2 χ²(6) = 21.0, p = 0.0018. Fixed-effect shares: A 0.56, R 0.34, A×R 0.10. Recipe ranges: EEGNet 6.21, ShallowConvNet 4.54, MI-BMInet 3.34, CSOANet-v2 1.79.

## S9.3 Condition T and T′ against R4

Mean difference per architecture (points) with subject-level and clustered 95 % CIs.

| comparison   | architecture   |   mean |    lo |    hi |   lo_cluster |   hi_cluster |
|:-------------|:---------------|-------:|------:|------:|-------------:|-------------:|
| T-R4         | EEGNet         |  -0.47 | -1.07 |  0.13 |        -1.26 |         0.32 |
| T-R4         | ShallowConvNet |  -1.01 | -1.79 | -0.23 |        -2.42 |         0.44 |
| T-R4         | MI-BMInet      |   0.03 | -0.75 |  0.82 |        -1.17 |         1.26 |
| T-R4         | CSOANet-v2     |  -0.01 | -0.58 |  0.55 |        -0.94 |         0.93 |
| Tprime-R4    | EEGNet         |   0.28 | -0.31 |  0.88 |        -0.42 |         0.98 |
| Tprime-R4    | ShallowConvNet |   0.45 | -0.01 |  0.92 |        -0.10 |         1.01 |
| Tprime-R4    | MI-BMInet      |   0.95 |  0.42 |  1.47 |         0.04 |         1.86 |
| Tprime-R4    | CSOANet-v2     |   0.42 | -0.60 |  1.43 |        -1.35 |         2.15 |

## S9.4 Condition-T search-space regression

Validation balanced accuracy on the fold-1 tuning split (both datasets, 24 configurations × 4 architectures × 2 units) regressed on the configuration dimensions with unit × architecture effects; R² = 0.91, n = 384. Reference levels: Adam, constant schedule, batch 16, no augmentation, no label smoothing, early stopping on validation accuracy.

| term                      |   coef |    lo |    hi |    p |
|:--------------------------|-------:|------:|------:|-----:|
| C(optimizer)[T.adamw]     |  -0.24 | -1.22 |  0.74 | 0.63 |
| C(schedule)[T.cosine]     |   0.55 | -0.47 |  1.58 | 0.29 |
| C(schedule)[T.step]       |   0.64 | -0.64 |  1.91 | 0.33 |
| C(batch)[T.32]            |   1.64 |  0.33 |  2.95 | 0.01 |
| C(batch)[T.64]            |   1.59 |  0.44 |  2.74 | 0.01 |
| C(select)[T.val_loss_all] |  -1.82 | -2.76 | -0.88 | 0.00 |
| loglr                     |  -0.55 | -1.40 |  0.30 | 0.20 |
| noise                     |  -0.42 | -1.44 |  0.60 | 0.42 |
| shift                     |  -0.24 | -1.11 |  0.63 | 0.59 |
| crop                      |  -5.89 | -6.89 | -4.90 | 0.00 |
| chdrop                    |   0.98 | -0.15 |  2.12 | 0.09 |
| mixup                     |   0.28 | -0.57 |  1.14 | 0.52 |
| ls                        |  -0.24 | -1.16 |  0.68 | 0.61 |

## S9.5 Small-sample sensitivity of the clustered H3 intervals (V1.2)

Methods: t9 = random intercept per dataset × fold cluster, t(9) (V1.1); t8_dataset = with a dataset fixed effect, t(8); z = normal critical value; boot = cluster bootstrap over the 10 clusters (2,000 resamples), normal critical value. All Bonferroni 99.79 %.

| method     |   n_definitive |   sign_reversals |   equiv_better |   inc_def | outcome      |   median_halfwidth |
|:-----------|---------------:|-----------------:|---------------:|----------:|:-------------|-------------------:|
| t9         |             13 |                0 |              0 |        17 | intermediate |               3.89 |
| t8_dataset |             11 |                0 |              0 |        15 | intermediate |               3.78 |
| z          |             20 |                0 |              3 |        10 | A'           |               2.80 |
| boot       |             20 |                0 |              3 |        10 | A'           |               2.50 |

Categories by method:

| pair                        | recipe   | boot   | t8_dataset   | t9   | z   |
|:----------------------------|:---------|:-------|:-------------|:-----|:----|
| EEGNet - CSOANet-v2         | R1       | I      | I            | I    | I   |
| EEGNet - CSOANet-v2         | R2       | A      | A            | A    | A   |
| EEGNet - CSOANet-v2         | R3       | A      | A            | A    | A   |
| EEGNet - CSOANet-v2         | R4       | A      | A            | A    | A   |
| EEGNet - MI-BMInet          | R1       | B      | I            | I    | B   |
| EEGNet - MI-BMInet          | R2       | E      | I            | I    | E   |
| EEGNet - MI-BMInet          | R3       | E      | I            | I    | E   |
| EEGNet - MI-BMInet          | R4       | E      | E            | E    | E   |
| EEGNet - ShallowConvNet     | R1       | I      | I            | I    | I   |
| EEGNet - ShallowConvNet     | R2       | A      | I            | A    | A   |
| EEGNet - ShallowConvNet     | R3       | A      | A            | A    | A   |
| EEGNet - ShallowConvNet     | R4       | A      | I            | I    | A   |
| MI-BMInet - CSOANet-v2      | R1       | A      | A            | A    | A   |
| MI-BMInet - CSOANet-v2      | R2       | A      | A            | A    | A   |
| MI-BMInet - CSOANet-v2      | R3       | A      | A            | A    | A   |
| MI-BMInet - CSOANet-v2      | R4       | A      | A            | A    | A   |
| ShallowConvNet - CSOANet-v2 | R1       | I      | I            | I    | I   |
| ShallowConvNet - CSOANet-v2 | R2       | I      | I            | I    | I   |
| ShallowConvNet - CSOANet-v2 | R3       | A      | A            | A    | A   |
| ShallowConvNet - CSOANet-v2 | R4       | A      | I            | I    | A   |
| ShallowConvNet - MI-BMInet  | R1       | B      | I            | I    | B   |
| ShallowConvNet - MI-BMInet  | R2       | B      | I            | B    | B   |
| ShallowConvNet - MI-BMInet  | R3       | B      | B            | B    | B   |
| ShallowConvNet - MI-BMInet  | R4       | B      | I            | I    | B   |

**Leave-one-fold-out, registered subject-level H3.**

| left_out    |   N | outcome   |   n_definitive |   sign_reversals |   equiv_better |
|:------------|----:|:----------|---------------:|-----------------:|---------------:|
| drop_fold_1 |  84 | A'        |             20 |                0 |              3 |
| drop_fold_2 |  84 | A'        |             20 |                0 |              3 |
| drop_fold_3 |  85 | A'        |             21 |                0 |              3 |
| drop_fold_4 |  85 | A'        |             21 |                0 |              5 |
| drop_fold_5 |  86 | A'        |             20 |                0 |              3 |

## S9.6 Differences-in-differences (points; 95 % CI, subject-level and clustered)

Each row is the change in the pairwise difference from R1 to the named recipe. For EEGNet − CSOANet-v2, R2−R1 is the registered H2b.

| pair                | contrast   |   mean |    lo |    hi |   lo_cl |   hi_cl |
|:--------------------|:-----------|-------:|------:|------:|--------:|--------:|
| EEGNet − MI-BMInet  | R2-R1      |   2.44 |  1.42 |  3.47 |    1.22 |    3.66 |
| EEGNet − MI-BMInet  | R3-R1      |   2.30 |  1.42 |  3.17 |    0.91 |    3.70 |
| EEGNet − MI-BMInet  | R4-R1      |   2.87 |  1.79 |  3.94 |    0.87 |    4.94 |
| EEGNet − CSOANet-v2 | R2-R1      |   3.50 |  2.29 |  4.71 |    1.39 |    5.67 |
| EEGNet − CSOANet-v2 | R3-R1      |  15.81 | 13.71 | 17.90 |   10.28 |   21.28 |
| EEGNet − CSOANet-v2 | R4-R1      |   5.20 |  3.84 |  6.57 |    2.18 |    8.35 |

## S9.7 Search-space regression with configuration-clustered standard errors (V1.2)

| term                      |   coef |    lo |    hi |    p |
|:--------------------------|-------:|------:|------:|-----:|
| C(optimizer)[T.adamw]     |  -0.24 | -0.87 |  0.39 | 0.46 |
| C(schedule)[T.cosine]     |   0.55 | -0.10 |  1.21 | 0.10 |
| C(schedule)[T.step]       |   0.64 | -0.15 |  1.42 | 0.11 |
| C(batch)[T.32]            |   1.64 |  0.91 |  2.38 | 0.00 |
| C(batch)[T.64]            |   1.59 |  1.02 |  2.17 | 0.00 |
| C(select)[T.val_loss_all] |  -1.82 | -2.40 | -1.24 | 0.00 |
| loglr                     |  -0.55 | -1.14 |  0.03 | 0.06 |
| noise                     |  -0.42 | -0.95 |  0.10 | 0.11 |
| shift                     |  -0.24 | -0.98 |  0.51 | 0.53 |
| crop                      |  -5.89 | -6.62 | -5.17 | 0.00 |
| chdrop                    |   0.98 |  0.21 |  1.76 | 0.01 |
| mixup                     |   0.28 | -0.34 |  0.91 | 0.38 |
| ls                        |  -0.24 | -0.69 |  0.21 | 0.29 |

**Cropping effect by architecture** (separate regressions, configuration-clustered SEs):

| architecture   |   coef |     lo |    hi |
|:---------------|-------:|-------:|------:|
| EEGNet         |  -9.50 | -10.17 | -8.83 |
| ShallowConvNet |  -5.81 |  -6.58 | -5.05 |
| MI-BMInet      |  -6.83 |  -7.47 | -6.19 |
| CSOANet-v2     |  -1.43 |  -3.35 |  0.50 |

## S9.8 F1 under R1 without cropping (exploratory, run 24 November 2026)

R1nc = R1 with the cropping augmentation switched off; 120 runs (4 architectures × 3 seeds × 5 folds × 2 datasets), frozen driver with one added recipe (`train/explore_r1_nocrop.py`), analysed with `analysis/explore_r1nc_analysis.py`. Per-run results: `docs/exploratory_r1nocrop/`.

**Cell means, F1 float32 (%).**

| architecture   |    R1 |   R1nc |    R4 |
|:---------------|------:|-------:|------:|
| EEGNet         | 70.62 |  76.47 | 76.82 |
| ShallowConvNet | 69.83 |  73.81 | 74.37 |
| MI-BMInet      | 73.24 |  76.98 | 76.58 |
| CSOANet-v2     | 69.12 |  70.20 | 70.13 |

**Contrasts (points; 95 % CI subject-level, and clustered by dataset × fold).**

| architecture        | contrast       |   mean |    lo |   hi |   lo_cluster |   hi_cluster |
|:--------------------|:---------------|-------:|------:|-----:|-------------:|-------------:|
| EEGNet              | R1nc-R1        |   5.86 |  4.83 | 6.89 |         3.66 |         8.05 |
| EEGNet              | R4-R1nc        |   0.35 | -0.40 | 1.10 |        -0.98 |         1.69 |
| ShallowConvNet      | R1nc-R1        |   3.98 |  3.24 | 4.72 |         2.57 |         5.35 |
| ShallowConvNet      | R4-R1nc        |   0.56 | -0.12 | 1.23 |        -0.64 |         1.73 |
| MI-BMInet           | R1nc-R1        |   3.74 |  2.97 | 4.51 |         2.02 |         5.43 |
| MI-BMInet           | R4-R1nc        |  -0.40 | -1.05 | 0.26 |        -1.62 |         0.79 |
| CSOANet-v2          | R1nc-R1        |   1.07 |  0.33 | 1.81 |        -0.13 |         2.23 |
| CSOANet-v2          | R4-R1nc        |  -0.07 | -0.83 | 0.69 |        -1.45 |         1.28 |
| EEGNet − CSOANet-v2 | gap under R1   |   1.49 |  0.25 | 2.73 |        -1.44 |         4.27 |
| EEGNet − CSOANet-v2 | gap under R1nc |   6.28 |  4.98 | 7.57 |         3.78 |         8.69 |
| EEGNet − CSOANet-v2 | gap under R4   |   6.70 |  5.51 | 7.89 |         4.58 |         8.78 |
| EEGNet − CSOANet-v2 | DiD R1nc-R1    |   4.78 |  3.66 | 5.90 |         2.66 |         6.97 |
| EEGNet − CSOANet-v2 | DiD R4-R1nc    |   0.42 | -0.63 | 1.48 |        -1.40 |         2.28 |

**R1nc − R1 by dataset (points).**

| dataset    |   EEGNet |   ShallowConvNet |   MI-BMInet |   CSOANet-v2 |
|:-----------|---------:|-----------------:|------------:|-------------:|
| Cho2017    |     3.71 |             2.35 |        2.09 |         0.01 |
| Lee2019_MI |     7.92 |             5.55 |        5.33 |         2.10 |

**Run diagnostics (means over runs).**

| architecture   | recipe   |   train_acc |   val_acc |   best_epoch |   training_failure |
|:---------------|:---------|------------:|----------:|-------------:|-------------------:|
| CSOANet-v2     | R1       |       73.60 |     69.59 |        23.47 |               0.00 |
| CSOANet-v2     | R1nc     |       75.03 |     70.95 |        30.27 |               0.00 |
| CSOANet-v2     | R4       |       76.67 |     70.55 |        22.77 |               0.00 |
| EEGNet         | R1       |       74.74 |     71.30 |        23.50 |               0.00 |
| EEGNet         | R1nc     |       81.07 |     77.24 |        32.13 |               0.00 |
| EEGNet         | R4       |       82.92 |     77.79 |        30.80 |               0.00 |
| MI-BMInet      | R1       |       81.41 |     73.91 |        37.10 |               0.00 |
| MI-BMInet      | R1nc     |       85.91 |     77.52 |        33.93 |               0.00 |
| MI-BMInet      | R4       |       86.47 |     76.71 |        22.73 |               0.00 |
| ShallowConvNet | R1       |       83.13 |     70.93 |        19.90 |               0.00 |
| ShallowConvNet | R1nc     |       92.71 |     74.25 |        26.63 |               0.00 |
| ShallowConvNet | R4       |       92.87 |     74.76 |        21.87 |               0.00 |

## Part B. Analyses added in V1.4–V1.6

## S9.9 Residuals among {R1nc, R2, R4}, H2b with R1nc, fold-1 check (V1.4)

`analysis/revision_v14.py`; S4 row 16.

**Interaction residuals among {R1nc, R2, R4}.** Cell means (%) and interaction residuals (points). The reading of these residuals as "additive" is superseded by S9.11.

| architecture   |   R1nc |    R2 |    R4 |   residual R1nc |   residual R2 |   residual R4 |
|:---------------|-------:|------:|------:|----------------:|--------------:|--------------:|
| EEGNet         |  76.47 | 75.91 | 76.82 |           -0.12 |         -0.01 |          0.13 |
| ShallowConvNet |  73.81 | 71.86 | 74.37 |            0.28 |         -1.00 |          0.72 |
| MI-BMInet      |  76.98 | 76.09 | 76.58 |            0.24 |          0.02 |         -0.27 |
| CSOANet-v2     |  70.20 | 70.92 | 70.13 |           -0.40 |          0.99 |         -0.58 |

Recipe ranges: EEGNet 0.92, ShallowConvNet 2.51, MI-BMInet 0.89, CSOANet-v2 0.79. Interaction LRT: subject random intercept χ²(6) = 23.7, p = 0.0006; crossed subject + run χ²(6) = 4.6, p = 0.60 (*corrected in S9.12:* this fit had not converged; the best converged fit gives χ²(6) = 9.9, p = 0.13). H2b contrast with R1nc in place of R1: -1.29 [-2.29, -0.29], clustered [-2.57, 0.00].

**R1nc − R1 on the 22 fold-1 test subjects** (not used by the search-space regression).

| contrast              |   mean |    lo |   hi |     n |
|:----------------------|-------:|------:|-----:|------:|
| EEGNet                |   3.52 |  1.78 | 5.25 | 22.00 |
| ShallowConvNet        |   4.63 |  2.84 | 6.42 | 22.00 |
| MI-BMInet             |   2.40 |  0.82 | 3.98 | 22.00 |
| CSOANet-v2            |   1.33 | -0.39 | 3.04 | 22.00 |
| DiD EEGNet-CSOANet-v2 |   2.19 |  0.12 | 4.26 | 22.00 |

## S9.10 F2 intervals, residual TOST (withdrawn) and Cho2017 half (V1.5)

`analysis/revision_v15.py`; S4 row 17.

**Interaction residuals among {R1nc, R2, R4} with clustered 95 % CIs and TOST** (90 % CI within ±2; random intercept per dataset × fold cluster, t(9)). *Withdrawn in V1.6:* the ±2-point SESOI applies to pairwise differences, not to single residuals; the `equivalent` column is not a valid equivalence test and is kept only as a record. The clustered 95 % CIs remain valid as descriptions; four of them (ShallowConvNet and CSOANet-v2 under R2 and R4) exclude zero. See S9.11.

| architecture   | recipe   |   residual |    lo |    hi |   tost90_lo |   tost90_hi | equivalent   |
|:---------------|:---------|-----------:|------:|------:|------------:|------------:|:-------------|
| EEGNet         | R1nc     |      -0.12 | -0.75 |  0.51 |       -0.63 |        0.39 | True         |
| EEGNet         | R2       |      -0.01 | -0.39 |  0.37 |       -0.32 |        0.29 | True         |
| EEGNet         | R4       |       0.14 | -0.55 |  0.83 |       -0.42 |        0.70 | True         |
| ShallowConvNet | R1nc     |       0.28 | -0.29 |  0.84 |       -0.19 |        0.74 | True         |
| ShallowConvNet | R2       |      -0.99 | -1.59 | -0.40 |       -1.48 |       -0.51 | True         |
| ShallowConvNet | R4       |       0.72 |  0.24 |  1.19 |        0.33 |        1.10 | True         |
| MI-BMInet      | R1nc     |       0.24 | -0.23 |  0.71 |       -0.14 |        0.62 | True         |
| MI-BMInet      | R2       |       0.03 | -0.29 |  0.34 |       -0.23 |        0.28 | True         |
| MI-BMInet      | R4       |      -0.27 | -0.72 |  0.17 |       -0.63 |        0.09 | True         |
| CSOANet-v2     | R1nc     |      -0.40 | -1.03 |  0.23 |       -0.91 |        0.11 | True         |
| CSOANet-v2     | R2       |       0.99 |  0.51 |  1.46 |        0.60 |        1.37 | True         |
| CSOANet-v2     | R4       |      -0.58 | -1.12 | -0.05 |       -1.02 |       -0.15 | True         |

**F2 pairwise intervals (registered subject-level model; Bonferroni 99.79 %).** In F2 every subject has their own trained networks, so subject-level intervals already account for training-run clustering.

| pair                        | recipe   |   mean |     lo |    hi | category   |
|:----------------------------|:---------|-------:|-------:|------:|:-----------|
| EEGNet - ShallowConvNet     | R1       |  -3.54 |  -7.50 |  0.41 | I          |
| EEGNet - ShallowConvNet     | R2       |  -3.43 |  -8.68 |  1.82 | I          |
| EEGNet - ShallowConvNet     | R3       |   1.48 |  -3.30 |  6.26 | I          |
| EEGNet - ShallowConvNet     | R4       |  -3.40 |  -7.94 |  1.13 | I          |
| EEGNet - MI-BMInet          | R1       |  -4.06 |  -7.46 | -0.66 | B          |
| EEGNet - MI-BMInet          | R2       |  -7.54 | -12.93 | -2.15 | B          |
| EEGNet - MI-BMInet          | R3       |  -1.23 |  -5.89 |  3.44 | I          |
| EEGNet - MI-BMInet          | R4       |  -5.49 |  -9.52 | -1.46 | B          |
| EEGNet - CSOANet-v2         | R1       |  -7.52 | -12.41 | -2.63 | B          |
| EEGNet - CSOANet-v2         | R2       |  -6.73 | -13.49 |  0.02 | I          |
| EEGNet - CSOANet-v2         | R3       |  -6.37 | -12.82 |  0.08 | I          |
| EEGNet - CSOANet-v2         | R4       |  -7.48 | -13.76 | -1.19 | B          |
| ShallowConvNet - MI-BMInet  | R1       |  -0.51 |  -4.07 |  3.04 | I          |
| ShallowConvNet - MI-BMInet  | R2       |  -4.10 |  -7.14 | -1.07 | B          |
| ShallowConvNet - MI-BMInet  | R3       |  -2.71 |  -7.03 |  1.61 | I          |
| ShallowConvNet - MI-BMInet  | R4       |  -2.09 |  -4.95 |  0.76 | I          |
| ShallowConvNet - CSOANet-v2 | R1       |  -3.98 |  -8.40 |  0.45 | I          |
| ShallowConvNet - CSOANet-v2 | R2       |  -3.30 |  -7.23 |  0.63 | I          |
| ShallowConvNet - CSOANet-v2 | R3       |  -7.85 | -12.83 | -2.87 | B          |
| ShallowConvNet - CSOANet-v2 | R4       |  -4.07 |  -8.77 |  0.62 | I          |
| MI-BMInet - CSOANet-v2      | R1       |  -3.46 |  -6.90 | -0.03 | B          |
| MI-BMInet - CSOANet-v2      | R2       |   0.80 |  -3.68 |  5.28 | I          |
| MI-BMInet - CSOANet-v2      | R3       |  -5.14 | -10.21 | -0.07 | B          |
| MI-BMInet - CSOANet-v2      | R4       |  -1.98 |  -6.93 |  2.97 | I          |

**F2 flagged runs per cell** (of 162).

| architecture   |   R1 |   R2 |   R3 |   R4 |
|:---------------|-----:|-----:|-----:|-----:|
| EEGNet         |   42 |    6 |    0 |    2 |
| ShallowConvNet |    7 |    0 |    3 |    1 |
| MI-BMInet      |   16 |   10 |   21 |    8 |
| CSOANet-v2     |    1 |    4 |    2 |    1 |

**F2 cell means with flagged runs excluded (%).**

| architecture   |    R1 |    R2 |    R3 |    R4 |
|:---------------|------:|------:|------:|------:|
| EEGNet         | 60.17 | 58.92 | 59.74 | 58.04 |
| ShallowConvNet | 61.74 | 62.06 | 58.40 | 61.38 |
| MI-BMInet      | 62.73 | 67.20 | 62.73 | 64.10 |
| CSOANet-v2     | 65.34 | 65.75 | 66.31 | 65.52 |

**Cho2017 half of the R1nc runs (check with a fixed analysis script, not an independent replication; clustered on 5 folds).**

| contrast              |   mean |    lo |   hi |   lo_cluster |   hi_cluster |     n |
|:----------------------|-------:|------:|-----:|-------------:|-------------:|------:|
| EEGNet                |   3.71 |  2.63 | 4.80 |         2.20 |         5.23 | 52.00 |
| ShallowConvNet        |   2.35 |  1.47 | 3.24 |         1.09 |         3.61 | 52.00 |
| MI-BMInet             |   2.09 |  1.05 | 3.13 |        -0.25 |         4.44 | 52.00 |
| CSOANet-v2            |   0.01 | -0.77 | 0.78 |        -1.08 |         1.09 | 52.00 |
| DiD EEGNet-CSOANet-v2 |   3.71 |  2.43 | 4.99 |         1.93 |         5.48 | 52.00 |

Condition-T search space: 11 of 24 configurations have cropping on.

## S9.11 Equivalence tests on the 2 × 2 interaction contrasts among {R1nc, R2, R4} (V1.6)

`analysis/revision_v16.py`; S4 row 18. Replaces the residual TOST of S9.10.

Each row is a difference-in-differences, "X vs Y" = gap under X minus gap under Y. Random intercept per dataset × fold cluster (10 clusters), t(9). TOST against ±2 points at the unadjusted 90 % level and at the Bonferroni level for 18 contrasts (99.44 % two-sided). The 18 contrasts carry 6 independent degrees of freedom. Sorted by absolute size.

| pair                        | contrast   |   DiD |   95 % lo |   95 % hi |   90 % lo |   90 % hi | equiv. (unadj.)   |   adj. lo |   adj. hi | equiv. (Bonf.)   |
|:----------------------------|:-----------|------:|----------:|----------:|----------:|----------:|:------------------|----------:|----------:|:-----------------|
| ShallowConvNet - CSOANet-v2 | R4 vs R2   |  3.29 |      2.08 |      4.50 |      2.31 |      4.27 | False             |      1.36 |      5.23 | False            |
| ShallowConvNet - CSOANet-v2 | R2 vs R1nc | -2.65 |     -4.55 |     -0.75 |     -4.19 |     -1.11 | False             |     -5.69 |      0.39 | False            |
| ShallowConvNet - MI-BMInet  | R4 vs R2   |  2.01 |      0.95 |      3.07 |      1.15 |      2.87 | False             |      0.31 |      3.71 | False            |
| EEGNet - CSOANet-v2         | R4 vs R2   |  1.72 |      0.02 |      3.42 |      0.34 |      3.09 | False             |     -1.00 |      4.44 | False            |
| MI-BMInet - CSOANet-v2      | R2 vs R1nc | -1.61 |     -2.75 |     -0.47 |     -2.53 |     -0.68 | False             |     -3.43 |      0.22 | False            |
| EEGNet - ShallowConvNet     | R4 vs R2   | -1.57 |     -2.84 |     -0.29 |     -2.60 |     -0.53 | False             |     -3.61 |      0.47 | False            |
| EEGNet - ShallowConvNet     | R2 vs R1nc |  1.37 |     -0.25 |      3.00 |      0.06 |      2.69 | False             |     -1.23 |      3.97 | False            |
| EEGNet - CSOANet-v2         | R2 vs R1nc | -1.28 |     -2.57 |      0.00 |     -2.32 |     -0.24 | False             |     -3.34 |      0.78 | False            |
| MI-BMInet - CSOANet-v2      | R4 vs R2   |  1.26 |     -0.23 |      2.75 |      0.06 |      2.47 | False             |     -1.12 |      3.64 | False            |
| ShallowConvNet - MI-BMInet  | R2 vs R1nc | -1.06 |     -2.57 |      0.46 |     -2.28 |      0.17 | False             |     -3.48 |      1.37 | False            |
| ShallowConvNet - MI-BMInet  | R4 vs R1nc |  0.96 |     -0.24 |      2.15 |     -0.01 |      1.92 | True              |     -0.95 |      2.87 | False            |
| EEGNet - MI-BMInet          | R4 vs R1nc |  0.78 |     -1.15 |      2.71 |     -0.78 |      2.34 | False             |     -2.31 |      3.87 | False            |
| ShallowConvNet - CSOANet-v2 | R4 vs R1nc |  0.63 |     -1.05 |      2.30 |     -0.73 |      1.98 | True              |     -2.05 |      3.31 | False            |
| EEGNet - MI-BMInet          | R4 vs R2   |  0.45 |     -0.76 |      1.66 |     -0.53 |      1.43 | True              |     -1.49 |      2.39 | False            |
| EEGNet - CSOANet-v2         | R4 vs R1nc |  0.44 |     -1.40 |      2.28 |     -1.05 |      1.93 | True              |     -2.50 |      3.39 | False            |
| MI-BMInet - CSOANet-v2      | R4 vs R1nc | -0.33 |     -1.72 |      1.06 |     -1.46 |      0.80 | True              |     -2.56 |      1.90 | False            |
| EEGNet - MI-BMInet          | R2 vs R1nc |  0.32 |     -0.92 |      1.55 |     -0.68 |      1.31 | True              |     -1.66 |      2.29 | False            |
| EEGNet - ShallowConvNet     | R4 vs R1nc | -0.18 |     -2.06 |      1.69 |     -1.70 |      1.34 | True              |     -3.18 |      2.82 | False            |

Summary: 6 of 18 contrasts have 95 % intervals excluding zero, all involving R2; 7 of 18 are equivalent at the unadjusted level; 0 after Bonferroni adjustment. No R4-versus-R1nc contrast excludes zero.

## S9.12 Logit scale, wild cluster bootstrap and corrected crossed tests (V1.12)

`analysis/revision_v17.py`; S4 row 19.

**Likelihood-ratio tests with crossed subject and training-run random effects** (best converged fit over the BFGS, Nelder–Mead and Powell optimisers).

| Table | Scale | H1 (recipe) | H2 (interaction) |
|---|---|---|---|
| R1–R4 (registered) | percentage | χ²(3) = 29.1, p = 2.1e-06 | χ²(9) = 95.3, p = 1.4e-16 |
| R1–R4 (registered) | logit | χ²(3) = 31.9, p = 5.6e-07 | χ²(9) = 75.4, p = 1.3e-12 |
| R1, R2, R4 | percentage | χ²(2) = 50.3, p = 1.2e-11 | χ²(6) = 21.0, p = 0.0018 |
| R1nc, R2, R4 | percentage | χ²(2) = 4.3, p = 0.12 | χ²(6) = 9.9, p = 0.13 |
| R1nc, R2, R4 | logit | χ²(2) = 2.49, p = 0.29 | χ²(6) = 4.9, p = 0.56 |

With subjects as the only random effect, on the logit scale: registered H1 χ²(3) = 140.4, H2 χ²(9) = 261.32; {R1nc, R2, R4} H2 χ²(6) = 9.98, p = 0.13.

**Gap changes on the logit scale** (EEGNet − CSOANet-v2, relative to R1; random intercept per cluster, t(9)): R2 +0.22 (0.12, 0.32); R4 +0.27 (0.09, 0.45); R1nc (crop effect) +0.26 (0.12, 0.39). H2b with R1nc in place of R1: −0.04 (−0.11, 0.04).

**The 18 2 × 2 contrasts among {R1nc, R2, R4}.** Percentage scale: 6 exclude zero at 95 %, 2 after Bonferroni (ShallowConvNet − MI-BMInet and ShallowConvNet − CSOANet-v2, R4 vs R2). Logit scale: 4 and 0. Full table: `F1_did18_pct_logit.csv`.

**Wild cluster bootstrap** (percentage points; 10 clusters; Webb weights; 9,999 draws; WCU bootstrap-t 95 % CI; WCR p-value). "X vs Y" = contrast under X minus under Y.

| Contrast | Mean | 95 % lo | 95 % hi | p |
|---|---|---|---|---|
| H2b R2 vs R1 | +3.50 | 1.44 | 5.51 | 0.0015 |
| H2b R4 vs R1 | +5.20 | 2.04 | 8.39 | 0.0026 |
| H2b R2 vs R1nc | -1.29 | -2.25 | -0.35 | 0.0163 |
| gap change R1nc vs R1 | +4.78 | 2.74 | 6.87 | 0.0009 |
| Shallow-CSOA R4 vs R2 | +3.30 | 2.02 | 4.52 | 0.0007 |
| Shallow-MI R4 vs R2 | +2.01 | 0.93 | 3.13 | 0.0011 |
| EEG-MI R2 vs R1 | +2.44 | 1.13 | 3.72 | 0.0007 |
| R1nc-R1 EEGNet | +5.86 | 3.75 | 8.04 | 0.0006 |
| R1nc-R1 ShallowConvNet | +3.98 | 2.59 | 5.42 | 0.0005 |
| R1nc-R1 MI-BMInet | +3.74 | 2.01 | 5.45 | 0.0007 |
| R1nc-R1 CSOANet-v2 | +1.07 | -0.07 | 2.21 | 0.0564 |

## S9.13 Follow-up runs: crop variants, R2 checkpoint rule and ShallowConvNet with max-norm (V1.13, V1.14)

`train/explore_rev6.py`, `tools/run_rev6.ps1`, `analysis/revision_v18.py`; S4 rows 20–22. F1 (Lee2019-MI and Cho2017), the registered folds and seeds 0–2; all models retained. No follow-up run was flagged.

- **R1ct.** R1 with validation and test windows cropped by the same transform at the fixed middle offset (keep 90 %, shift to the start, zero-fill). int8 calibration uses uncropped training trials.
- **R1ns.** R1 with the crop applied in place: the kept segment is not shifted, and the samples outside it are zeroed.
- **R2va.** R2 with the checkpoint chosen by the highest validation balanced accuracy over all epochs.
- **ShallowConvNet-MN.** The study's ShallowConvNet with the Keras reference max-norm constraints (convolutional filters 2.0, dense layer 0.5), run under R1, R1nc, R2, R3 and R4.

**Cell means, float32 (%).**

| | R1 | R1ct | R1ns | R1nc | R2 | R2va | R3 | R4 |
|---|---|---|---|---|---|---|---|---|
| EEGNet | 70.6 | 73.9 | 75.1 | 76.5 | 75.9 | 77.4 | 76.6 | 76.8 |
| ShallowConvNet | 69.8 | 70.5 | 71.3 | 73.8 | 71.9 | 74.4 | 71.6 | 74.4 |
| ShallowConvNet-MN | 69.7 | — | — | 73.6 | 75.3 | — | 76.0 | 75.4 |
| MI-BMInet | 73.2 | 74.8 | 75.5 | 77.0 | 76.1 | 77.2 | 76.9 | 76.6 |
| CSOANet-v2 | 69.1 | 70.2 | 69.8 | 70.2 | 70.9 | 71.6 | 59.3 | 70.1 |

**Median selected epoch under R2 / R2va:** EEGNet 43.5 / 58.5; ShallowConvNet 6.5 / 35.5; MI-BMInet 20.0 / 50.0; CSOANet-v2 63.5 / 69.5. ShallowConvNet-MN: R1 16.5; R1nc 22.0; R2 64.0; R3 91.5; R4 21.0.

**Flagged runs under R3:** ShallowConvNet 30 of 30, ShallowConvNet-MN 0 of 30, CSOANet-v2 11 of 30, EEGNet 0, MI-BMInet 0.

**Contrasts** (percentage points; wild cluster bootstrap, Webb weights, 9,999 draws, 10 clusters; WCU bootstrap-t 95 % CI; WCR p). "A vs B" for a gap means the gap under A minus the gap under B.

| Contrast | Mean | 95 % lo | 95 % hi | p |
|---|---|---|---|---|
| R1ct-R1 EEGNet | +3.28 | 2.24 | 4.34 | 0.0004 |
| R1ns-R1 EEGNet | +4.48 | 3.16 | 5.88 | 0.0005 |
| R1nc-R1ct EEGNet | +2.58 | 0.62 | 4.46 | 0.0028 |
| R2va-R2 EEGNet | +1.47 | -0.46 | 3.45 | 0.1402 |
| R1ct-R1 ShallowConvNet | +0.67 | -0.00 | 1.35 | 0.0489 |
| R1ns-R1 ShallowConvNet | +1.47 | 0.94 | 1.99 | 0.0005 |
| R1nc-R1ct ShallowConvNet | +3.31 | 1.69 | 4.88 | 0.0003 |
| R2va-R2 ShallowConvNet | +2.57 | 0.73 | 4.42 | 0.0077 |
| R1ct-R1 MI-BMInet | +1.61 | 0.37 | 2.82 | 0.0195 |
| R1ns-R1 MI-BMInet | +2.26 | 1.17 | 3.36 | 0.0004 |
| R1nc-R1ct MI-BMInet | +2.13 | 0.50 | 3.71 | 0.0138 |
| R2va-R2 MI-BMInet | +1.09 | -0.10 | 2.30 | 0.0895 |
| R1ct-R1 CSOANet-v2 | +1.05 | 0.04 | 2.06 | 0.0476 |
| R1ns-R1 CSOANet-v2 | +0.69 | -0.68 | 2.03 | 0.2943 |
| R1nc-R1ct CSOANet-v2 | +0.03 | -0.46 | 0.52 | 0.9260 |
| R2va-R2 CSOANet-v2 | +0.66 | -0.25 | 1.54 | 0.1266 |
| gap EEGNet-CSOANet-v2: R1ct vs R1 | +2.23 | 0.56 | 3.88 | 0.0129 |
| gap EEGNet-CSOANet-v2: R1nc vs R1ct | +2.55 | 0.77 | 4.27 | 0.0046 |
| gap EEGNet-CSOANet-v2: R1ns vs R1 | +3.80 | 1.77 | 5.85 | 0.0008 |
| ShallowConvNet-CSOANet-v2: R4 vs R2 | +3.30 | 2.04 | 4.52 | 0.0008 |
| ShallowConvNet-CSOANet-v2: R4 vs R2va | +1.38 | -0.13 | 2.85 | 0.0728 |
| ShallowConvNet-MN-CSOANet-v2: R4 vs R2 | +0.82 | -0.74 | 2.34 | 0.2357 |
| ShallowConvNet-MI-BMInet: R4 vs R2 | +2.01 | 0.92 | 3.09 | 0.0009 |
| ShallowConvNet-MI-BMInet: R4 vs R2va | +0.53 | -0.63 | 1.65 | 0.3074 |
| ShallowConvNet-MN-MI-BMInet: R4 vs R2 | -0.46 | -1.75 | 0.83 | 0.4088 |
| ShallowConvNet-MN - ShallowConvNet under R2 | +3.48 | 2.00 | 5.04 | 0.0005 |
| ShallowConvNet-MN - ShallowConvNet under R4 | +1.01 | 0.35 | 1.66 | 0.0078 |
| ShallowConvNet-MN - ShallowConvNet under R1 | -0.10 | -0.65 | 0.47 | 0.7005 |
| ShallowConvNet-MN - ShallowConvNet under R1nc | -0.20 | -0.90 | 0.49 | 0.5045 |
| ShallowConvNet-MN - ShallowConvNet under R3 | +4.39 | 2.58 | 6.23 | 0.0007 |
| ShallowConvNet-MN: R1nc - R1 | +3.88 | 2.82 | 4.93 | 0.0007 |
| ShallowConvNet-CSOANet-v2: R4 vs R3 | -8.09 | -12.35 | -3.78 | 0.0068 |
| ShallowConvNet-MN-CSOANet-v2: R4 vs R3 | -11.47 | -15.61 | -7.30 | 0.0006 |
| ShallowConvNet-MI-BMInet: R4 vs R3 | +3.09 | 0.78 | 5.30 | 0.0181 |
| ShallowConvNet-MN-MI-BMInet: R4 vs R3 | -0.30 | -1.89 | 1.31 | 0.6652 |
| gap EEGNet-CSOANet-v2: R2va vs R1nc | -0.48 | -2.39 | 1.47 | 0.6935 |

## S9.14 Corrected design, all exploratory contrasts and the CSOANet-v2 × R3 diagnosis (V1.15)

`analysis/revision_v19.py`, `analysis/figures_v115.py`; S4 row 23. No new training runs. F1, 106 subjects, seed-averaged float32 balanced accuracy.

**Designs.** The corrected design replaces R1 by R1nc (R1 without the crop) and ShallowConvNet by ShallowConvNet-MN (reference max-norm constraints); all other cells are the registered runs. The registered tests are applied unchanged. H1/H2: likelihood-ratio tests with crossed random effects for subject and training run (dataset × fold × architecture × recipe), best converged fit over four optimisers, ML. Single contrasts: wild cluster bootstrap (Webb weights, 9,999 draws, 10 dataset × fold clusters; WCR p, WCU bootstrap-t 95 % CI), seed fixed by the data so that an identical contrast always gives the same interval. H3: registered Bonferroni 99.79 % intervals with subjects independent. Own-recipe residual: per-subject double-centred residual of the own-recipe cell, wild cluster bootstrap.

| Design | Percentage scale, crossed | Logit scale, crossed | H2b | H2b, logit | H3 | Own-recipe residuals |
|---|---|---|---|---|---|---|
| Registered (R1–R4; ShallowConvNet) | H1 χ²(3) = 29.1, p < 0.0001; H2 χ²(9) = 95.3, p < 0.0001 | H1 χ²(3) = 31.9, p < 0.0001; H2 χ²(9) = 75.4, p < 0.0001 | +3.50 (1.38, 5.61), p = 0.0018 | +0.22 (0.11, 0.33), p = 0.0015 | A' (20/24; 0 sign reversals, 3 E↔better) | EEGNet -0.28 (-0.88, 0.31), p = 0.3062; MI-BMInet +2.60 (1.37, 3.85), p = 0.0005; CSOANet-v2 +3.55 (2.41, 4.67), p = 0.0002 |
| Corrected (R1nc, R2–R4; ShallowConvNet-MN) | H1 χ²(3) = 14.6, p = 0.0022; H2 χ²(9) = 99.5, p < 0.0001 | H1 χ²(3) = 11.1, p = 0.0113; H2 χ²(9) = 74.4, p < 0.0001 | -1.29 (-2.23, -0.32), p = 0.0152 | -0.04 (-0.12, 0.05), p = 0.3432 | B1 (18/24; 0 sign reversals, 0 E↔better) | EEGNet -1.15 (-1.63, -0.69), p = 0.0024; MI-BMInet +2.03 (0.91, 3.15), p = 0.0045; CSOANet-v2 +2.20 (1.15, 3.29), p = 0.0002 |
| Corrected without R3 | H1 χ²(2) = 1.1, p = 0.5787; H2 χ²(6) = 10.2, p = 0.1149 | H1 χ²(2) = 2.0, p = 0.3755; H2 χ²(6) = 8.2, p = 0.2229 | -1.29 (-2.23, -0.32), p = 0.0152 | -0.04 (-0.12, 0.05), p = 0.3432 | B1 (14/18; 0 sign reversals, 0 E↔better) | EEGNet -0.52 (-0.82, -0.22), p = 0.0067; CSOANet-v2 +0.01 (-0.43, 0.46), p = 0.9784 |

**CSOANet-v2 under R3 (training-log diagnosis).** Of 30 runs, 10 learned (training accuracy above 65 %): median training accuracy 73.8 %, median selected epoch 95, test accuracy -0.66 points against the same fold and seed under R4. The other 20 stayed near chance: median test accuracy 52.6 %, median training accuracy 53.9 %, median selected epoch 12; 11 of them were flagged. In 5 of 10 folds some seeds learned and others did not. R3 uses Adam at a learning rate of 10⁻². Not tested: a rerun at a lower learning rate.

**All exploratory contrasts** (percentage points unless marked logit; "gap: X minus Y" is the gap under X minus the gap under Y). Holm-adjusted p is given only for contrasts that belong to a multiplicity family (S9.16; main text Section 3.3), adjusted within that family; the other contrasts (crop variants, per-architecture R2va, gap contrasts other than R1nc − R1, and the registered H2b) are descriptive and reported with intervals and unadjusted p. V1.15–V1.18 adjusted over all 51 contrasts at once; that column is withdrawn. These values supersede the intervals of S9.8, S9.12 and S9.13, which came from bootstrap runs with different seeds and differ from them by up to 0.2 points. The recovery percentages given in S9.13 of V1.13 are withdrawn: R1ct and R1ns each differ from R1 in more than one respect and do not decompose the crop's harm additively.

| Contrast | Mean | 95 % lo | 95 % hi | p | Family | p (Holm, family) |
|---|---|---|---|---|---|---|
| R1nc-R1, EEGNet | +5.86 | 3.71 | 8.08 | 0.0005 | crop | 0.0020 |
| R1ct-R1, EEGNet | +3.28 | 2.27 | 4.30 | 0.0006 | — | — |
| R1ns-R1, EEGNet | +4.48 | 3.15 | 5.83 | 0.0007 | — | — |
| R1nc-R1ct, EEGNet | +2.58 | 0.66 | 4.47 | 0.0025 | — | — |
| R1nc-R1ns, EEGNet | +1.37 | 0.20 | 2.50 | 0.0182 | — | — |
| R2va-R2, EEGNet | +1.47 | -0.45 | 3.41 | 0.1339 | — | — |
| R1nc-R1, ShallowConvNet | +3.98 | 2.55 | 5.33 | 0.0001 | crop | 0.0005 |
| R1ct-R1, ShallowConvNet | +0.67 | -0.01 | 1.35 | 0.0494 | — | — |
| R1ns-R1, ShallowConvNet | +1.47 | 0.94 | 2.00 | 0.0005 | — | — |
| R1nc-R1ct, ShallowConvNet | +3.31 | 1.67 | 4.91 | 0.0007 | — | — |
| R1nc-R1ns, ShallowConvNet | +2.51 | 1.25 | 3.72 | 0.0003 | — | — |
| R2va-R2, ShallowConvNet | +2.57 | 0.72 | 4.38 | 0.0076 | — | — |
| R1nc-R1, MI-BMInet | +3.74 | 2.01 | 5.45 | 0.0007 | crop | 0.0021 |
| R1ct-R1, MI-BMInet | +1.61 | 0.37 | 2.86 | 0.0205 | — | — |
| R1ns-R1, MI-BMInet | +2.26 | 1.16 | 3.35 | 0.0015 | — | — |
| R1nc-R1ct, MI-BMInet | +2.13 | 0.54 | 3.75 | 0.0151 | — | — |
| R1nc-R1ns, MI-BMInet | +1.48 | 0.11 | 2.88 | 0.0378 | — | — |
| R2va-R2, MI-BMInet | +1.09 | -0.10 | 2.33 | 0.0911 | — | — |
| R1nc-R1, CSOANet-v2 | +1.07 | -0.06 | 2.18 | 0.0620 | crop | 0.0620 |
| R1ct-R1, CSOANet-v2 | +1.05 | 0.02 | 2.06 | 0.0457 | — | — |
| R1ns-R1, CSOANet-v2 | +0.69 | -0.65 | 2.03 | 0.2910 | — | — |
| R1nc-R1ct, CSOANet-v2 | +0.03 | -0.46 | 0.52 | 0.9206 | — | — |
| R1nc-R1ns, CSOANet-v2 | +0.39 | -0.18 | 0.96 | 0.1513 | — | — |
| R2va-R2, CSOANet-v2 | +0.66 | -0.25 | 1.57 | 0.1301 | — | — |
| R2va-R2, mean of four | +1.45 | 0.27 | 2.60 | 0.0084 | R2 checkpoint | 0.0084 |
| EEGNet-CSOANet-v2 gap: R1nc minus R1 | +4.78 | 2.66 | 6.88 | 0.0011 | crop | 0.0022 |
| EEGNet-CSOANet-v2 gap: R1ct minus R1 | +2.23 | 0.58 | 3.85 | 0.0112 | — | — |
| EEGNet-CSOANet-v2 gap: R1nc minus R1ct | +2.55 | 0.77 | 4.33 | 0.0052 | — | — |
| EEGNet-CSOANet-v2 gap: R1ns minus R1 | +3.80 | 1.82 | 5.79 | 0.0007 | — | — |
| EEGNet-CSOANet-v2 gap: R2 minus R1 | +3.50 | 1.38 | 5.61 | 0.0018 | — | — |
| EEGNet-CSOANet-v2 gap: R4 minus R1 | +5.20 | 2.07 | 8.33 | 0.0026 | — | — |
| EEGNet-CSOANet-v2 gap: R2 minus R1nc | -1.29 | -2.23 | -0.32 | 0.0152 | — | — |
| EEGNet-CSOANet-v2 gap: R2va minus R1nc | -0.48 | -2.41 | 1.44 | 0.7049 | — | — |
| EEGNet-CSOANet-v2 gap: R1nc minus R1 (logit) | +0.26 | 0.12 | 0.39 | 0.0007 | — | — |
| MI-BMInet-EEGNet gap: R2 minus R1 | -2.44 | -3.79 | -1.15 | 0.0008 | — | — |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R2 | +3.30 | 2.05 | 4.53 | 0.0005 | — | — |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R3 | -8.09 | -12.43 | -3.89 | 0.0072 | — | — |
| ShallowConvNet-MN-CSOANet-v2 gap: R4 minus R2 | +0.82 | -0.66 | 2.32 | 0.2318 | — | — |
| ShallowConvNet-MN-CSOANet-v2 gap: R4 minus R3 | -11.47 | -15.70 | -7.28 | 0.0004 | — | — |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R2va | +1.38 | -0.11 | 2.89 | 0.0659 | — | — |
| ShallowConvNet-MI-BMInet gap: R4 minus R2 | +2.01 | 0.94 | 3.11 | 0.0007 | — | — |
| ShallowConvNet-MI-BMInet gap: R4 minus R3 | +3.09 | 0.85 | 5.37 | 0.0169 | — | — |
| ShallowConvNet-MN-MI-BMInet gap: R4 minus R2 | -0.46 | -1.72 | 0.76 | 0.4119 | — | — |
| ShallowConvNet-MN-MI-BMInet gap: R4 minus R3 | -0.30 | -1.88 | 1.30 | 0.6724 | — | — |
| ShallowConvNet-MI-BMInet gap: R4 minus R2va | +0.53 | -0.61 | 1.67 | 0.3093 | — | — |
| ShallowConvNet-MN - ShallowConvNet, R1 | -0.10 | -0.66 | 0.46 | 0.6978 | constraints | 1.0000 |
| ShallowConvNet-MN - ShallowConvNet, R1nc | -0.20 | -0.90 | 0.48 | 0.5107 | constraints | 1.0000 |
| ShallowConvNet-MN - ShallowConvNet, R2 | +3.48 | 1.95 | 5.01 | 0.0005 | constraints | 0.0020 |
| ShallowConvNet-MN - ShallowConvNet, R3 | +4.39 | 2.58 | 6.26 | 0.0003 | constraints | 0.0015 |
| ShallowConvNet-MN - ShallowConvNet, R4 | +1.01 | 0.34 | 1.64 | 0.0072 | constraints | 0.0216 |
| R1nc-R1, ShallowConvNet-MN | +3.88 | 2.82 | 4.94 | 0.0003 | — | — |

**Checks moved from the main text of V1.14.** (i) Fold-1 test subjects (not used by the search regression): crop effects 3.52 for EEGNet, 2.40 MI-BMInet, 4.63 ShallowConvNet, 1.33 CSOANet-v2; EEGNet − CSOANet-v2 gap change 2.19 (0.12, 4.26); two clusters only, so these intervals omit training-run variance (S9.9). (ii) Cho2017 half of the R1nc runs, analysed with a script fixed after the Lee2019-MI half had been inspected: gap change 3.71 (1.93, 5.48) (S9.10). (iii) The crop effect was about twice as large in Lee2019-MI as in Cho2017 (EEGNet 7.9 against 3.7; CSOANet-v2 2.1 against 0.0).

**Registered H3 intervals (former main-text Figure 4).**

![**Figure S1.** The 24 registered pairwise differences (first minus second architecture) with Bonferroni-adjusted 99.79 % CIs, by recipe; registered design.](docs/figures/fig4_h3_intervals_V0.3.png)

## S9.15 Clustered pairwise categories and remaining non-neutralities (V1.18)

`analysis/revision_v20.py`; S4 row 24. Categories use a random intercept per dataset × fold and t(9) critical values at the registered Bonferroni level (6 pairs × number of recipes). In the corrected design, "ShallowConvNet" denotes ShallowConvNet-MN and R1 denotes R1nc. Outcome labels follow Amendment 1 (B1 needs at least two thirds of intervals definitive and no definitive change).

**registered**: 13 of 24 definitive, 0 definitive changes, outcome intermediate.

| Pair, recipe | Mean | lo | hi | Category |
|---|---|---|---|---|
| EEGNet - ShallowConvNet, R1 | +0.75 | -4.68 | 6.18 | I |
| EEGNet - ShallowConvNet, R2 | +4.02 | 0.09 | 7.96 | A |
| EEGNet - ShallowConvNet, R3 | +4.91 | 0.28 | 9.54 | A |
| EEGNet - ShallowConvNet, R4 | +2.47 | -0.49 | 5.42 | I |
| EEGNet - MI-BMInet, R1 | -2.66 | -6.25 | 0.93 | I |
| EEGNet - MI-BMInet, R2 | -0.19 | -2.04 | 1.67 | I |
| EEGNet - MI-BMInet, R3 | -0.34 | -2.37 | 1.69 | I |
| EEGNet - MI-BMInet, R4 | +0.25 | -1.18 | 1.68 | E |
| EEGNet - CSOANet-v2, R1 | +1.41 | -3.97 | 6.80 | I |
| EEGNet - CSOANet-v2, R2 | +4.97 | 1.12 | 8.81 | A |
| EEGNet - CSOANet-v2, R3 | +17.18 | 5.84 | 28.52 | A |
| EEGNet - CSOANet-v2, R4 | +6.68 | 2.71 | 10.65 | A |
| ShallowConvNet - MI-BMInet, R1 | -3.41 | -7.06 | 0.23 | I |
| ShallowConvNet - MI-BMInet, R2 | -4.23 | -8.23 | -0.24 | B |
| ShallowConvNet - MI-BMInet, R3 | -5.26 | -10.20 | -0.32 | B |
| ShallowConvNet - MI-BMInet, R4 | -2.22 | -5.19 | 0.75 | I |
| ShallowConvNet - CSOANet-v2, R1 | +0.68 | -2.51 | 3.87 | I |
| ShallowConvNet - CSOANet-v2, R2 | +0.94 | -3.09 | 4.96 | I |
| ShallowConvNet - CSOANet-v2, R3 | +12.29 | 1.52 | 23.05 | A |
| ShallowConvNet - CSOANet-v2, R4 | +4.21 | -0.14 | 8.57 | I |
| MI-BMInet - CSOANet-v2, R1 | +4.09 | 0.95 | 7.23 | A |
| MI-BMInet - CSOANet-v2, R2 | +5.17 | 2.40 | 7.94 | A |
| MI-BMInet - CSOANet-v2, R3 | +17.54 | 6.42 | 28.66 | A |
| MI-BMInet - CSOANet-v2, R4 | +6.43 | 2.81 | 10.05 | A |

**corrected**: 14 of 24 definitive, 0 definitive changes, outcome intermediate.

| Pair, recipe | Mean | lo | hi | Category |
|---|---|---|---|---|
| EEGNet - ShallowConvNet, R1 | +2.85 | -1.20 | 6.89 | I |
| EEGNet - ShallowConvNet, R2 | +0.54 | -3.51 | 4.58 | I |
| EEGNet - ShallowConvNet, R3 | +0.56 | -2.72 | 3.84 | I |
| EEGNet - ShallowConvNet, R4 | +1.46 | -1.65 | 4.56 | I |
| EEGNet - MI-BMInet, R1 | -0.53 | -3.54 | 2.48 | I |
| EEGNet - MI-BMInet, R2 | -0.19 | -2.04 | 1.67 | I |
| EEGNet - MI-BMInet, R3 | -0.34 | -2.37 | 1.69 | I |
| EEGNet - MI-BMInet, R4 | +0.25 | -1.18 | 1.68 | E |
| EEGNet - CSOANet-v2, R1 | +6.23 | 1.60 | 10.87 | A |
| EEGNet - CSOANet-v2, R2 | +4.97 | 1.12 | 8.81 | A |
| EEGNet - CSOANet-v2, R3 | +17.18 | 5.84 | 28.52 | A |
| EEGNet - CSOANet-v2, R4 | +6.68 | 2.71 | 10.65 | A |
| ShallowConvNet - MI-BMInet, R1 | -3.37 | -6.53 | -0.21 | B |
| ShallowConvNet - MI-BMInet, R2 | -0.75 | -4.37 | 2.88 | I |
| ShallowConvNet - MI-BMInet, R3 | -0.91 | -4.15 | 2.33 | I |
| ShallowConvNet - MI-BMInet, R4 | -1.21 | -3.91 | 1.49 | I |
| ShallowConvNet - CSOANet-v2, R1 | +3.40 | 0.81 | 6.00 | A |
| ShallowConvNet - CSOANet-v2, R2 | +4.43 | 2.03 | 6.82 | A |
| ShallowConvNet - CSOANet-v2, R3 | +16.64 | 5.91 | 27.36 | A |
| ShallowConvNet - CSOANet-v2, R4 | +5.23 | 1.84 | 8.62 | A |
| MI-BMInet - CSOANet-v2, R1 | +6.76 | 2.78 | 10.74 | A |
| MI-BMInet - CSOANet-v2, R2 | +5.17 | 2.40 | 7.94 | A |
| MI-BMInet - CSOANet-v2, R3 | +17.54 | 6.42 | 28.66 | A |
| MI-BMInet - CSOANet-v2, R4 | +6.43 | 2.81 | 10.05 | A |

**corrected_noR3**: 12 of 18 definitive, 0 definitive changes, outcome B1.

| Pair, recipe | Mean | lo | hi | Category |
|---|---|---|---|---|
| EEGNet - ShallowConvNet, R1 | +2.85 | -1.02 | 6.71 | I |
| EEGNet - ShallowConvNet, R2 | +0.54 | -3.32 | 4.40 | I |
| EEGNet - ShallowConvNet, R4 | +1.46 | -1.51 | 4.42 | I |
| EEGNet - MI-BMInet, R1 | -0.53 | -3.40 | 2.35 | I |
| EEGNet - MI-BMInet, R2 | -0.19 | -1.96 | 1.59 | E |
| EEGNet - MI-BMInet, R4 | +0.25 | -1.12 | 1.61 | E |
| EEGNet - CSOANet-v2, R1 | +6.23 | 1.81 | 10.66 | A |
| EEGNet - CSOANet-v2, R2 | +4.97 | 1.29 | 8.64 | A |
| EEGNet - CSOANet-v2, R4 | +6.68 | 2.89 | 10.47 | A |
| ShallowConvNet - MI-BMInet, R1 | -3.37 | -6.39 | -0.35 | B |
| ShallowConvNet - MI-BMInet, R2 | -0.75 | -4.20 | 2.71 | I |
| ShallowConvNet - MI-BMInet, R4 | -1.21 | -3.79 | 1.37 | I |
| ShallowConvNet - CSOANet-v2, R1 | +3.40 | 0.92 | 5.88 | A |
| ShallowConvNet - CSOANet-v2, R2 | +4.43 | 2.14 | 6.71 | A |
| ShallowConvNet - CSOANet-v2, R4 | +5.23 | 1.99 | 8.47 | A |
| MI-BMInet - CSOANet-v2, R1 | +6.76 | 2.96 | 10.56 | A |
| MI-BMInet - CSOANet-v2, R2 | +5.17 | 2.53 | 7.81 | A |
| MI-BMInet - CSOANet-v2, R4 | +6.43 | 2.98 | 9.89 | A |

**Contrasts** (corrected design; wild cluster bootstrap, Webb weights, 9,999 draws, seeds fixed by the data; WCU 95 % CI, WCR p).

| Contrast | Mean | 95 % lo | 95 % hi | p | Family | p (Holm, family) |
|---|---|---|---|---|---|---|
| HB-type: ShallowConvNet-MN (R1nc - R4) minus mean of others | -1.81 | -3.19 | -0.50 | 0.0098 | remaining | 0.0098 |
| HC-type: CSOANet-v2 (R3 - R4) minus mean of others | -11.08 | -15.75 | -6.37 | 0.0021 | remaining | 0.0042 |
| R1nc - R4, EEGNet | -0.35 | -1.52 | 0.79 | 0.6614 | — | — |
| R1nc - R4, ShallowConvNet | -1.77 | -2.96 | -0.49 | 0.0056 | — | — |
| R1nc - R4, MI-BMInet | +0.40 | -0.80 | 1.54 | 0.4767 | — | — |
| R1nc - R4, CSOANet-v2 | +0.07 | -1.01 | 1.13 | 0.8828 | — | — |
| (ShallowConvNet-MN - EEGNet) under R1nc minus under R2 | -2.31 | -2.80 | -1.82 | < 0.0001 | — | — |
| (ShallowConvNet-MN - EEGNet) under R1nc minus under R4 | -1.42 | -2.83 | -0.00 | 0.0883 | — | — |
| (ShallowConvNet-MN - MI-BMInet) under R1nc minus under R2 | -2.63 | -3.82 | -1.45 | 0.0003 | — | — |
| (ShallowConvNet-MN - MI-BMInet) under R1nc minus under R4 | -2.17 | -3.82 | -0.48 | 0.0155 | — | — |

*The interval for (ShallowConvNet-MN − EEGNet) under R1nc minus under R2 is narrower than its subject-level counterpart (cluster-robust SE 0.22 against 0.47 with subjects independent); with ten clusters the cluster-robust SE is itself imprecise, and this interval should not be read as more precise than the others. The HB-type and HC-type contrasts form the "remaining" family; the other rows are descriptive.*

## S9.16 Multiplicity families (V1.19)

`analysis/families_v21.py` (reads rev19/revision_v19.json and rev20/revision_v20.json; no new estimation); S4 row 25. Exploratory contrasts are grouped by the question they answer, and Holm's adjustment is applied within each family. The families were defined in V1.19, after all contrasts were known; they replace the global adjustment over 51 contrasts used in V1.15–V1.18, under which the R2va mean effect had Holm p = 0.21 and the HB- and HC-type contrasts were not adjusted at all. Crop variants (R1ct, R1ns) and per-architecture R2va effects are descriptive. The registered H2b keeps its registered Holm family (H1, H2, H2b) and is not part of these.

| Family | Contrast | Mean | 95 % CI | p | p (Holm, family) |
|---|---|---|---|---|---|
| crop | R1nc-R1, EEGNet | +5.86 | (3.71, 8.08) | 0.0005 | 0.0020 |
| crop | R1nc-R1, ShallowConvNet | +3.98 | (2.55, 5.33) | 0.0001 | 0.0005 |
| crop | R1nc-R1, MI-BMInet | +3.74 | (2.01, 5.45) | 0.0007 | 0.0021 |
| crop | R1nc-R1, CSOANet-v2 | +1.07 | (-0.06, 2.18) | 0.0620 | 0.0620 |
| crop | EEGNet-CSOANet-v2 gap: R1nc minus R1 | +4.78 | (2.66, 6.88) | 0.0011 | 0.0022 |
| constraints | ShallowConvNet-MN - ShallowConvNet, R1 | -0.10 | (-0.66, 0.46) | 0.6978 | 1.0000 |
| constraints | ShallowConvNet-MN - ShallowConvNet, R1nc | -0.20 | (-0.90, 0.48) | 0.5107 | 1.0000 |
| constraints | ShallowConvNet-MN - ShallowConvNet, R2 | +3.48 | (1.95, 5.01) | 0.0005 | 0.0020 |
| constraints | ShallowConvNet-MN - ShallowConvNet, R3 | +4.39 | (2.58, 6.26) | 0.0003 | 0.0015 |
| constraints | ShallowConvNet-MN - ShallowConvNet, R4 | +1.01 | (0.34, 1.64) | 0.0072 | 0.0216 |
| remaining | HB-type: ShallowConvNet-MN (R1nc - R4) minus mean of others | -1.81 | (-3.19, -0.50) | 0.0098 | 0.0098 |
| remaining | HC-type: CSOANet-v2 (R3 - R4) minus mean of others | -11.08 | (-15.75, -6.37) | 0.0021 | 0.0042 |
| R2 checkpoint | R2va-R2, mean of four | +1.45 | (0.27, 2.60) | 0.0084 | 0.0084 |

## S9.17 Diagnostic runs (V1.22)

`analysis/followup_v19.py` (reads `results/bn_reestimate`, `results/physionet_r1nc`, `results/diag_r3`, `results/diag_shallow_fp32` and the registered F1 runs; output `docs/followup_v19/followup_v19_V1.0.json`); runs by `tools/run_followup_v19.ps1` (S4 rows 26–27), after the independent test. Post hoc and descriptive; intervals are t intervals with the stated clusters.

**ShallowConvNet under R3 in full precision (Lee2019-MI, 15 runs).**

| Precision | Runs | Non-finite after retry | Epochs run | Training acc. (%) | Test acc. (%) |
|---|---:|---:|---|---:|---:|
| mixed (registered) | 15 | 15 | 12–26 | 79.0 | 73.5 |
| full | 15 | 0 | 100–100 | 86.2 | 76.9 |

Run-level test difference, full minus mixed: +3.34 (1.50, 5.18) (5 fold clusters). Median of the largest gradient norm per run in full precision: 52.7. The logarithm's input is clamped at 10⁻⁶ in both (`train/shallow.py`).

**CSOANet-v2 under R3: one change at a time, and the unchanged rerun (15 runs per row and dataset).** *Never > 55 %*: validation accuracy never exceeded 55 %; *flat at ln 2*: training loss within 0.02 of ln 2 over the last 10 epochs and never > 55 % validation accuracy; *max grad*: median over runs of the largest gradient norm.

| Dataset | Variant | Test ≤ 55 % | Flagged | Test acc. (%) | Training acc. (%) | Never > 55 % | Flat at ln 2 | Max grad |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lee2019-MI | R3, registered | 10 | 9 | 57.5 | 59.5 | — | — | — |
| Lee2019-MI | R4, registered | 0 | 0 | 71.6 | 78.8 | — | — | — |
| Lee2019-MI | R3, rerun | 12 | 11 | 54.5 | 56.1 | 12 | 12 | 0.84 |
| Lee2019-MI | learning rate 3e-3 | 0 | 0 | 69.5 | 74.9 | 0 | 0 | 26.7 |
| Lee2019-MI | 5-epoch warm-up | 0 | 0 | 65.8 | 68.8 | 0 | 0 | 6.96 |
| Lee2019-MI | batch 64 | 0 | 0 | 70.1 | 76.4 | 0 | 0 | 9.64 |
| Lee2019-MI | max-norm 1.0 | 0 | 0 | 69.0 | 73.0 | 0 | 0 | 7.74 |
| Cho2017 | R3, registered | 4 | 2 | 61.0 | 62.2 | — | — | — |
| Cho2017 | R4, registered | 0 | 0 | 68.5 | 74.5 | — | — | — |
| Cho2017 | R3, rerun | 6 | 3 | 60.5 | 61.4 | 5 | 2 | 14.9 |
| Cho2017 | learning rate 3e-3 | 3 | 0 | 65.4 | 69.3 | 0 | 0 | 22.19 |
| Cho2017 | 5-epoch warm-up | 3 | 1 | 60.6 | 61.0 | 2 | 0 | 16.82 |
| Cho2017 | batch 64 | 3 | 0 | 61.4 | 64.8 | 1 | 0 | 7.17 |
| Cho2017 | max-norm 1.0 | 1 | 0 | 64.4 | 68.2 | 0 | 0 | 6.74 |

Rerun against registered runs with the same seeds (test ≤ 55 %): Lee2019-MI both 10, registered only 0, rerun only 2, neither 3; Cho2017 4, 0, 2, 9.

**Batch-normalisation re-estimation (510 retained models; no training).** bnre − orig, subjects averaged over seeds, 10 dataset × fold clusters. *orig − logged*: largest absolute difference between our re-scoring and the logged ONNX float32 score.

| Group | Architecture | Recipe | orig (%) | bnre (%) | bnre − orig (95 % CI) | orig − logged |
|---|---|---|---:|---:|---|---:|
| augmented, no crop | ShallowConvNet-MN | R1nc | 73.60 | 73.89 | +0.29 (0.01, 0.57) | 0.50 |
| crop-trained | CSOANet-v2 | R1ct | 70.17 | 69.92 | -0.25 (-1.08, 0.57) | 0.00 |
| crop-trained | CSOANet-v2 | R1ns | 69.81 | 69.37 | -0.44 (-1.39, 0.51) | 0.00 |
| crop-trained | EEGNet | R1ct | 73.89 | 73.83 | -0.06 (-0.28, 0.15) | 0.00 |
| crop-trained | EEGNet | R1ns | 75.10 | 75.08 | -0.02 (-0.35, 0.30) | 0.00 |
| crop-trained | MI-BMInet | R1ct | 74.85 | 75.21 | +0.36 (-0.13, 0.85) | 0.00 |
| crop-trained | MI-BMInet | R1ns | 75.50 | 75.67 | +0.17 (-0.35, 0.69) | 0.00 |
| crop-trained | ShallowConvNet | R1ct | 70.50 | 70.65 | +0.15 (-0.32, 0.61) | 0.50 |
| crop-trained | ShallowConvNet | R1ns | 71.30 | 71.63 | +0.33 (-0.27, 0.93) | 0.50 |
| crop-trained | ShallowConvNet-MN | R1 | 69.73 | 70.22 | +0.50 (0.03, 0.96) | 0.50 |
| not augmented | CSOANet-v2 | R2va | 71.57 | 71.33 | -0.24 (-1.28, 0.79) | 0.00 |
| not augmented | EEGNet | R2va | 77.37 | 77.26 | -0.11 (-0.27, 0.05) | 0.00 |
| not augmented | MI-BMInet | R2va | 77.18 | 77.19 | +0.01 (-0.25, 0.28) | 0.00 |
| not augmented | ShallowConvNet | R2va | 74.44 | 74.40 | -0.04 (-0.21, 0.14) | 0.50 |
| not augmented | ShallowConvNet-MN | R2 | 75.35 | 75.16 | -0.19 (-0.56, 0.18) | 0.50 |
| not augmented | ShallowConvNet-MN | R3 | 75.99 | 75.92 | -0.07 (-0.24, 0.10) | 0.50 |
| not augmented | ShallowConvNet-MN | R4 | 75.37 | 75.31 | -0.07 (-0.25, 0.12) | 0.50 |

**PhysioNet-MI, R1 and R1nc (seeds 0 and 1, 80 runs, none flagged).** Subjects averaged over seeds; 5 fold clusters (t4).

| Architecture | R1 (%) | R1nc (%) | R1nc − R1 (95 % CI) |
|---|---:|---:|---|
| EEGNet | 77.67 | 81.35 | +3.68 (1.82, 5.54) |
| ShallowConvNet-MN | 79.07 | 81.36 | +2.29 (1.52, 3.06) |
| MI-BMInet | 79.61 | 82.05 | +2.44 (-0.35, 5.24) |
| CSOANet-v2 | 76.79 | 79.27 | +2.48 (-1.39, 6.35) |

EEGNet − CSOANet-v2 gap, R1nc minus R1: +1.20 (-3.68, 6.08).


## S9.18 Mechanism of the crop: head swap, window start, occlusion and auxiliary channels (V1.24–V1.33)

Post hoc (S4 rows 29–31; `analysis/review6_v33.py`). Cross-subject, registered folds and seeds; Dreyer2023 with the 10 folds of split 0 and seed 0. Intervals: wild cluster bootstrap by test inversion, dataset × fold clusters. EEGNet-GAP is EEGNet with a global-average head; CSOANet-v2-flat is CSOANet-v2 with a flatten-and-dense head (`train/headswap.py`). None of the runs was flagged.

**Table S9.18a.** Lee2019-MI and Cho2017 (106 subjects): accuracy and cost of the crop (R1nc − R1) by window start.

| Window start | Model | R1 (%) | R1nc (%) | Crop cost, points (95 % CI) |
|---|---|---:|---:|---|
| 0 s | EEGNet | 70.6 | 76.5 | +5.86 (3.64, 8.08) |
| 0 s | EEGNet-GAP | 69.4 | 71.3 | +1.90 (1.10, 2.65) |
| 0 s | CSOANet-v2-flat | 71.8 | 75.7 | +3.83 (2.34, 5.32) |
| 0 s | CSOANet-v2 | 69.1 | 70.2 | +1.07 (-0.05, 2.25) |
| 0.5 s | EEGNet | 70.5 | 73.0 | +2.46 (1.25, 3.76) |
| 0.5 s | EEGNet-GAP | 70.2 | 71.0 | +0.87 (0.17, 1.57) |
| 0.5 s | CSOANet-v2-flat | 69.9 | 71.8 | +1.91 (0.88, 2.90) |
| 0.5 s | CSOANet-v2 | 69.2 | 69.7 | +0.46 (-0.42, 1.34) |
| 1 s | EEGNet | 68.9 | 69.1 | +0.16 (-0.62, 1.06) |
| 1 s | EEGNet-GAP | 68.0 | 68.4 | +0.44 (-0.31, 1.08) |
| 1 s | CSOANet-v2-flat | 66.9 | 68.2 | +1.24 (0.53, 1.86) |
| 1 s | CSOANet-v2 | 66.9 | 66.9 | -0.02 (-0.60, 0.51) |

**Table S9.18b.** Lee2019-MI and Cho2017: differences between crop costs (points).

| Contrast of crop costs | 0 s | 0.5 s | 1 s |
|---|---|---|---|
| gap effect: EEGNet - CSOANet-v2 | +4.78 (2.75, 7.01) | +2.00 (0.97, 3.06) | +0.18 (-0.91, 1.35) |
| swap: EEGNet-GAP - EEGNet | -3.95 (-5.91, -2.16) | -1.60 (-3.04, -0.16) | +0.28 (-1.07, 1.33) |
| swap: CSOANet-v2-flat - CSOANet-v2 | +2.76 (1.93, 3.57) | +1.45 (0.24, 2.64) | +1.26 (0.73, 1.83) |
| same head (GAP): EEGNet-GAP - CSOANet-v2 | +0.83 (-0.36, 2.03) | +0.40 (-0.60, 1.41) | +0.46 (-0.64, 1.56) |
| same head (flat): EEGNet - CSOANet-v2-flat | +2.02 (0.36, 3.83) | +0.55 (-0.57, 1.71) | -1.08 (-2.06, -0.13) |

**Table S9.18c.** The same on the logit scale.

| Contrast of crop costs | 0 s | 0.5 s | 1 s |
|---|---|---|---|
| gap effect: EEGNet - CSOANet-v2 | +0.26 (0.13, 0.39) | +0.10 (0.03, 0.16) | +0.02 (-0.05, 0.09) |
| swap: EEGNet-GAP - EEGNet | -0.24 (-0.36, -0.12) | -0.08 (-0.17, 0.01) | +0.02 (-0.05, 0.07) |
| swap: CSOANet-v2-flat - CSOANet-v2 | +0.15 (0.08, 0.23) | +0.07 (-0.00, 0.13) | +0.08 (0.04, 0.12) |

**Table S9.18d.** Dreyer2023 (86 subjects): accuracy and cost of the crop by window start (swapped heads: full window only).

| Window start | Model | R1 (%) | R1nc (%) | Crop cost, points (95 % CI) |
|---|---|---:|---:|---|
| 0 s | EEGNet | 70.4 | 85.6 | +15.23 (13.35, 17.19) |
| 0 s | EEGNet-GAP | 68.0 | 74.0 | +6.00 (4.39, 7.60) |
| 0 s | CSOANet-v2-flat | 71.1 | 85.2 | +14.13 (12.43, 15.84) |
| 0 s | CSOANet-v2 | 67.8 | 72.2 | +4.37 (2.12, 6.52) |
| 0.5 s | EEGNet | 69.4 | 73.0 | +3.60 (2.11, 5.05) |
| 0.5 s | CSOANet-v2 | 67.7 | 68.9 | +1.28 (0.29, 2.35) |
| 1 s | EEGNet | 66.9 | 69.3 | +2.33 (1.26, 3.49) |
| 1 s | CSOANet-v2 | 66.2 | 66.0 | -0.20 (-1.84, 1.34) |

**Table S9.18e.** Dreyer2023: differences between crop costs (points; logit scale for the first three in the full window: +0.86 (0.73, 1.02), -0.76 (-0.91, -0.61), +0.83 (0.70, 0.97)).

| Contrast of crop costs | 0 s | 0.5 s | 1 s |
|---|---|---|---|
| gap effect: EEGNet - CSOANet-v2 | +10.86 (7.53, 14.65) | +2.32 (0.22, 4.24) | +2.53 (1.13, 3.98) |
| swap: EEGNet-GAP - EEGNet | -9.24 (-12.01, -6.78) | — | — |
| swap: CSOANet-v2-flat - CSOANet-v2 | +9.76 (6.24, 13.39) | — | — |
| same head (GAP): EEGNet-GAP - CSOANet-v2 | +1.63 (-0.66, 3.83) | — | — |
| same head (flat): EEGNet - CSOANet-v2-flat | +1.10 (-0.08, 2.35) | — | — |

**Change with the window start (points).**

| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |
|---|---|---|
| cost at 0.5 s minus cost at 0 | EEGNet | -3.39 (-5.20, -1.42) | -11.63 (-13.20, -9.94) |
| R1nc accuracy at 0.5 s minus at 0 | EEGNet | -3.48 (-5.83, -0.81) | -12.61 (-14.25, -10.97) |
| cost at 1 s minus cost at 0 | EEGNet | -5.69 (-8.16, -3.21) | -12.90 (-14.78, -10.94) |
| R1nc accuracy at 1 s minus at 0 | EEGNet | -7.41 (-10.87, -3.92) | -16.35 (-18.41, -14.38) |
| cost at 0.5 s minus cost at 0 | CSOANet-v2 | -0.61 (-1.82, 0.64) | -3.09 (-5.53, -0.71) |
| R1nc accuracy at 0.5 s minus at 0 | CSOANet-v2 | -0.50 (-1.65, 0.73) | -3.28 (-5.31, -1.31) |
| cost at 1 s minus cost at 0 | CSOANet-v2 | -1.09 (-2.35, 0.18) | -4.57 (-7.55, -1.51) |
| R1nc accuracy at 1 s minus at 0 | CSOANet-v2 | -3.28 (-4.87, -1.72) | -6.20 (-8.67, -3.74) |
| cost at 0.5 s minus cost at 0 | EEGNet-GAP | -1.04 (-2.36, 0.38) | — |
| R1nc accuracy at 0.5 s minus at 0 | EEGNet-GAP | -0.29 (-1.69, 1.07) | — |
| cost at 1 s minus cost at 0 | EEGNet-GAP | -1.47 (-2.75, -0.27) | — |
| R1nc accuracy at 1 s minus at 0 | EEGNet-GAP | -2.95 (-4.15, -1.77) | — |
| cost at 0.5 s minus cost at 0 | CSOANet-v2-flat | -1.93 (-4.23, 0.43) | — |
| R1nc accuracy at 0.5 s minus at 0 | CSOANet-v2-flat | -3.87 (-6.97, -0.73) | — |
| cost at 1 s minus cost at 0 | CSOANet-v2-flat | -2.59 (-4.25, -0.91) | — |
| R1nc accuracy at 1 s minus at 0 | CSOANet-v2-flat | -7.52 (-10.33, -4.61) | — |

**Table S9.18f.** Dreyer2023: balanced accuracy (%, 95 % CI with folds as clusters) of a shrinkage linear discriminant trained across subjects on binned amplitudes and log-variance of single 0.5-s segments (`train/eog_dreyer.py`). EOG and EMG channels were epoched with the study's preprocessing, without re-referencing; pairwise differences of channels were added as features.

| Window | EEG (27 ch.) | EOG (3 ch.) | EMG (2 ch.) |
|---|---|---|---|
| 0-0.5 s | 63.1 (60.9, 65.3) | 52.6 (48.9, 56.0) | 49.1 (48.3, 50.0) |
| 0.5-1 s | 58.4 (57.1, 59.7) | 51.1 (50.0, 52.3) | 50.2 (49.5, 50.9) |
| 1-1.5 s | 58.1 (56.6, 59.6) | 50.5 (50.1, 50.9) | 49.6 (48.7, 50.4) |
| 1.5-2 s | 58.3 (56.6, 60.2) | 50.8 (49.9, 51.6) | 50.6 (50.1, 51.0) |
| 2-2.5 s | 56.8 (55.4, 58.6) | 50.0 (49.3, 50.7) | 49.7 (49.1, 50.3) |
| 2.5-3 s | 55.5 (53.7, 57.3) | 50.1 (48.9, 51.4) | 50.9 (50.4, 51.3) |
| 3-3.5 s | 56.5 (54.6, 58.3) | 51.2 (50.5, 51.8) | 49.7 (48.8, 50.7) |
| 3.5-4 s | 55.8 (53.9, 57.8) | 50.2 (49.4, 51.0) | 50.9 (50.2, 51.5) |
| 4-4.5 s | 55.7 (54.2, 57.6) | 50.7 (49.7, 51.6) | 50.3 (49.4, 51.0) |
| 4.5-5 s | 56.0 (54.3, 57.8) | 50.8 (49.5, 52.1) | 50.8 (50.2, 51.5) |
| whole window | 68.1 (66.0, 70.5) | 52.3 (50.3, 54.2) | 49.9 (49.0, 50.7) |
| from 0.5 s | 63.4 (61.5, 65.7) | 51.3 (50.0, 52.6) | 50.1 (49.5, 50.8) |
| from 1 s | 62.3 (60.4, 64.7) | 51.0 (50.2, 51.9) | 50.3 (49.8, 50.8) |

Occlusion of 0.5-s segments and of scalp regions is reported in S9.25, for models trained under R1nc in every dataset (main-text Figure 5a). The first occlusion (`results/occlusion/occlusion_long.csv`; models trained under R4 in Dreyer2023, R2va and R4 in Lee2019-MI and Cho2017, R1nc in PhysioNet-MI) is superseded: its values for Lee2019-MI and Cho2017 were computed on a wrong split (S4 row 34).

## S9.19 Four versions of the cross-subject design (V1.24)

Post hoc (`analysis/revision_v34.py`). H1 and H2 with crossed subject and training-run effects (likelihood-ratio χ², best converged fit over four optimisers), the H2b contrast and its logit version.

| Design | H1 χ² (df), pct | H2 χ² (df), pct; p | H2 χ², logit; p | H2b, points | H2b, logit |
|---|---|---|---|---|---|
| R1 / unconstrained (registered) | with R3 | 29.1 (3) | 95.3 (9); 0.0000 | 75.4; 0.0000 | +3.50 (1.45, 5.63) | +0.22 (0.11, 0.33) |
| R1 / unconstrained (registered) | without R3 | 50.4 (2) | 21.0 (6); 0.0018 | 15.5; 0.0165 | +3.50 (1.45, 5.63) | +0.22 (0.11, 0.33) |
| R1 / max-norm | with R3 | 30.7 (3) | 109.0 (9); 0.0000 | 84.5; 0.0000 | +3.50 (1.45, 5.63) | +0.22 (0.11, 0.33) |
| R1 / max-norm | without R3 | 65.1 (2) | 23.5 (6); 0.0006 | 18.1; 0.0060 | +3.50 (1.45, 5.63) | +0.22 (0.11, 0.33) |
| R1nc / unconstrained | with R3 | 25.1 (3) | 82.7 (9); 0.0000 | 61.8; 0.0000 | -1.29 (-2.23, -0.34) | -0.04 (-0.11, 0.05) |
| R1nc / unconstrained | without R3 | 4.3 (2) | 9.9 (6); 0.1309 | 4.9; 0.5563 | -1.29 (-2.23, -0.34) | -0.04 (-0.11, 0.05) |
| R1nc / max-norm (corrected) | with R3 | 14.6 (3) | 99.5 (9); 0.0000 | 74.4; 0.0000 | -1.29 (-2.23, -0.34) | -0.04 (-0.11, 0.05) |
| R1nc / max-norm (corrected) | without R3 | 1.1 (2) | 10.2 (6); 0.1149 | 8.2; 0.2229 | -1.29 (-2.23, -0.34) | -0.04 (-0.11, 0.05) |

Own-recipe residuals (points): R1 / unconstrained (registered) | with R3: EEGNet -0.28 (-0.84, 0.33), MI-BMInet +2.60 (1.36, 3.83), CSOANet-v2 +3.55 (2.44, 4.68); R1 / unconstrained (registered) | without R3: EEGNet +0.72 (0.28, 1.15), CSOANet-v2 +1.32 (0.67, 1.98); R1 / max-norm | with R3: EEGNet -0.60 (-0.99, -0.13), MI-BMInet +2.05 (0.87, 3.13), CSOANet-v2 +4.13 (3.03, 5.25); R1 / max-norm | without R3: EEGNet +0.22 (-0.10, 0.55), CSOANet-v2 +1.71 (0.97, 2.47); R1nc / unconstrained | with R3: EEGNet -0.83 (-1.39, -0.25), MI-BMInet +2.58 (1.32, 3.85), CSOANet-v2 +1.61 (0.55, 2.69); R1nc / unconstrained | without R3: EEGNet -0.01 (-0.39, 0.35), CSOANet-v2 -0.40 (-0.91, 0.16); R1nc / max-norm (corrected) | with R3: EEGNet -1.15 (-1.61, -0.65), MI-BMInet +2.03 (0.90, 3.13), CSOANet-v2 +2.20 (1.15, 3.26); R1nc / max-norm (corrected) | without R3: EEGNet -0.52 (-0.81, -0.23), CSOANet-v2 +0.01 (-0.44, 0.47).

## S9.20 R5, the recipe published with EEG Conformer (V1.29)

Post hoc (`train/indep_recipe.py`, `analysis/review5_v29.py`). 120 runs, none failed (lowest test accuracy of a run 60.5 %). The 2,000 epochs of the published recipe were shortened to 100; the weights of the last epoch are kept.

| Architecture | R1nc | R2 | R3 | R4 | R5 | R5 − R4 (95 % CI) | (R5 − R4) minus mean of others |
|---|---:|---:|---:|---:|---:|---|---|
| EEGNet | 76.5 | 75.9 | 76.6 | 76.8 | 75.6 | -1.24 (-2.69, 0.07) | -1.06 (-2.81, 0.40) |
| ShallowConvNet-MN | 73.6 | 75.3 | 76.0 | 75.4 | 75.3 | -0.10 (-1.12, 0.95) | +0.46 (-0.85, 1.80) |
| MI-BMInet | 77.0 | 76.1 | 76.9 | 76.6 | 76.1 | -0.49 (-1.51, 0.56) | -0.06 (-0.65, 0.51) |
| CSOANet-v2 | 70.2 | 70.9 | 59.3 | 70.1 | 70.2 | +0.05 (-1.12, 1.22) | +0.66 (-0.34, 1.64) |

R5 by dataset (%): Cho2017: EEGNet 71.7, ShallowConvNet-MN 71.5, MI-BMInet 73.0, CSOANet-v2 68.6; Lee2019_MI: EEGNet 79.3, ShallowConvNet-MN 78.9, MI-BMInet 79.1, CSOANet-v2 71.7.

| Pair under R5 | Mean | 99.79 % CI, subjects | Category | 99.79 % CI, clusters t(9) | Category |
|---|---:|---|---|---|---|
| EEGNet - ShallowConvNet-MN | +0.31 | -1.56, 2.19 | I | -3.46, 4.17 | I |
| EEGNet - MI-BMInet | -0.50 | -2.06, 1.05 | I | -3.67, 2.71 | I |
| EEGNet - CSOANet-v2 | +5.41 | 3.25, 7.56 | A | 1.12, 9.72 | A |
| ShallowConvNet-MN - MI-BMInet | -0.82 | -2.04, 0.41 | I | -3.00, 1.34 | I |
| ShallowConvNet-MN - CSOANet-v2 | +5.09 | 3.21, 6.97 | A | 1.81, 8.32 | A |
| MI-BMInet - CSOANet-v2 | +5.91 | 4.36, 7.46 | A | 3.03, 8.77 | A |

EEGNet − CSOANet-v2 gap: R1nc: +6.28 (3.84, 8.37); R2: +4.99 (3.12, 6.58); R4: +6.70 (4.57, 8.87); R5: +5.41 (3.01, 7.49); R5 minus R1nc: -0.87 (-2.96, 1.31); R5 minus R2: +0.42 (-1.88, 2.37); R5 minus R4: -1.29 (-3.13, 0.49).

## S9.21 Full-precision checks (V1.29, V1.33)

Post hoc; Lee2019-MI, registered folds and seeds, no mixed precision; t(4) intervals over the five folds.

| Cell | Mixed precision (%) | Full precision (%) | Difference (t(4) 95 % CI) |
|---|---:|---:|---|
| EEGNet, R4 | 80.33 | 80.18 | -0.15 (-0.90, 0.60) |
| ShallowConvNet-MN, R4 | 78.50 | 78.36 | -0.13 (-1.44, 1.16) |
| MI-BMInet, R4 | 79.67 | 80.11 | +0.44 (-0.54, 1.43) |
| CSOANet-v2, R4 | 71.63 | 72.06 | +0.43 (-1.33, 2.18) |
| EEGNet, R1 | 72.16 | 72.62 | +0.46 (-0.86, 1.81) |
| EEGNet, R1nc | 80.08 | 79.59 | -0.49 (-1.23, 0.25) |
| CSOANet-v2, R1 | 69.45 | 70.75 | +1.30 (-0.41, 2.97) |
| CSOANet-v2, R1nc | 71.55 | 72.31 | +0.75 (-0.77, 2.27) |

| Contrast | Mixed precision | Full precision | Difference |
|---|---|---|---|
| cost EEGNet | +7.92 (4.29, 11.63) | +6.97 (3.68, 10.31) | -0.95 (-2.08, 0.18) |
| cost CSOANet-v2 | +2.10 (0.01, 4.17) | +1.56 (0.32, 2.79) | -0.55 (-2.58, 1.51) |
| gap effect | +5.82 (1.02, 10.76) | +5.42 (1.62, 9.27) | -0.40 (-3.43, 2.58) |

Under R4, EEGNet's lead over CSOANet-v2 was 8.12 points in full precision and 8.70 with mixed precision; single runs differed by up to 3.9 points between precisions.

**CSOANet-v2 under R3, run by run (test balanced accuracy, %; a run failed if ≤ 55).** Failed runs: registered 10 of 15, repetition with mixed precision 12, full precision 9; same outcome as the registered run in 13 (repetition) and 8 (full precision) of 15.

| Fold | Seed | Registered | Repetition | Full precision |
|---:|---:|---:|---:|---:|
| 0 | 0 | 75.7 | 50.0 | 50.0 |
| 0 | 1 | 52.8 | 52.8 | 74.9 |
| 0 | 2 | 50.0 | 50.0 | 61.0 |
| 1 | 0 | 51.3 | 50.0 | 50.6 |
| 1 | 1 | 50.0 | 50.0 | 52.1 |
| 1 | 2 | 70.1 | 70.1 | 53.5 |
| 2 | 0 | 50.0 | 50.0 | 51.0 |
| 2 | 1 | 68.1 | 68.1 | 70.0 |
| 2 | 2 | 50.2 | 50.2 | 66.9 |
| 3 | 0 | 50.0 | 50.2 | 50.1 |
| 3 | 1 | 52.5 | 52.5 | 51.5 |
| 3 | 2 | 51.6 | 51.6 | 70.2 |
| 4 | 0 | 71.8 | 53.7 | 69.0 |
| 4 | 1 | 52.8 | 52.8 | 51.6 |
| 4 | 2 | 65.8 | 65.8 | 50.0 |

## S9.22 All exploratory contrasts with test-inversion intervals (V1.24)

Cross-subject, 106 subjects, wild cluster bootstrap over 10 dataset × fold clusters (Webb weights, 9,999 draws); p from the restricted bootstrap and the interval by inverting that test (`analysis/revision_v34.py`). Families for Holm's adjustment are those of S9.16.

| Contrast | Estimate | 95 % CI (test inversion) | p |
|---|---:|---|---:|
| R1nc-R1 | EEGNet | +5.86 | 3.64, 8.08 | 0.0005 |
| R1ct-R1 | EEGNet | +3.28 | 2.29, 4.32 | 0.0006 |
| R1ns-R1 | EEGNet | +4.48 | 3.15, 5.87 | 0.0007 |
| R1nc-R1ct | EEGNet | +2.58 | 0.58, 4.47 | 0.0025 |
| R1nc-R1ns | EEGNet | +1.37 | 0.19, 2.51 | 0.0182 |
| R2va-R2 | EEGNet | +1.47 | -0.40, 3.71 | 0.1339 |
| R1nc-R1 | ShallowConvNet | +3.98 | 2.56, 5.36 | 0.0001 |
| R1ct-R1 | ShallowConvNet | +0.67 | 0.00, 1.36 | 0.0494 |
| R1ns-R1 | ShallowConvNet | +1.47 | 0.97, 2.03 | 0.0005 |
| R1nc-R1ct | ShallowConvNet | +3.31 | 1.65, 4.95 | 0.0007 |
| R1nc-R1ns | ShallowConvNet | +2.51 | 1.27, 3.74 | 0.0003 |
| R2va-R2 | ShallowConvNet | +2.57 | 0.58, 4.39 | 0.0076 |
| R1nc-R1 | MI-BMInet | +3.74 | 2.02, 5.45 | 0.0007 |
| R1ct-R1 | MI-BMInet | +1.61 | 0.43, 2.84 | 0.0205 |
| R1ns-R1 | MI-BMInet | +2.26 | 1.20, 3.39 | 0.0015 |
| R1nc-R1ct | MI-BMInet | +2.13 | 0.52, 3.68 | 0.0151 |
| R1nc-R1ns | MI-BMInet | +1.48 | 0.10, 2.85 | 0.0378 |
| R2va-R2 | MI-BMInet | +1.09 | -0.17, 2.31 | 0.0911 |
| R1nc-R1 | CSOANet-v2 | +1.07 | -0.05, 2.25 | 0.0620 |
| R1ct-R1 | CSOANet-v2 | +1.05 | 0.03, 2.05 | 0.0457 |
| R1ns-R1 | CSOANet-v2 | +0.69 | -0.64, 2.03 | 0.2910 |
| R1nc-R1ct | CSOANet-v2 | +0.03 | -0.56, 0.52 | 0.9206 |
| R1nc-R1ns | CSOANet-v2 | +0.39 | -0.18, 0.94 | 0.1513 |
| R2va-R2 | CSOANet-v2 | +0.66 | -0.23, 1.57 | 0.1301 |
| R2va-R2 | mean of four | +1.45 | 0.27, 2.73 | 0.0084 |
| EEGNet-CSOANet-v2 gap: R1nc minus R1 | +4.78 | 2.75, 7.01 | 0.0011 |
| EEGNet-CSOANet-v2 gap: R1ct minus R1 | +2.23 | 0.60, 3.96 | 0.0112 |
| EEGNet-CSOANet-v2 gap: R1nc minus R1ct | +2.55 | 0.74, 4.29 | 0.0052 |
| EEGNet-CSOANet-v2 gap: R1ns minus R1 | +3.80 | 1.92, 5.86 | 0.0007 |
| EEGNet-CSOANet-v2 gap: R2 minus R1 | +3.50 | 1.45, 5.63 | 0.0018 |
| EEGNet-CSOANet-v2 gap: R4 minus R1 | +5.20 | 2.14, 8.37 | 0.0026 |
| EEGNet-CSOANet-v2 gap: R2 minus R1nc | -1.29 | -2.23, -0.34 | 0.0152 |
| EEGNet-CSOANet-v2 gap: R2va minus R1nc | -0.48 | -2.28, 1.90 | 0.7049 |
| EEGNet-CSOANet-v2 gap: R1nc minus R1 (logit) | +0.26 | 0.13, 0.39 | 0.0007 |
| MI-BMInet-EEGNet gap: R2 minus R1 | -2.44 | -3.75, -1.19 | 0.0008 |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R2 | +3.30 | 2.19, 4.63 | 0.0005 |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R3 | -8.09 | -12.25, -3.43 | 0.0072 |
| ShallowConvNet-MN-CSOANet-v2 gap: R4 minus R2 | +0.82 | -0.69, 2.29 | 0.2318 |
| ShallowConvNet-MN-CSOANet-v2 gap: R4 minus R3 | -11.47 | -15.43, -7.14 | 0.0004 |
| ShallowConvNet-CSOANet-v2 gap: R4 minus R2va | +1.38 | -0.12, 2.82 | 0.0659 |
| ShallowConvNet-MI-BMInet gap: R4 minus R2 | +2.01 | 1.02, 3.12 | 0.0007 |
| ShallowConvNet-MI-BMInet gap: R4 minus R3 | +3.09 | 0.74, 5.29 | 0.0169 |
| ShallowConvNet-MN-MI-BMInet gap: R4 minus R2 | -0.46 | -1.73, 0.80 | 0.4119 |
| ShallowConvNet-MN-MI-BMInet gap: R4 minus R3 | -0.30 | -1.86, 1.30 | 0.6724 |
| ShallowConvNet-MI-BMInet gap: R4 minus R2va | +0.53 | -0.58, 1.62 | 0.3093 |
| ShallowConvNet-MN - ShallowConvNet | R1 | -0.10 | -0.71, 0.47 | 0.6978 |
| ShallowConvNet-MN - ShallowConvNet | R1nc | -0.20 | -0.87, 0.49 | 0.5107 |
| ShallowConvNet-MN - ShallowConvNet | R2 | +3.48 | 1.85, 4.99 | 0.0005 |
| ShallowConvNet-MN - ShallowConvNet | R3 | +4.39 | 2.50, 6.22 | 0.0003 |
| ShallowConvNet-MN - ShallowConvNet | R4 | +1.01 | 0.35, 1.64 | 0.0072 |
| R1nc-R1 | ShallowConvNet-MN | +3.88 | 2.82, 4.95 | 0.0003 |
| R1nc-R4 | EEGNet | -0.35 | -1.65, 0.76 | 0.6614 |
| R3-R4 | EEGNet | -0.25 | -1.32, 0.67 | 0.6570 |
| R1nc-R4 | ShallowConvNet-MN | -1.77 | -3.00, -0.60 | 0.0056 |
| R3-R4 | ShallowConvNet-MN | +0.61 | -0.13, 1.38 | 0.0882 |
| R1nc-R4 | MI-BMInet | +0.40 | -0.80, 1.56 | 0.4767 |
| R3-R4 | MI-BMInet | +0.32 | -0.94, 1.52 | 0.5691 |
| R1nc-R4 | CSOANet-v2 | +0.07 | -0.98, 1.12 | 0.8828 |
| R3-R4 | CSOANet-v2 | -10.86 | -15.23, -6.28 | 0.0016 |
| HB-type: ShallowConvNet-MN (R1nc-R4) minus mean of others | -1.81 | -3.05, -0.62 | 0.0098 |
| HC-type: CSOANet-v2 (R3-R4) minus mean of others | -11.08 | -15.78, -6.48 | 0.0021 |
| (R1nc-R4) ShallowConvNet-MN minus EEGNet | -1.42 | -2.77, 0.27 | 0.0883 |
| (R1nc-R4) ShallowConvNet-MN minus MI-BMInet | -2.17 | -3.82, -0.51 | 0.0155 |

## S9.23 Head swap on PhysioNet-MI and within-subject evaluation without the crop (V1.36)

Post hoc (S4 row 32; `analysis/review6b_v36.py`). PhysioNet-MI: 105 subjects, 5 folds × seeds 0 and 1, 160 Hz, 0–4 s; t(4) intervals with folds as clusters; 0 of 120 runs flagged. Original heads are the diagnostic runs of S9.17.

| Model | R1 (%) | R1nc (%) | Crop cost, points (t(4) 95 % CI) |
|---|---:|---:|---|
| EEGNet | 77.7 | 81.3 | +3.68 (1.88, 5.49) |
| EEGNet-GAP | 73.5 | 78.7 | +5.20 (3.50, 6.89) |
| CSOANet-v2-flat | 78.9 | 80.8 | +1.90 (-0.49, 4.28) |
| CSOANet-v2 | 76.8 | 79.3 | +2.48 (-1.39, 6.35) |
| MI-BMInet | 79.6 | 82.0 | +2.44 (-0.35, 5.24) |
| ShallowConvNet-MN | 79.1 | 81.4 | +2.29 (interval not estimable: no between-fold variance) |

| Contrast of crop costs | Estimate (t(4) 95 % CI) |
|---|---|
| gap effect: EEGNet - CSOANet-v2 | +1.20 (-3.68, 6.08) |
| swap: EEGNet-GAP - EEGNet | +1.51 (-0.90, 3.93) |
| swap: CSOANet-v2-flat - CSOANet-v2 | -0.59 (-5.21, 4.04) |
| same head (GAP): EEGNet-GAP - CSOANet-v2 | +2.72 (-0.00, 5.43) |
| flatten heads minus global-average heads (mean of two) | -1.05 (-4.55, 2.45) |

The swap did not move the crop's cost on PhysioNet-MI; both point estimates are opposite to the prediction, with wide intervals.

**Within subjects** (Lee2019-MI, session 1 → session 2, 500 epochs; 54 subjects; R1 and R4 from the registered runs, R1nc new, 324 runs, 3 flagged; intervals over subjects).

| Quantity | EEGNet | CSOANet-v2 |
|---|---|---|
| Cell mean under R1 / R1nc / R4 (%) | 57.7 / 56.7 / 58.0 | 65.2 / 66.5 / 65.4 |
| R1nc − R1 | -1.07 (-4.68, 2.55) | +1.22 (-0.21, 2.64) |
| R1nc − R4 | -1.29 (-2.83, 0.25) | +1.04 (-0.57, 2.64) |

Gap effect (EEGNet − CSOANet-v2, R1nc minus R1): -2.28 (-5.77, 1.20); the cross-subject estimate is +4.78. EEGNet − CSOANet-v2 under R1nc: -9.80 (-14.01, -5.59).

## S9.24 Equal-length windows, 8–32 Hz band and EOG controls (V1.38)

Post hoc (S4 row 33; `analysis/review7_v38.py`). EEGNet and CSOANet-v2, R1 and R1nc, cross-subject; Dreyer2023 with the folds of split 0 and seed 0. Intervals by test inversion, dataset × fold clusters.

**Windows of equal length** (3 s; 2 s in Cho2017), starting at the cue or 1 s later.

| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |
|---|---|---|
| start 0 s | acc R1nc EEGNet | 76.1 % | 85.8 % |
| start 0 s | cost EEGNet | +4.37 (2.04, 6.63) | +8.82 (6.33, 11.59) |
| start 0 s | acc R1nc CSOANet-v2 | 70.9 % | 73.2 % |
| start 0 s | cost CSOANet-v2 | +1.81 (0.55, 3.10) | +4.41 (3.07, 5.68) |
| start 0 s | gap effect | +2.56 (0.85, 4.27) | +4.41 (1.48, 7.39) |
| start 1 s | acc R1nc EEGNet | 69.1 % | 68.1 % |
| start 1 s | cost EEGNet | +0.21 (-0.63, 1.14) | +1.91 (0.93, 2.85) |
| start 1 s | acc R1nc CSOANet-v2 | 66.9 % | 66.3 % |
| start 1 s | cost CSOANet-v2 | +0.05 (-0.56, 0.64) | +0.34 (-0.88, 1.72) |
| start 1 s | gap effect | +0.16 (-1.11, 1.47) | +1.57 (0.24, 2.89) |
| cost EEGNet: start 1 s minus start 0 | -4.16 (-7.01, -1.19) | -6.91 (-9.76, -4.05) |
| acc R1nc EEGNet: start 1 s minus start 0 | -7.07 (-10.91, -3.18) | -17.72 (-19.38, -16.17) |
| cost CSOANet-v2: start 1 s minus start 0 | -1.76 (-3.35, -0.20) | -4.08 (-6.00, -2.08) |
| acc R1nc CSOANet-v2: start 1 s minus start 0 | -4.00 (-6.14, -1.92) | -6.88 (-8.37, -5.25) |
| gap effect: start 1 s minus start 0 | -2.40 (-4.99, 0.23) | -2.83 (-5.57, 0.06) |

**Band-pass 8–32 Hz** against the study's 1–40 Hz, full window.

| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |
|---|---|---|
| 8-32 Hz | acc R1nc EEGNet | 69.2 % | 83.3 % |
| 8-32 Hz | cost EEGNet | +1.64 (0.10, 3.08) | +13.05 (9.66, 16.74) |
| 8-32 Hz | acc R1nc CSOANet-v2 | 66.3 % | 66.3 % |
| 8-32 Hz | cost CSOANet-v2 | +0.44 (-0.27, 1.19) | -0.65 (-1.65, 0.39) |
| 8-32 Hz | gap effect | +1.20 (-0.51, 2.95) | +13.70 (10.01, 17.48) |
| 1-40 Hz, same subjects | acc R1nc EEGNet | 76.5 % | 85.6 % |
| 1-40 Hz, same subjects | cost EEGNet | +5.86 (3.64, 8.08) | +15.23 (13.35, 17.19) |
| 1-40 Hz, same subjects | acc R1nc CSOANet-v2 | 70.2 % | 72.2 % |
| 1-40 Hz, same subjects | cost CSOANet-v2 | +1.07 (-0.05, 2.25) | +4.37 (2.12, 6.52) |
| 1-40 Hz, same subjects | gap effect | +4.78 (2.75, 7.01) | +10.86 (7.53, 14.65) |
| acc R1nc EEGNet: 8-32 minus 1-40 | -7.24 (-10.42, -3.76) | -2.31 (-3.86, -0.82) |
| acc R1nc CSOANet-v2: 8-32 minus 1-40 | -3.91 (-6.09, -1.77) | -5.88 (-7.84, -3.96) |

**EOG controls** (Dreyer2023, EEGNet).

| Input | Recipe | Balanced accuracy, % (95 % CI) | Minus EEGNet on the EEG |
|---|---|---|---|
| EOG channels only | R4 | 53.9 (50.8, 56.7) | -31.93 (-35.05, -29.04) |
| EOG channels only | R1nc | 53.9 (50.6, 57.2) | -31.69 (-35.80, -27.69) |
| EEG with EOG regressed out | R4 | 85.1 (82.8, 87.4) | -0.64 (-1.63, 0.28) |
| EEG with EOG regressed out | R1nc | 85.6 (83.9, 87.3) | -0.01 (-1.10, 1.21) |
| EEG with EOG regressed out | R1 | 71.6 (69.1, 74.4) | +1.25 (-0.71, 3.33) |

Cost of the crop with the EOG regressed out: +13.97 (12.07, 15.94); with the original EEG: +15.23 (13.35, 17.19).

**Evoked response and scalp regions in Dreyer2023.** In the grand-average difference between the class-average waveforms (right minus left hand; 86 subjects; `results/review6/eog/erp_right_minus_left.csv`), the largest difference relative to its standard error over subjects was at P4 (+12.2) and P3 (−9.9), both 0.20 s after the cue; the largest value in 0.5–1 s was 4.8 and after 1 s 6.0; in the EOG channels the largest value in the first 0.5 s was 2.8. Occlusion of scalp regions is in S9.25 (the values given here in earlier versions are superseded; S4 row 34).

## S9.25 Occlusion with one recipe (R1nc) (V1.40)

Post hoc (S4 row 34; `train/occlusion_r1nc.py`, `analysis/review8_v40.py`; `results/review8/occlusion_r1nc_v2/occlusion_long.csv`). Every model was trained under R1nc: the retained models of Dreyer2023 (split 0, seed 0; 10 per architecture) and PhysioNet-MI (two seeds; 10 per architecture), the retained ShallowConvNet-MN models of Lee2019-MI and Cho2017, and EEGNet, MI-BMInet and CSOANet-v2 retrained on these two datasets (15 per architecture and dataset). Each model is scored on the test subjects of its own fold, intact and with one part of the input set to zero.

**Retrained models** (cell means, %; in brackets the R1nc cell of the follow-up runs, whose models were not kept): Lee2019-MI, EEGNet 79.9 (80.1), MI-BMInet 80.7 (80.7), CSOANet-v2 72.3 (71.5); Cho2017, EEGNet 72.3 (72.7), MI-BMInet 73.1 (73.1), CSOANet-v2 68.8 (68.8). No run was flagged or retried.

**Drop in balanced accuracy when one 0.5-s segment is set to zero** (points; mean over models; columns: segment start, s).

| Dataset | Architecture | Intact, % | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dreyer2023 | EEGNet | 85.6 | 19.0 | 1.2 | 0.5 | 0.5 | 0.4 | 0.3 | 0.2 | 0.3 | 0.2 | 0.1 |
| Dreyer2023 | ShallowConvNet-MN | 84.1 | 18.6 | 1.3 | 0.3 | 1.7 | 0.6 | 0.3 | 1.3 | 1.1 | 0.7 | 0.2 |
| Dreyer2023 | MI-BMInet | 86.4 | 18.8 | 0.9 | 0.3 | 0.4 | 0.3 | 0.2 | 0.2 | 0.2 | 0.3 | 0.2 |
| Dreyer2023 | CSOANet-v2 | 72.1 | 6.1 | 1.6 | 1.1 | 0.8 | 0.8 | 0.5 | 0.5 | 0.8 | -0.1 | 0.0 |
| Dreyer2023 | mean | | 15.6 | 1.2 | 0.6 | 0.8 | 0.5 | 0.3 | 0.5 | 0.6 | 0.3 | 0.1 |
| Lee2019-MI | EEGNet | 79.9 | 9.1 | 4.0 | 1.0 | 0.4 | 0.7 | 0.6 | 0.5 | 0.5 |  |  |
| Lee2019-MI | ShallowConvNet-MN | 75.9 | 10.3 | 5.3 | 4.8 | 3.9 | 4.0 | 3.3 | 2.8 | 4.3 |  |  |
| Lee2019-MI | MI-BMInet | 80.6 | 9.9 | 3.4 | 1.0 | 0.3 | 0.3 | 0.1 | 0.4 | 0.2 |  |  |
| Lee2019-MI | CSOANet-v2 | 72.3 | 4.0 | 1.5 | 1.4 | 0.6 | 0.5 | 0.7 | 0.6 | 0.2 |  |  |
| Lee2019-MI | mean | | 8.4 | 3.5 | 2.0 | 1.3 | 1.4 | 1.1 | 1.1 | 1.3 |  |  |
| Cho2017 | EEGNet | 72.2 | 1.3 | 10.4 | 3.4 | 1.6 | 1.3 | 0.6 |  |  |  |  |
| Cho2017 | ShallowConvNet-MN | 71.1 | 4.2 | 9.6 | 3.6 | 4.3 | 3.3 | 3.0 |  |  |  |  |
| Cho2017 | MI-BMInet | 73.0 | 1.9 | 5.8 | 1.8 | 0.3 | 0.1 | 0.4 |  |  |  |  |
| Cho2017 | CSOANet-v2 | 68.7 | 0.6 | 3.1 | 1.6 | 0.8 | 1.0 | 0.7 |  |  |  |  |
| Cho2017 | mean | | 2.0 | 7.2 | 2.6 | 1.7 | 1.4 | 1.2 |  |  |  |  |
| PhysioNet-MI | EEGNet | 81.3 | 13.8 | 7.4 | 0.6 | 1.4 | 1.0 | 0.4 | 0.4 | 0.4 |  |  |
| PhysioNet-MI | ShallowConvNet-MN | 81.4 | 7.2 | 3.5 | 0.9 | 0.7 | -0.1 | 0.3 | 0.1 | 0.2 |  |  |
| PhysioNet-MI | MI-BMInet | 82.0 | 9.6 | 5.5 | 0.3 | 1.0 | 1.5 | 0.3 | 0.1 | -0.1 |  |  |
| PhysioNet-MI | CSOANet-v2 | 79.3 | 12.1 | 8.2 | 1.0 | 0.4 | 0.4 | 1.1 | 0.4 | -0.2 |  |  |
| PhysioNet-MI | mean | | 10.7 | 6.2 | 0.7 | 0.9 | 0.7 | 0.5 | 0.2 | 0.1 |  |  |

**Drop when one scalp region is set to zero** (points; channel names were not available for PhysioNet-MI; Dreyer2023 has no prefrontal or occipital channels).

| Dataset | Architecture | prefrontal | frontal | fronto-central | central/temporal | centro-parietal | parietal | parieto-occipital/occipital |
|---|---|---|---|---|---|---|---|---|
| Dreyer2023 | EEGNet |  | 1.1 | 2.6 | 3.7 | 3.0 | 10.8 |  |
| Dreyer2023 | ShallowConvNet-MN |  | 1.4 | 1.9 | 2.8 | 3.1 | 11.2 |  |
| Dreyer2023 | MI-BMInet |  | 1.0 | 1.9 | 4.1 | 3.0 | 10.7 |  |
| Dreyer2023 | CSOANet-v2 |  | 2.0 | 3.8 | 5.6 | 1.3 | 1.8 |  |
| Dreyer2023 | mean |  | 1.4 | 2.5 | 4.1 | 2.6 | 8.6 |  |
| Lee2019-MI | EEGNet | 0.3 | 2.7 | 3.7 | 7.8 | 3.4 | 2.4 | 1.5 |
| Lee2019-MI | ShallowConvNet-MN | 0.4 | 2.9 | 2.0 | 3.7 | 2.7 | 1.1 | 2.0 |
| Lee2019-MI | MI-BMInet | 0.2 | 2.8 | 3.1 | 5.6 | 2.8 | 2.5 | 2.0 |
| Lee2019-MI | CSOANet-v2 | 0.0 | 4.3 | 3.3 | 10.1 | 4.3 | 2.1 | 0.9 |
| Lee2019-MI | mean | 0.2 | 3.2 | 3.0 | 6.8 | 3.3 | 2.0 | 1.6 |
| Cho2017 | EEGNet | 0.3 | 2.2 | 3.2 | 3.2 | 2.6 | 1.4 | 0.8 |
| Cho2017 | ShallowConvNet-MN | 0.4 | 2.2 | 2.8 | 3.3 | 2.0 | 0.8 | 1.5 |
| Cho2017 | MI-BMInet | 0.0 | 2.0 | 2.2 | 4.2 | 2.5 | 1.0 | 1.4 |
| Cho2017 | CSOANet-v2 | 1.4 | 2.7 | 2.1 | 5.5 | 3.1 | 1.6 | 1.3 |
| Cho2017 | mean | 0.5 | 2.3 | 2.6 | 4.0 | 2.5 | 1.2 | 1.2 |

# S10 Tables moved from the main text

Tables S10.1–S10.5 appeared in the main text of earlier drafts; their content is unchanged. Table S10.6 is new in V1.19.

**Table S10.1.** Architectures (input at 250 Hz). Parameters (trainable) and MACs per inference of the deployed graph, per dataset input shape (tools/static_cost.py; S5). MACs refer to the graphs as trained; S5 lists two equivalent export forms with lower cost.

| Architecture | Key settings | Params / MACs (Lee2019-MI) | Params / MACs (Cho2017) | Source |
|---|---|---|---|---|
| EEGNet-8,2 | temporal kernel 125; separable kernel 31; dropout 0.25 / 0.5; max-norm 1 / 0.25 | 3,818 / 63.2 M | 3,594 / 48.9 M | Lawhern et al., 2018 |
| ShallowConvNet | 40 temporal filters (kernel 25), 40 spatial filters, square → mean-pool 75/15 → log; dropout 0.5 | 105,202 / 157.4 M | 107,042 / 120.8 M | Schirrmeister et al., 2017 |
| MI-BMInet | N_k = 32, N_f = 64 (the authors' BCI IV 2a configuration); dropout 0.2 cross-subject / 0.5 within-subject (authors' reference configurations; not stated in the paper) | 6,722 / 4.22 M | 6,530 / 3.22 M | Wang et al., 2024 |
| CSOANet-v2 (long kernel) | temporal kernel 125; static gate with bounded term; ReLU; max-norm 0.25 | 3,800 / 2.08 M | 3,704 / 1.57 M | this work (v2 of CSOANet; Gao and Diniz, 2026) |

**Table S10.2.** Recipe dependence and training diagnostics, F1 (float32), registered runs. The 30 flagged ShallowConvNet runs under R3 reflect our implementation without the max-norm constraints of the original training procedure, which we kept knowingly (S7.2), not the architecture: with the constraints none of 30 runs diverged (S9.14).

| Architecture | Recipe range [95 % CI] | Best | Worst | Train acc. | Val. acc. | Flagged runs |
|---|---|---|---|---|---|---|
| EEGNet | 6.2 [5.1, 7.4] | R4 | R1 | 80.7 | 75.8 | 0 / 120 |
| ShallowConvNet | 4.5 [3.8, 5.2] | R4 | R1 | 84.2 | 72.4 | 30 / 120 (R3, non-finite loss) |
| MI-BMInet | 3.7 [2.8, 4.6] | R3 | R1 | 84.5 | 76.1 | 0 / 120 |
| CSOANet-v2 | 11.6 [9.7, 13.5] | R2 | R3 | 72.3 | 67.4 | 11 / 120 (R3, training acc. ≤ 55 %) |

*Recipe range = best minus worst recipe mean, subject-level bootstrap (2,000 resamples). Train and validation accuracy are run means at the selected checkpoint. Excluded subjects: 0. Retried runs: 30 (all ShallowConvNet × R3).*

**Table S10.3.** Own-recipe analysis, F1, float32. Without R4 (registered sensitivity), the own-recipe residuals were EEGNet −0.32, MI-BMInet 2.23 and CSOANet-v2 3.81, and the mechanism outcome was still the registered outcome (i), "consistent with co-adaptation".

| Architecture | Own recipe | h_a [95 % CI] | Holm p | TOST 90 % CI | Residual range [CI] | Raw range [CI] | Smallest residual range |
|---|---|---|---|---|---|---|---|
| EEGNet | R2 | −0.28 [−0.71, 0.16] | 0.21 | — | 5.57 [4.72, 6.48] | 6.21 [5.12, 7.42] | 0.0 % |
| ShallowConvNet | none | — | — | — | 2.35 [1.58, 3.23] | 4.54 [3.85, 5.21] | 99.0 % |
| MI-BMInet | R3 | 2.60 [2.14, 3.06] | 1.9 × 10⁻¹⁹ | — | 3.71 [3.07, 4.35] | 3.66 [2.80, 4.59] | 1.0 % |
| CSOANet-v2 | R1 | 3.55 [3.03, 4.07] | 3.6 × 10⁻²⁴ | [3.11, 3.99], not equivalent | 10.24 [8.92, 11.57] | 11.65 [9.76, 13.56] | 0.0 % |

**Table S10.4.** R1, T and T′ (F1, float32, %), and the configurations selected.

| Architecture | R1 | T | T′ | Fold-1-only R1 → T (N = 22) | T selected, Lee2019-MI | T selected, Cho2017 | T′ selected |
|---|---|---|---|---|---|---|---|
| MI-BMInet | 73.2 | 76.6 | 77.5 | 73.7 → 76.3 | #19 | #19 | #13 |
| EEGNet | 70.6 | 76.4 | 77.1 | 72.9 → 76.4 | #13 | #19 | #10 |
| ShallowConvNet | 69.8 | 73.4 | 74.8 | 70.3 → 75.6 | #10 | #19 | #1 |
| CSOANet-v2 | 69.1 | 70.1 | 70.5 | 68.8 → 70.6 | #20 | #4 | #10 |

*Configurations (S1): #19 AdamW, lr 9.9 × 10⁻³, step schedule, batch 64, noise + shift + channel dropout, label smoothing 0.1, early stopping on validation accuracy. #13 AdamW, lr 2.5 × 10⁻³, step, batch 32, noise only, early stopping on validation accuracy. #10 Adam, lr 3.1 × 10⁻³, step, batch 64, noise + shift + channel dropout, best validation loss over all epochs. #20 Adam, lr 3.5 × 10⁻⁴, constant, batch 64, mixup only, early stopping on validation accuracy. #4 AdamW, lr 8.2 × 10⁻⁴, step, batch 64, noise + shift + mixup, early stopping on validation accuracy. #1 Adam, lr 3.4 × 10⁻⁴, cosine, batch 32, no augmentation, early stopping on validation accuracy. T is searched separately in each evaluation unit, so Lee2019-MI and Cho2017 can select different configurations. In Cho2017 one configuration (#19) won for three of the four architectures.*

**Table S10.5.** F2 (within-subject) cell means (%, float32) and rank of each architecture under R1, R2, R3 and R4. In F1 the order under R1–R3 was MI-BMInet, EEGNet, ShallowConvNet, CSOANet-v2.

| Architecture | R1 | R2 | R3 | R4 | Rank (R1, R2, R3, R4) |
|---|---|---|---|---|---|
| EEGNet | 57.7 | 58.6 | 59.7 | 58.0 | 4, 4, 3, 4 |
| ShallowConvNet | 61.3 | 62.1 | 58.3 | 61.4 | 3, 3, 4, 3 |
| MI-BMInet | 61.8 | 66.2 | 61.0 | 63.4 | 2, 1, 2, 2 |
| CSOANet-v2 | 65.2 | 65.4 | 66.1 | 65.4 | 1, 2, 1, 1 |

**Table S10.6.** Classification heads (post hoc, V1.19). How each architecture maps its last feature map to class scores, from the study implementations (`train/` in recipe-x-arch; CSOANet-v2 from the CSOANet2026 repository). A head with separate weights for each time position is sensitive to where in the window the informative segment lies; a head that averages over time is not. R1's crop shifts the kept segment to the start of the window during training only (main text Section 4.2).

| Architecture | Last feature map | Classification head | Weights depend on time position |
|---|---|---|---|
| EEGNet-8,2 | F2 = 16 maps × T/32 time steps | flatten → linear | yes |
| ShallowConvNet(-MN) | 40 maps × pooled time steps (mean-pool 75, stride 15) | convolution whose kernel spans all pooled time steps (equivalent to flatten → linear) | yes |
| MI-BMInet | N_k = 32 maps × T/64 time steps | flatten → linear | yes |
| CSOANet-v2 | F2 maps × remaining time steps | global average pool over time and space → linear (F2 → classes) | no |

*This is offered as a structural explanation of why CSOANet-v2 lost least to the crop, not as a tested mechanism. It does not explain why the baselines still lost 2–3 points under R1ct, where training and test were cropped alike, except through the shift of the kept segment, which R1ns partly removes (EEGNet recovers 4.48 of the 5.86 points; S9.14).*

# S11 Independent test (Dreyer2023; OSF 8st47, Amendment 4)

`analysis/independent_analysis.py`, frozen with the training code at tag v2.2-independent-frozen (commit 6186a00) before the dataset was downloaded; run unchanged on the outputs of the three splits (`results/independent/split0–2/IND_long.csv`); output `docs/independent/independent_results.json`. 86 subjects (one excluded: 160 trials < 80 % of 240). Flagged runs: split0 8, split1 8, split2 9, all CSOANet-v2 under R3.

**Table S11.1.** All contrasts, percentage points and empirical-logit scale. Conservative SE (mean of the three split SEs), t with 9 df. Primary decisions: HA supported (Holm p = 0.0001); HB inconclusive (Holm p = 0.2112); HC supported (Holm p = 0.0001).

| Contrast | Estimate | 95 % CI | 90 % CI | p | Splits 0 / 1 / 2 | Logit (95 % CI) |
|---|---:|---|---|---:|---|---|
| HA | +10.73 | 7.28, 14.18 | 7.93, 13.52 | < 0.0001 | +10.86 / +9.85 / +11.48 | +0.86 (0.65, 1.08) |
| HB | -0.80 | -2.15, 0.54 | -1.89, 0.29 | 0.2112 | -0.49 / -1.07 / -0.84 | -0.06 (-0.16, 0.05) |
| HC | -20.01 | -26.07, -13.96 | -24.92, -15.11 | < 0.0001 | -20.68 / -18.03 / -21.34 | -1.03 (-1.35, -0.71) |
| HN EEGNet - MI-BMInet: R2 minus R1nc | +0.87 | -3.92, 5.65 | -3.01, 4.74 | 0.6917 | -0.81 / +1.03 / +2.37 | +0.07 (-0.30, 0.43) |
| HN EEGNet - MI-BMInet: R4 minus R1nc | -0.28 | -2.00, 1.45 | -1.67, 1.12 | 0.7265 | +0.02 / -0.72 / -0.12 | -0.03 (-0.20, 0.14) |
| HN EEGNet - MI-BMInet: R4 minus R2 | -1.14 | -5.68, 3.39 | -4.82, 2.53 | 0.5832 | +0.83 / -1.76 / -2.49 | -0.10 (-0.49, 0.30) |
| HN EEGNet - CSOANet-v2: R2 minus R1nc | -3.23 | -6.94, 0.48 | -6.24, -0.22 | 0.0805 | -3.65 / -2.42 / -3.63 | -0.13 (-0.42, 0.15) |
| HN EEGNet - CSOANet-v2: R4 minus R1nc | +0.21 | -2.64, 3.06 | -2.10, 2.52 | 0.8709 | -0.10 / +1.10 / -0.37 | +0.06 (-0.12, 0.23) |
| HN EEGNet - CSOANet-v2: R4 minus R2 | +3.44 | 0.05, 6.83 | 0.69, 6.19 | 0.0474 | +3.55 / +3.51 / +3.26 | +0.19 (-0.08, 0.46) |
| HN MI-BMInet - CSOANet-v2: R2 minus R1nc | -4.10 | -9.26, 1.07 | -8.28, 0.09 | 0.1064 | -2.84 / -3.45 / -6.00 | -0.20 (-0.53, 0.13) |
| HN MI-BMInet - CSOANet-v2: R4 minus R1nc | +0.49 | -2.34, 3.31 | -1.80, 2.78 | 0.7062 | -0.11 / +1.82 / -0.25 | +0.09 (-0.10, 0.27) |
| HN MI-BMInet - CSOANet-v2: R4 minus R2 | +4.58 | 0.23, 8.94 | 1.05, 8.11 | 0.0413 | +2.72 / +5.27 / +5.75 | +0.29 (-0.03, 0.60) |
| R1nc - R1, EEGNet | +14.61 | 11.74, 17.48 | 12.29, 16.94 | < 0.0001 | +15.23 / +13.72 / +14.89 | +1.05 (0.85, 1.24) |
| R3 - R4, EEGNet | +1.29 | 0.00, 2.58 | 0.25, 2.34 | 0.0496 | +1.33 / +1.41 / +1.14 | +0.14 (0.02, 0.26) |
| R1nc - R1, ShallowConvNet-MN | +6.41 | 4.21, 8.61 | 4.63, 8.19 | 0.0001 | +6.61 / +6.94 / +5.67 | +0.50 (0.35, 0.66) |
| R3 - R4, ShallowConvNet-MN | +1.06 | 0.12, 2.00 | 0.30, 1.82 | 0.0311 | +1.02 / +0.81 / +1.35 | +0.11 (0.03, 0.20) |
| R1nc - R1, MI-BMInet | +7.13 | 5.60, 8.66 | 5.89, 8.37 | < 0.0001 | +6.71 / +7.26 / +7.42 | +0.66 (0.50, 0.82) |
| R3 - R4, MI-BMInet | +0.55 | -0.87, 1.97 | -0.60, 1.70 | 0.4028 | +1.06 / +0.20 / +0.39 | +0.04 (-0.12, 0.20) |
| R1nc - R1, CSOANet-v2 | +3.88 | 1.59, 6.17 | 2.03, 5.74 | 0.0040 | +4.37 / +3.88 / +3.41 | +0.18 (0.07, 0.30) |
| R3 - R4, CSOANet-v2 | -19.04 | -25.31, -12.78 | -24.12, -13.96 | < 0.0001 | -19.54 / -17.22 / -20.37 | -0.93 (-1.25, -0.61) |

Neutrality (nine HN contrasts): 1 equivalent (EEGNet - MI-BMInet: R4 minus R1nc), 2 different (EEGNet - CSOANet-v2: R4 minus R2; MI-BMInet - CSOANet-v2: R4 minus R2), 6 neither.

**Secondary pairwise categories** (corrected design R1nc, R2, R3, R4; t9 cluster intervals per split, Bonferroni over 24): split 0: A 11, I 13; split 1: A 12, B 1, E 2, I 9; split 2: A 11, I 13. The per-pair categories are in the JSON output.

