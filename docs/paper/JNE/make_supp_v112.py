#!/usr/bin/env python3
"""Supplementary_JNE_V1.11.md -> V1.12: S4 rows 29-31, S9.18-S9.22 (tables generated from docs/review5 and
docs/review6), updated header. Usage (repository root): python docs/paper/JNE/make_supp_v112.py"""
import json, re
P = "docs/paper/JNE/"; t = open(P + "Supplementary_JNE_V1.11.md", encoding="utf8").read()
r5 = json.load(open("docs/review5/review5_v29_V1.0.json")); r6 = json.load(open("docs/review6/review6_v33_V1.0.json")); r34 = json.load(open("docs/review6/revision_v34_V1.0.json"))
ci = lambda v: f"{v['mean']:+.2f} ({v['lo']:.2f}, {v['hi']:.2f})"
t = re.sub(r'subtitle: "Supplementary material for submission to Journal of Neural Engineering — V1\.11 \(6 December 2026\), accompanying manuscript JNE V1\.12\.',
           'subtitle: "Supplementary material for submission to Journal of Neural Engineering — V1.12 (9 December 2026), accompanying manuscript JNE V1.23 (author-year V1.34). Sections S9.18–S9.22 and S4 rows 29–31 are new in this version; since manuscript V1.24 the wild cluster bootstrap intervals of the main text are obtained by inverting the test, and S9.22 lists every exploratory contrast in that form (the tables of S9.12–S9.16 keep the earlier bootstrap-t intervals, which differ by at most 0.3 points).', t, count=1)
rows = """| 29 | 2026-12-05 | — | train/occlusion.py, train/headswap.py, train/indep_recipe.py, tools/run_review5.ps1 (new); results/occlusion, results/headswap, results/indep_recipe_amp, results/fp32_check, results/fp32_check_r3 | as row 14 | After a fifth internal review: occlusion of time segments and scalp regions on retained models; head swap (EEGNet-GAP, CSOANet-v2-flat; R1, R1nc; 120 runs); R5, the recipe published with EEG Conformer (120 runs; a first full-precision attempt stopped after 15 runs, kept, not analysed); full-precision checks on Lee2019-MI (R4, four architectures, 60 runs; CSOANet-v2 under R3, 15 runs). S9.18–S9.21. | no | no |
| 30 | 2026-12-08 | — | analysis/review5_v29.py (new) | as row 14 | Analysis of row 29; wild cluster bootstrap intervals by test inversion. The analysis scripts written for manuscript V1.24 were not committed and were lost; analysis/revision_v34.py regenerates their numbers from the result files (S9.22) and reproduced the values of the main text. Deviation logged in manuscript Appendix A: the binary pilot was used in the decision to keep the unconstrained ShallowConvNet, a use the decision rules did not provide for. | no | no |
| 31 | 2026-12-09 | — | train/review6.py, train/eog_dreyer.py, tools/run_review6.ps1, analysis/review6_v33.py, analysis/revision_v34.py, analysis/figures_v133.py (new); results/review6 | as row 14 | After a sixth internal review: trial windows starting 0.5 s and 1 s after the cue (R1, R1nc; original and swapped heads; Lee2019-MI and Cho2017, 480 runs; Dreyer2023, original heads, 80 runs); head swap on Dreyer2023 (40 runs); R1 and R1nc in full precision (Lee2019-MI, 60 runs); decoding of the EOG and EMG channels of Dreyer2023. A time-shift dose series and a preregistered replication on a further dataset were considered and not run. S9.18, S9.21. | no | no |
"""
i = t.index("\n", t.index("| 28 | 2026-12-06 |")) + 1; t = t[:i] + rows + t[i:]
S = []
# ---- S9.18
m, dr = r6["window_main"], r6["window_dreyer"]
def tab(b, models):
    out = "| Window start | Model | R1 (%) | R1nc (%) | Crop cost, points (95 % CI) |\n|---|---|---:|---:|---|\n"
    for tk in ("tmin 0", "tmin 0.5", "tmin 1"):
        p = b[tk]["pct"]
        for mo in models:
            if f"cost | {mo}" in p: out += f"| {tk[5:]} s | {mo} | {p['acc R1 | ' + mo]:.1f} | {p['acc R1nc | ' + mo]:.1f} | {ci(p['cost | ' + mo])} |\n"
    return out
def con(b, keys, scale="pct"):
    out = "| Contrast of crop costs | 0 s | 0.5 s | 1 s |\n|---|---|---|---|\n"
    for k in keys:
        out += f"| {k} | " + " | ".join(ci(b[tk][scale][k]) if k in b[tk][scale] else "—" for tk in ("tmin 0", "tmin 0.5", "tmin 1")) + " |\n"
    return out
MM = ["EEGNet", "EEGNet-GAP", "CSOANet-v2-flat", "CSOANet-v2"]
KK = ["gap effect: EEGNet - CSOANet-v2", "swap: EEGNet-GAP - EEGNet", "swap: CSOANet-v2-flat - CSOANet-v2", "same head (GAP): EEGNet-GAP - CSOANet-v2", "same head (flat): EEGNet - CSOANet-v2-flat"]
e = r6["eog_dreyer"]
eog = "| Window | EEG (27 ch.) | EOG (3 ch.) | EMG (2 ch.) |\n|---|---|---|---|\n" + "".join(
    f"| {w} | " + " | ".join(f"{e[c + ' | ' + w]['bacc']:.1f} ({e[c + ' | ' + w]['lo']:.1f}, {e[c + ' | ' + w]['hi']:.1f})" for c in ("EEG", "EOG", "EMG")) + " |\n"
    for w in [f"{k * .5:g}-{k * .5 + .5:g} s" for k in range(10)] + ["whole window", "from 0.5 s", "from 1 s"])
S.append(f"""## S9.18 Mechanism of the crop: head swap, window start, occlusion and auxiliary channels (V1.24–V1.33)

Post hoc (S4 rows 29–31; `analysis/review6_v33.py`). Cross-subject, registered folds and seeds; Dreyer2023 with the 10 folds of split 0 and seed 0. Intervals: wild cluster bootstrap by test inversion, dataset × fold clusters. EEGNet-GAP is EEGNet with a global-average head; CSOANet-v2-flat is CSOANet-v2 with a flatten-and-dense head (`train/headswap.py`). None of the runs was flagged.

**Table S9.18a.** Lee2019-MI and Cho2017 (106 subjects): accuracy and cost of the crop (R1nc − R1) by window start.

{tab(m, MM)}
**Table S9.18b.** Lee2019-MI and Cho2017: differences between crop costs (points).

{con(m, KK)}
**Table S9.18c.** The same on the logit scale.

{con(m, KK[:3], "logit")}
**Table S9.18d.** Dreyer2023 (86 subjects): accuracy and cost of the crop by window start (swapped heads: full window only).

{tab(dr, MM)}
**Table S9.18e.** Dreyer2023: differences between crop costs (points; logit scale for the first three in the full window: {", ".join(ci(dr["tmin 0"]["logit"][k]) for k in KK[:3])}).

{con(dr, KK)}
**Change with the window start (points).**

| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |
|---|---|---|
""" + "".join(f"| {k} | {ci(m['change with window start'][k])} | {ci(dr['change with window start'][k]) if k in dr['change with window start'] else '—'} |\n" for k in m["change with window start"]) + f"""
**Table S9.18f.** Dreyer2023: balanced accuracy (%, 95 % CI with folds as clusters) of a shrinkage linear discriminant trained across subjects on binned amplitudes and log-variance of single 0.5-s segments (`train/eog_dreyer.py`). EOG and EMG channels were epoched with the study's preprocessing, without re-referencing; pairwise differences of channels were added as features.

{eog}
Occlusion of 0.5-s segments and of scalp regions on retained models is in `results/occlusion/occlusion_long.csv` and main-text Figure 5a; the models occluded were trained under R4 (Dreyer2023), R2va and R4 (Lee2019-MI, Cho2017) and R1nc (PhysioNet-MI), so differences between datasets are confounded with the recipe.
""")
# ---- S9.19
d = r34.get("designs", {})
S.append("## S9.19 Four versions of the cross-subject design (V1.24)\n\nPost hoc (`analysis/revision_v34.py`). H1 and H2 with crossed subject and training-run effects (likelihood-ratio χ², best converged fit over four optimisers), the H2b contrast and its logit version.\n\n| Design | H1 χ² (df), pct | H2 χ² (df), pct; p | H2 χ², logit; p | H2b, points | H2b, logit |\n|---|---|---|---|---|---|\n" + "".join(
    f"| {k} | {v['omnibus_pct']['H1']['chi2']:.1f} ({v['omnibus_pct']['H1']['df']}) | {v['omnibus_pct']['H2']['chi2']:.1f} ({v['omnibus_pct']['H2']['df']}); {v['omnibus_pct']['H2']['p']:.4f} | {v['omnibus_logit']['H2']['chi2']:.1f}; {v['omnibus_logit']['H2']['p']:.4f} | {ci(v['H2b'])} | {ci(v['H2b_logit'])} |\n"
    for k, v in d.items() if "omnibus_pct" in v) + "\nOwn-recipe residuals (points): " + "; ".join(f"{k}: " + ", ".join(f"{a} {ci(x)}" for a, x in v["own_residual"].items()) for k, v in d.items()) + ".\n")
# ---- S9.20
R = r5["R5"]; A = ["EEGNet", "ShallowConvNet-MN", "MI-BMInet", "CSOANet-v2"]
S.append("## S9.20 R5, the recipe published with EEG Conformer (V1.29)\n\nPost hoc (`train/indep_recipe.py`, `analysis/review5_v29.py`). 120 runs, none failed (lowest test accuracy of a run " + f"{R['runs']['min_test']}" + " %). The 2,000 epochs of the published recipe were shortened to 100; the weights of the last epoch are kept.\n\n| Architecture | R1nc | R2 | R3 | R4 | R5 | R5 − R4 (95 % CI) | (R5 − R4) minus mean of others |\n|---|---:|---:|---:|---:|---:|---|---|\n" + "".join(
    f"| {a} | " + " | ".join(f"{R['cell_means'][a][r]:.1f}" for r in ("R1nc", "R2", "R3", "R4", "R5")) + f" | {ci(R['contrasts']['R5 - R4 | ' + a])} | {ci(R['contrasts']['(R5 - R4) ' + a + ' minus mean of others'])} |\n" for a in A)
    + "\nR5 by dataset (%): " + "; ".join(f"{ds}: " + ", ".join(f"{a} {v:.1f}" for a, v in x.items()) for ds, x in R["cell_means_by_dataset"].items()) + ".\n\n| Pair under R5 | Mean | 99.79 % CI, subjects | Category | 99.79 % CI, clusters t(9) | Category |\n|---|---:|---|---|---|---|\n" + "".join(
    f"| {k} | {v['mean']:+.2f} | {v['subject'][0]:.2f}, {v['subject'][1]:.2f} | {v['subject_cat']} | {v['cluster'][0]:.2f}, {v['cluster'][1]:.2f} | {v['cluster_cat']} |\n" for k, v in R["pairwise_R5_bonferroni24"].items())
    + "\nEEGNet − CSOANet-v2 gap: " + "; ".join(f"{k.split('| ')[-1] if '|' in k else k.replace('gap EEGNet - CSOANet-v2: ', '')}: {ci(v)}" for k, v in R["contrasts"].items() if "CSOANet-v2 |" in k or k.startswith("gap")) + ".\n")
# ---- S9.21
f4, f3, f1 = r5["fp32_R4"], r5["fp32_R3_CSOANet"], r6["fp32_R1_Lee"]
S.append("## S9.21 Full-precision checks (V1.29, V1.33)\n\nPost hoc; Lee2019-MI, registered folds and seeds, no mixed precision; t(4) intervals over the five folds.\n\n| Cell | Mixed precision (%) | Full precision (%) | Difference (t(4) 95 % CI) |\n|---|---:|---:|---|\n" + "".join(
    f"| {a}, R4 | {v['amp']:.2f} | {v['fp32']:.2f} | {v['diff']:+.2f} ({v['t4'][0]:.2f}, {v['t4'][1]:.2f}) |\n" for a, v in f4["cells"].items()) + "".join(
    f"| {k.replace(' ', ', ')} | {v['amp']:.2f} | {v['fp32']:.2f} | {v['diff']['mean']:+.2f} ({v['diff']['t4'][0]:.2f}, {v['diff']['t4'][1]:.2f}) |\n" for k, v in f1.items() if not k.startswith(("cost", "gap")))
    + "\n| Contrast | Mixed precision | Full precision | Difference |\n|---|---|---|---|\n" + "".join(
    f"| {k} | {v['amp']['mean']:+.2f} ({v['amp']['t4'][0]:.2f}, {v['amp']['t4'][1]:.2f}) | {v['fp32']['mean']:+.2f} ({v['fp32']['t4'][0]:.2f}, {v['fp32']['t4'][1]:.2f}) | {v['diff']['mean']:+.2f} ({v['diff']['t4'][0]:.2f}, {v['diff']['t4'][1]:.2f}) |\n" for k, v in f1.items() if k.startswith(("cost", "gap")))
    + f"\nUnder R4, EEGNet's lead over CSOANet-v2 was {f4['gap_EEGNet_minus_CSOANet']['fp32']:.2f} points in full precision and {f4['gap_EEGNet_minus_CSOANet']['amp']:.2f} with mixed precision; single runs differed by up to 3.9 points between precisions.\n\n**CSOANet-v2 under R3, run by run (test balanced accuracy, %; a run failed if ≤ 55).** Failed runs: registered {f3['amp_confirmatory']['failed_test_le_55']} of 15, repetition with mixed precision {f3['amp_rerun']['failed_test_le_55']}, full precision {f3['fp32']['failed_test_le_55']}; same outcome as the registered run in {f3['same_outcome_rerun_vs_confirmatory']} (repetition) and {f3['same_outcome_fp32_vs_confirmatory']} (full precision) of 15.\n\n| Fold | Seed | Registered | Repetition | Full precision |\n|---:|---:|---:|---:|---:|\n" + "".join(
    f"| {int(r['fold'])} | {int(r['seed'])} | {r['amp_confirmatory']} | {r['amp_rerun']} | {r['fp32']} |\n" for r in f3["runs_table"]))
# ---- S9.22
try:
    S.append("## S9.22 All exploratory contrasts with test-inversion intervals (V1.24)\n\nCross-subject, 106 subjects, wild cluster bootstrap over 10 dataset × fold clusters (Webb weights, 9,999 draws); p from the restricted bootstrap and the interval by inverting that test (`analysis/revision_v34.py`). Families for Holm's adjustment are those of S9.16.\n\n" + open("docs/review6/contrasts_v34_V1.0.md", encoding="utf8").read())
except FileNotFoundError:
    print("contrasts_v34 not ready: S9.22 omitted")
t = t.replace("/mnt/user-data/uploads/recipe-x-arch/docs/S8/", "docs/S8/").replace("/home/claude/work/s4/figs/fig4_h3_intervals", "docs/figures/fig4_h3_intervals")   # repository-relative figure paths
i = t.index("# S10 Tables moved from the main text"); t = t[:i] + "\n".join(S) + "\n" + t[i:]
open(P + "Supplementary_JNE_V1.12.md", "w", encoding="utf8").write(t); print("written", len(t.split()), "words;", [s.split("\n")[0] for s in S])
