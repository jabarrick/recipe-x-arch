#!/usr/bin/env python3
"""Supplementary_JNE_V1.13.md -> V1.14: S9.24 (equal-length windows, EOG controls, 8-32 Hz band; evoked response and
scalp regions in Dreyer2023) and S4 row 33. Usage (repository root): python docs/paper/JNE/make_supp_v114.py"""
import json
P = "docs/paper/JNE/"; t = open(P + "Supplementary_JNE_V1.13.md", encoding="utf8").read(); V = json.load(open("docs/review7/review7_v38_V1.0.json"))
ci = lambda v: f"{v['mean']:+.2f} ({v['lo']:.2f}, {v['hi']:.2f})"
a = "V1.13 (10 December 2026), accompanying manuscript JNE V1.25 (author-year V1.36). Sections S9.18–S9.23 and S4 rows 29–32"; assert a in t
t = t.replace(a, "V1.14 (11 December 2026), accompanying manuscript JNE V1.27 (author-year V1.38). Sections S9.18–S9.24 and S4 rows 29–33")
row = "| 33 | 2026-12-11 | — | train/review6.py (options --tlen, --band, --input), tools/run_review7.ps1, analysis/review7_v38.py (new); results/review6/window_len, band_8_32, eog_cnn, eeg_minus_eog | as row 14 | After a seventh internal review: windows of equal length (0–3 s against 1–4 s; Cho2017 0–2 s against 1–3 s; 320 runs); band-pass 8–32 Hz instead of 1–40 Hz (160 runs; data caches rebuilt through MOABB 1.7.2 and checked trial by trial against the 1–40 Hz caches, correlation ≥ 0.999 after filtering; Cho2017 was downloaded again by MOABB from another mirror); on Dreyer2023, EEGNet on the three EOG channels alone and on the EEG with those channels regressed out per subject (50 runs). Manuscript title changed. S9.24. | no | no |\n"
i = t.index("\n", t.index("| 32 | 2026-12-10 |")) + 1; t = t[:i] + row + t[i:]
L, N, E = V["equal_length"], V["band_8_32"], V["eog"]; s = "## S9.24 Equal-length windows, 8–32 Hz band and EOG controls (V1.38)\n\nPost hoc (S4 row 33; `analysis/review7_v38.py`). EEGNet and CSOANet-v2, R1 and R1nc, cross-subject; Dreyer2023 with the folds of split 0 and seed 0. Intervals by test inversion, dataset × fold clusters.\n\n**Windows of equal length** (3 s; 2 s in Cho2017), starting at the cue or 1 s later.\n\n| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |\n|---|---|---|\n"
ks = [k for k in L["Dreyer2023"] if k != "n_subjects"]
for k in ks:
    f = lambda v: ci(v) if isinstance(v, dict) else f"{v:.1f} %"
    s += f"| {k} | {f(L['Lee2019-MI + Cho2017'][k])} | {f(L['Dreyer2023'][k])} |\n"
s += "\n**Band-pass 8–32 Hz** against the study's 1–40 Hz, full window.\n\n| Quantity | Lee2019-MI and Cho2017 | Dreyer2023 |\n|---|---|---|\n"
for k in [k for k in N["Dreyer2023"] if k not in ("runs", "complete_folds", "n_subjects")]:
    f = lambda v: ci(v) if isinstance(v, dict) else f"{v:.1f} %"
    s += f"| {k} | {f(N['Lee2019-MI + Cho2017'][k])} | {f(N['Dreyer2023'][k])} |\n"
s += "\n**EOG controls** (Dreyer2023, EEGNet).\n\n| Input | Recipe | Balanced accuracy, % (95 % CI) | Minus EEGNet on the EEG |\n|---|---|---|---|\n"
for tag, e in E.items():
    for r in ("R4", "R1nc", "R1"):
        if f"accuracy {r}" in e: s += f"| {tag} | {r} | {e['accuracy ' + r]['mean']:.1f} ({e['accuracy ' + r]['lo']:.1f}, {e['accuracy ' + r]['hi']:.1f}) | {ci(e[r + ': minus EEGNet on the EEG'])} |\n"
x = E["EEG with EOG regressed out"]; s += f"\nCost of the crop with the EOG regressed out: {ci(x['crop cost (R1nc - R1)'])}; with the original EEG: {ci(x['crop cost, original EEG'])}.\n\n"
s += "**Evoked response and scalp regions in Dreyer2023.** In the grand-average difference between the class-average waveforms (right minus left hand; 86 subjects; `results/review6/eog/erp_right_minus_left.csv`), the largest difference relative to its standard error over subjects was at P4 (+12.2) and P3 (−9.9), both 0.20 s after the cue; the largest value in 0.5–1 s was 4.8 and after 1 s 6.0; in the EOG channels the largest value in the first 0.5 s was 2.8. Occlusion of scalp regions on retained models (mean drop in balanced accuracy over the four corrected architectures, points): Dreyer2023, parietal 16.9, central/temporal 6.3, centro-parietal 4.7, fronto-central 3.0, frontal 2.0; Lee2019-MI, central/temporal 13.9, centro-parietal 9.1, fronto-central 7.7, parietal 7.3; Cho2017, central/temporal 11.4, fronto-central 7.1, centro-parietal 6.2, frontal 5.7.\n\n"
i = t.index("# S10 Tables moved from the main text"); t = t[:i] + s + t[i:]; open(P + "Supplementary_JNE_V1.14.md", "w", encoding="utf8").write(t); print("written")
