#!/usr/bin/env python3
"""Sixth internal review, text-only changes: Manuscript_V1.31.md -> V1.32 and JNE V1.20 (document.xml) -> V1.21.
New numbers come from analysis already in the repository (head swap on the logit scale and same-head contrasts,
per-dataset gap effects, R3 run counts). Usage: python revise_v132.py <in> <out>"""
import sys, re
C = [
("(EEGNet moved by 6.2 points across our four recipes)", "(EEGNet moved by 6.2 points across our four registered recipes, most of it, as it turned out, through one augmentation)"),
("and then the mechanism: by swapping classification heads between architectures, we show that the crop harms", "and then a post hoc account of the mechanism: swapping classification heads between two of the architectures indicates that the crop harms"),
("What generalises is the mechanism, which concerns any shift-type augmentation and any comparison between architectures with different heads, and the checks that would have found it.",
 "What may generalise is the mechanism, which we tested for one crop at one magnitude, and the checks that would have found it."),
("Scripts were written with the help of an AI coding assistant and checked by the authors",
 "Training and analysis scripts were written, and the statistical analyses run, with an AI assistant (Claude, Anthropic) from the authors' specifications; the authors checked the code and every reported number against the result files"),
("BCI Competition IV 2a (baseline check) through MOABB 1.5.0", "BCI Competition IV 2a (baseline check) through MOABB 1.5.0, the version installed at that time (Supplementary S4)"),
("is not a defect of our design and is not corrected.", "is not corrected: it arises under a published recipe, although choices of ours contribute to it (R3 was published for a different MI-BMInet configuration, and CSOANet-v2's max-norm of 0.25 is our own; Section 4.4)."),
("no registered hypothesis was supported: H1", "no registered hypothesis reached significance, H2 only narrowly: H1"),
("Two variants of the crop located most of the harm in the shift of the kept segment, not in the mismatch between training and test alone (Appendix D.2).",
 "Two variants of the crop indicate that, for EEGNet and MI-BMInet, most of the harm comes from moving the kept segment in time, which misaligns time-locked information between training and test; for ShallowConvNet, about a third does (Appendix D.2)."),
(" reversed sign on the percentage scale: −1.29", " was no longer positive. On the percentage scale it was −1.29"),
("(−0.11, 0.05; p = 0.34). The estimate is smaller than the 2-point SESOI.", "(−0.11, 0.05; p = 0.34). The registered effect disappeared; whether it changed direction depends on the scale, and the estimate is smaller than the 2-point SESOI."),
("and none of the 120 runs was flagged (Supplementary S9.18).", "and none of the 120 runs was flagged (Supplementary S9.18). On the logit scale the changes were −0.24 (−0.36, −0.12) and +0.15 (0.08, 0.23). With the same head, the crop cost the two architectures similar amounts: the costs differed by 0.83 points (−0.36, 2.03) with global-average heads and by 2.02 (0.36, 3.83) with flatten heads."),
("and EEGNet 71.3 % with a global-average head instead of 76.5 %.", "and EEGNet 71.3 % with a global-average head instead of 76.5 %. Two consequences follow. With a flatten head, CSOANet-v2 was within 0.8 points of EEGNet, so most of the accuracy difference between these two architectures in this study is a difference between heads. And across the six models the crop's cost rose with accuracy without the crop, so the swap does not separate the head itself from how much a model learns from the part of the window that the crop moves; only two of the four architectures were swapped, and only on the two main datasets."),
("was probably evoked by the cue rather than produced by imagery", "may have been evoked by the cue rather than produced by imagery, although we have not established its origin"),
("The crop's effect on the EEGNet − CSOANet-v2 gap was largest where the two differed most in early reliance (Dreyer2023: first-segment cost 19.3 against 5.3; gap effect 10.7) and smallest where they did not (PhysioNet-MI: 13.8 against 12.1; 1.2), with Lee2019-MI between (12.2 against 4.8; 5.8). With four datasets, and occlusion that creates inputs unlike any seen in training, this is a description, not a test.",
 "The crop's effect on the EEGNet − CSOANet-v2 gap followed the difference between the two models in their reliance on the most sensitive early segment: Dreyer2023 (19.3 against 5.3 points; gap effect 10.7), Lee2019-MI (12.2 against 4.8; 5.8), Cho2017, where that segment is 0.5–1 s (14.0 against 3.7; 3.7), and PhysioNet-MI (13.8 against 12.1; 1.2). This is a description, not a test: there are four datasets, the occluded models were trained under different recipes in different datasets (Figure 5), occlusion creates inputs unlike any seen in training, and occluding one segment cannot tell absent information in the others from redundant information."),
("The 10 runs that learned fully were within 0.7 points of R4 on average, so the mean contrast mixes two populations", "The 9 runs that learned fully were 1.0 points below R4 on average, so the mean contrast mixes two populations and the failure rate describes the effect better"),
("but did not show neutrality: two of the eight intervals above reach beyond the 2-point SESOI.", "but did not show neutrality: the intervals for EEGNet's change, for its difference from the other three and for the change in its lead over CSOANet-v2 all reach beyond −2 points."),
("without it, the H2b contrast reversed to −1.3 points.", "without it, the H2b contrast disappeared (−1.3 points; −0.04 on the logit scale)."),
("with larger sizes (10.7 points for the crop, 20.0 for R3)", "with larger sizes (10.7 points for the crop; under R3, 25 of 30 runs failed, against 14 of 30)"),
("The head swap turns the crop's asymmetry from a correlation into a tested mechanism: the same augmentation cost a flatten head 3.8–5.9 points and a global-average head 1.1–1.9, whichever architecture carried the head. Any augmentation that moves the signal in time relative to test (a random crop with offset, a time shift, a rearrangement of segments) is therefore not neutral between architectures with different heads, and most compact EEG decoders end in a flatten-and-dense layer.",
 "The head swap supports a mechanism for the crop's asymmetry: the same augmentation cost a flatten head 3.8–5.9 points and a global-average head 1.1–1.9, whichever of the two architectures carried the head. It is a post hoc result on two datasets, and it does not separate the head from how much a model learns from the early window (Section 4.3). We therefore offer as a hypothesis, not a finding, that augmentations which move the signal in time relative to test (a random crop with offset, a time shift, a rearrangement of segments) are not neutral between architectures with different heads. We tested one crop at one magnitude; R1nc keeps a circular shift of up to 5 samples (0.5 % of the Lee2019-MI window), under which we saw no comparable effect. Three of the four architectures compared here end in a flatten-and-dense layer."),
("Since that information was probably evoked by the cue (Section 4.3), this concerns", "If that information was evoked by the cue (Section 4.3), this concerns"),
("Only the independent test was preregistered; it confirmed two of the three effects it tested.",
 "Only the independent test was preregistered; it confirmed two of the three effects it tested. The mechanism has not been tested on data the authors had not seen, nor at any other shift magnitude. The models drew most of their information from the first second after the cue (Section 4.3), and both the 84–87 % reached on Dreyer2023 and the size of the crop's effect there rest on it; we have not established whether that information is neural or ocular, or whether the crop's effect survives without it. [W: window-start runs and the EOG check, in progress.]"),
("but single runs moved by up to 3.9 points (Appendix D.3).", "but single runs moved by up to 3.9 points (Appendix D.3). [FP32b: R1 and R1nc in full precision, in progress.]"),
(", one of them ours.", ", one of them ours. The mechanism predicts an asymmetry within subjects too; none was detected there (H2b 0.78; −3.05, 4.62, an interval that includes the cross-subject estimate), and the corrected design was not run within subjects."),
("about four validation subjects per fold;", "about four validation subjects per fold, with no sensitivity analysis (R5, which does not use the validation set to select a checkpoint, gave the same ordering);"),
("and swapping classification heads showed why it spared our model: the crop harms classifiers whose weights depend on time position.", "and swapping classification heads indicated why it spared our model: the crop harms classifiers whose weights depend on time position, a mechanism that remains to be confirmed on new data."),
("Swapping classification heads showed that the crop harms", "Swapping classification heads indicated that the crop harms"),
("without it, the contrast was −1.3 points.", "without it, the contrast disappeared (−1.3 points)."),
("and R3 cost CSOANet-v2 20.0 points more than the other architectures (14.0–26.1).", "and R3 failed to train CSOANet-v2 in 25 of 30 runs (20.0 points lost relative to the other architectures; 14.0–26.1)."),
]
MD = [
(" (DOI of all versions; version 2.0.0 has none of its own)", ""),
('date: "Manuscript V1.31 — 8 December 2026 (Braindecode cited as version 2.0.0 with the DOI of all versions; Zenodo DOI reserved)"', 'date: "8 December 2026"'),
("# Abstract\n\nCompact motor-imagery", "# Abstract\n\n**Objective.** Compact motor-imagery"),
(" EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were trained", " **Approach.** EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were trained"),
(" As registered, the recipe effect differed across architectures, mostly", " **Main results.** As registered, the recipe effect differed across architectures, mostly"),
(" Augmentations should be switched off one at a time for every compared architecture, and the training run treated", " **Significance.** Augmentations should be switched off one at a time for every compared architecture, and the training run treated"),
]
XML = [("; DOI of all versions)", ")")]
src, dst = sys.argv[1], sys.argv[2]; t = open(src, encoding="utf8").read(); xml = src.endswith(".xml"); miss = 0
def sub(t, old, new):
    global miss
    cands = [(old, new)]
    if xml:
        o, n = [s.replace("Supplementary S", "supplementary material S") for s in (old, new)]
        cands = [(o.replace("'", "’"), n.replace("'", "’")), (o, n)]
    for o, n in cands:
        if t.count(o) == 1: return t.replace(o, n)
    print("MISS", [t.count(o) for o, _ in cands], old[:80]); miss += 1; return t
for o, n in C + (XML if xml else MD): t = sub(t, o, n)
# move Table 3 (pairwise categories) in front of Section 4.2, so tables appear in the order they are cited
if xml:
    a = t.rfind("<w:p>", 0, t.find(">Table 3.<")); b = t.find("</w:tbl>", a) + len("</w:tbl>")
    blk = t[a:b]; t = t[:a] + t[b:]
    h = t.rfind("<w:p>", 0, t.find("What produced the registered effects")); t = t[:h] + blk + t[h:]
else:
    a = t.find("**Table 3.**"); b = t.find("## 4.3"); blk = t[a:b]; t = t[:a] + t[b:]
    h = t.find("## 4.2"); t = t[:h] + blk + t[h:]
open(dst, "w", encoding="utf8").write(t); print("misses", miss)
