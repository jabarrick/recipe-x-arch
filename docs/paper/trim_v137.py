#!/usr/bin/env python3
"""V1.36 -> V1.37 (md) and JNE V1.25 -> V1.26: second substantial shortening, and one sentence on PhysioNet-MI being the
dataset on which CSOANet-v2 was developed. Five references that were cited once, in one sentence of Section 2, are
dropped and the numbered list is renumbered. Usage: python trim_v137.py md <in> <out> | python trim_v137.py xml <dir>"""
import sys, re
xml = sys.argv[1] == "xml"
RELMD = "**Equal treatment outside EEG.** Elsewhere in machine learning, apparent architectural progress has shrunk once older models received the same tuning effort (Melis et al., 2018; Lucic et al., 2018; Musgrave et al., 2020), and random seeds add variance comparable to many reported differences (Henderson et al., 2018; Bouthillier et al., 2021). These studies concern unequal tuning; in our case every model is treated equally, but under a recipe developed together with one of them."
RW = [
("apparent architectural progress has shrunk", RELMD),
("With crossed subject and training-run effects, the registered tests fall to", "**Shared training runs and the R3 cell.** With crossed subject and training-run effects, the registered tests fall to χ²(3) = 29.1 and χ²(9) = 95.3 (both p < 10⁻⁵). Most of the interaction comes from one cell: CSOANet-v2's residual under R3 is −6.69, and without R3 the interaction falls to χ²(6) = 21.0 (Table 4). H2b's interval becomes (1.45, 5.63) (p = 0.002), and that of CSOANet-v2's own-recipe residual (2.44, 4.68). The raw means do not support co-adaptation, however: CSOANet-v2's best recipe was R2, not R1, and its residual under R1 is raised by its residual under R3, since residuals in a row sum to zero. With t(9) critical values for the ten clusters, only 13 of 24 H3 intervals stayed definitive, the registered change was lost, and the outcome became intermediate (Table 3, second letter)."),
("Switching off only the crop (R1nc − R1) raised every baseline", "**The crop.** Switching off only the crop (R1nc − R1) raised every baseline: EEGNet by 5.86 (3.64, 8.08), ShallowConvNet by 3.98 (2.56, 5.36) and MI-BMInet by 3.74 (2.02, 5.45). CSOANet-v2 changed by 1.07 (−0.05, 2.25). Removing the crop widened EEGNet's lead over CSOANet-v2 by 4.78 points (2.75, 7.01; logit 0.26, 0.13 to 0.39); in the crop family of five contrasts, all but CSOANet-v2's own effect (p = 0.062) survive Holm adjustment. R1nc was within 0.6 points of R4 for every registered architecture (Table 2), and the crop accounts for the one registered H3 change (EEGNet − MI-BMInet: −2.62 under R1, −0.50 under R1nc). For EEGNet and MI-BMInet, most of the harm came from moving the kept segment in time; for ShallowConvNet, about a third did (Appendix D.2). On PhysioNet-MI, removing the crop raised every architecture by 2.3–3.7 points and changed the EEGNet − CSOANet-v2 gap by 1.20 (−3.68, 6.08)."),
("remained significant with crossed effects", "**H1 and H2** remained significant with crossed effects (χ²(3) = 14.6, p = 0.002; χ²(9) = 99.5, p = 2 × 10⁻¹⁷). The interaction did not shrink, because CSOANet-v2's failure under R3 dominates it in every design (Table 4). Without R3, it fell from χ²(6) = 21.0 to 9.9 when only the crop was removed, and was 10.2 with the constraints added: the crop produced the interaction among R1, R2 and R4. With ten clusters, a non-significant test shows only that nothing was detected."),
("The crop's cost followed the head.", "**Head swap.** In the main data, the crop's cost followed the head. With a global-average head, EEGNet lost 1.90 points to the crop (1.11, 2.65) instead of 5.86, a change of −3.95 (−5.89, −2.13; p = 0.0009); with a flatten head, CSOANet-v2 lost 3.83 (2.36, 5.34) instead of 1.07, a change of +2.76 (1.94, 3.56; p = 0.0002). Both survive Holm adjustment, hold on the logit scale and point the same way in each dataset, and none of the 120 runs was flagged (Supplementary S9.18). The heads also changed accuracy without the crop: under R1nc, CSOANet-v2 reached 75.7 % with a flatten head instead of 70.2 %, and EEGNet 71.3 % with a global-average head instead of 76.5 %. Across the six models the crop's cost rose with accuracy without the crop, so the swap alone does not separate the head from how much a model learns from the part of the window that the crop moves; the window-start runs below address this."),
("the crop cost every model 1.9–5.2 points", "**Where the account did not carry over.** On PhysioNet-MI (105 subjects, two seeds; t(4) intervals), the crop's cost did not follow the head: EEGNet lost 3.68 points (1.88, 5.49) with its flatten head and 5.20 (3.50, 6.89) with a global-average head, and CSOANet-v2 2.48 (−1.39, 6.35) with its own head and 1.90 (−0.49, 4.28) with a flatten head; neither change had an interval excluding zero, and both point against the prediction. The two original models relied equally on the first segment in that dataset (Figure 5a). PhysioNet-MI is the dataset on which CSOANet-v2 was developed, which may have shaped what the model learned to use there; we cannot test this. Within subjects (Lee2019-MI; EEGNet and CSOANet-v2 under R1nc), the crop had no detectable cost and produced no asymmetry: the gap effect was −2.28 (−5.77, 1.20), an interval that excludes the cross-subject estimate of 4.78, with EEGNet at only 57 %. The head alone therefore does not determine the crop's cost (Supplementary S9.23)."),
("As registered, no: the recipe developed with our model", "As registered, no: the recipe developed with our model narrowed that model's gap to EEGNet by 3.5 points relative to a published recipe, and the interval stays clear of zero when shared training runs are taken into account. The registered interaction, however, was dominated by a different non-neutrality: a published recipe, R3, often failed to train our model. Post hoc, the narrowing came from a defect in R1, a crop that shifts the kept segment in training only; without it, the H2b contrast disappeared. The independent test confirmed both effects that concern our own model, with larger sizes. It could not show that the rest of the design is neutral, and neither could R5, a recipe developed independently of all four models, although it reproduced the corrected ordering."),
("For a failed check, the rule required one documented check", "**Baseline check.** For a failed check, the decision rules required one documented check for an implementation error and kept the implementation if none was found. ShallowConvNet missed its reference by 5.9 points; no implementation error was found, and a diagnostic run showed that the whole gap came from the max-norm constraints (74.2 % against 66.4 %; Supplementary S7.2). We kept the unconstrained definition, following the letter of a rule that defined an error too narrowly, and also because the model had performed comparably in the binary pilot, a use of the pilot the rules did not provide for (logged in Supplementary S4)."),
("R1nc for every architecture; ShallowConvNet-MN under R1, R1nc, R2, R3 and R4", "**Follow-up runs:** R1nc for every architecture; ShallowConvNet-MN under R1, R1nc, R2, R3 and R4; R1ct (the crop also applied to validation and test windows, at the middle offset); R1ns (the crop applied in place, without shifting the kept segment); and R2va (R2 with the checkpoint chosen by validation accuracy)."),
("EEGNet-GAP is EEGNet with its flatten-and-dense head replaced", "**Head swap** (S9.18, S9.23): EEGNet-GAP is EEGNet with a global average over time and a dense layer on the 16 features in place of its flatten-and-dense head; CSOANet-v2-flat is CSOANet-v2 with flatten and dense in place of its global average. Each keeps its architecture's constraints. Both were trained under R1 and R1nc on Lee2019-MI and Cho2017 (120 runs), Dreyer2023 (folds of split 0, seed 0; 40 runs) and PhysioNet-MI (two seeds; 40 runs), and all four models on windows starting 0.5 s and 1 s after the cue (Lee2019-MI and Cho2017, 480 runs; Dreyer2023, original heads, 80 runs). EEGNet and CSOANet-v2 were also run within subjects under R1nc (324 runs)."),
("on retained models trained without the crop, each 0.5-s segment", "**Occlusion and auxiliary channels** (S9.18): on retained models trained without the crop, each 0.5-s segment of the test window and each scalp region was set to zero in turn, and the drop in balanced accuracy recorded. The EOG and EMG channels of Dreyer2023 were epoched with the study's preprocessing, without re-referencing, and decoded segment by segment with a shrinkage linear discriminant."),
("the training recipe published with EEG Conformer", "**R5** (S9.20): the recipe published with EEG Conformer: Adam (learning rate 2 × 10⁻⁴, β = 0.5, 0.999), cross-entropy, batches of 100 trials plus 100 synthetic trials made by segmentation and reconstruction, and the weights of the last epoch; its 2,000 epochs were shortened to 100. It was run for the four architectures of the corrected design (120 runs)."),
("Single contrasts are tested over the 10 dataset × fold clusters", "**Wild cluster bootstrap.** Single contrasts are tested over the 10 dataset × fold clusters with Webb's six-point weights and 9,999 draws; p comes from the restricted bootstrap, and the 95 % interval is the set of values that this test does not reject. With ten clusters, the cluster-robust standard error is noisy and can fall below the subject-level one. Where it does, we also compute the interval with the subject-level standard error and t(9), and draw a conclusion only if both agree; this applied to ten contrasts and changed no conclusion (Supplementary S9.16)."),
("Exploratory contrasts are grouped by question", "**Multiplicity.** Exploratory contrasts are grouped by question, with Holm's adjustment within each family: the crop (five contrasts), ShallowConvNet's constraints (five), the remaining non-neutralities (two), the R2 checkpoint rule (one) and the head swap (two). The registered H2b is not part of any exploratory family; all contrasts are listed in Supplementary S9.22."),
("Each split gives a mean and a cluster-robust standard error", "**Independent test.** Each split gives a mean and a cluster-robust standard error over its 10 folds; the estimate is the mean over the three splits and its standard error the mean of the three standard errors, which is conservative because the splits share all subjects (t, 9 df). The registered power (0.89, 0.56 and 0.95 for HA, HB and HC) assumed the main-data effect sizes and is optimistic, because those effects were selected after the fact."),
("cell means were 58–66 %", "Within subjects (Lee2019-MI, 54 subjects, session 1 → session 2), cell means were 58–66 %, and 9 of 24 pairwise intervals were definitive (outcome intermediate). CSOANet-v2 had the highest cell mean under R1, R3 and R4, while EEGNet was lowest under three recipes (Supplementary Table S10.5). These runs used the registered R1 and the unconstrained ShallowConvNet; only EEGNet and CSOANet-v2 were rerun under R1nc (Section 4.3)."),
("Cropping validation and test windows as well (R1ct)", "Cropping validation and test windows as well (R1ct) left EEGNet, ShallowConvNet and MI-BMInet 2.1–3.3 points below R1nc, while CSOANet-v2 was unaffected. Not shifting the kept segment (R1ns) recovered 4.48 of EEGNet's 5.86 points, 2.26 of MI-BMInet's 3.74 and 1.47 of ShallowConvNet's 3.98 (Figure D1). The variants each differ from R1 in more than one respect, so they do not decompose the harm into additive parts; zero-filled samples entering the batch-normalisation statistics do not explain it (Supplementary S9.17)."),
]
ROWS = ["R1nc − R1, EEGNet", "R1nc − R1, ShallowConvNet-MN", "R1nc − R1, MI-BMInet", "R1nc − R1, CSOANet-v2", "R3 − R4, CSOANet-v2"]
SUB = [("Primary hypotheses are Holm-adjusted together; the per-architecture effects are descriptive.", "Primary hypotheses are Holm-adjusted together; effects by architecture are in Figure 7.")]
DROP = ["Dehghani, M.", "Ferrari Dacrema, M.", "Picard, D.", "Sculley, D.", "Wightman, R."]
norm = lambda s: s.replace("Supplementary S", "supplementary material S").replace("Supplementary Table S", "supplementary material table S").replace("'", "’") if xml else s
if not xml:
    L = open(sys.argv[2], encoding="utf8").read().split("\n"); n0 = sum(len(l.split()) for l in L)
    for a, new in RW:
        ix = [i for i, l in enumerate(L) if a in l]; assert len(ix) == 1, (a, len(ix)); L[ix[0]] = ("- " if L[ix[0]].startswith("- ") else "") + new
    for r in ROWS:
        ix = [i for i, l in enumerate(L) if l is not None and l.startswith("| " + r + " |")]; assert len(ix) == 1, r; L[ix[0]] = None
    for d in DROP:
        ix = [i for i, l in enumerate(L) if l is not None and l.startswith(d)]; assert len(ix) == 1, d; L[ix[0]] = None
    t = re.sub(r"\n{3,}", "\n\n", "\n".join(l for l in L if l is not None))
    for o, n in SUB: assert t.count(o) == 1, o; t = t.replace(o, n)
    body = t.split("# References")[0]
    for s in ("Dehghani", "Ferrari Dacrema", "Picard", "Sculley", "Wightman"): assert s not in body, s
    open(sys.argv[3], "w", encoding="utf8").write(t); print("words", n0, "->", len(t.split())); sys.exit()
f = sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read(); esc = lambda s: norm(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
r0 = t.find("<w:p>", t.rfind("</w:p>", 0, t.find('w:val="IOPRefs"'))); r1 = t.find("</w:p>", t.rfind('w:val="IOPRefs"')) + 6
refs = re.findall(r"<w:p>.*?</w:p>", t[r0:r1], flags=re.S); plain = [re.sub(r"<[^>]+>", "", r) for r in refs]
def num(s):
    k = [i + 1 for i, p in enumerate(plain) if p.startswith(s)]; assert len(k) == 1, (s, k); return k[0]
RWX = dict(RW); RWX["apparent architectural progress has shrunk"] = RELMD.replace("(Melis et al., 2018; Lucic et al., 2018; Musgrave et al., 2020)", f"[{num('Melis')}, {num('Lucic')}, {num('Musgrave')}]").replace("(Henderson et al., 2018; Bouthillier et al., 2021)", f"[{num('Henderson')}, {num('Bouthillier')}]")
for a, new in RWX.items():
    an = norm(a); c = [x for x in (an, a) if t.count(x) == 1]; assert c, (a, t.count(an)); i = t.find(c[0]); s = t.rfind("<w:p>", 0, i); e = t.find("</w:p>", i) + 6; old = t[s:e]
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", old, re.S).group(0); bullet = "<w:r><w:t>•</w:t><w:tab/></w:r>" if "<w:t>•</w:t>" in old else ""
    m = re.match(r"^\*\*(.+?)\*\*(.*)$", new, re.S); lead, body = (m.group(1), m.group(2)) if m else (None, new)
    t = t[:s] + f"<w:p>{ppr}{bullet}" + (f"<w:r><w:rPr><w:b/></w:rPr><w:t>{esc(lead)}</w:t></w:r>" if lead else "") + f'<w:r><w:t xml:space="preserve">{esc(body)}</w:t></w:r></w:p>' + t[e:]
for r in ROWS:
    i = t.find(">" + r + "<"); assert i > 0 and t.count(">" + r + "<") == 1, r; s = t.rfind("<w:tr>", 0, i); e = t.find("</w:tr>", i) + 7; t = t[:s] + t[e:]
for o, n in SUB: assert t.count(o) == 1, o; t = t.replace(o, n)
# renumber the references by first citation; references no longer cited are dropped
r0 = t.find("<w:p>", t.rfind("</w:p>", 0, t.find('w:val="IOPRefs"'))); r1 = t.find("</w:p>", t.rfind('w:val="IOPRefs"')) + 6; body, tail = t[:r0], t[r1:]
pat = re.compile(r"\[(\d+(?:(?:, ?|–)\d+)*)\]")
def expand(s):
    out = []
    for part in re.split(r", ?", s):
        if "–" in part: x, y = part.split("–"); out += list(range(int(x), int(y) + 1))
        else: out.append(int(part))
    return out
order = []
for m in pat.finditer(re.sub(r"<[^>]+>", "", body)):
    for k in expand(m.group(1)):
        if k not in order: order.append(k)
newn = {k: i + 1 for i, k in enumerate(order)}
def fmt(m):
    n = sorted(newn[k] for k in expand(m.group(1))); out = []; i = 0
    while i < len(n):
        j = i
        while j + 1 < len(n) and n[j + 1] == n[j] + 1: j += 1
        out.append(f"{n[i]}–{n[j]}" if j - i >= 2 else ", ".join(map(str, n[i:j + 1]))); i = j + 1
    return "[" + ", ".join(out) + "]"
body = re.sub(r"(<w:t[^>]*>)([^<]*)(</w:t>)", lambda m: m.group(1) + pat.sub(fmt, m.group(2)) + m.group(3), body)
dropped = [plain[k - 1][:28] for k in range(1, len(refs) + 1) if k not in order]
open(f, "w", encoding="utf8").write(body + "".join(refs[k - 1] for k in order) + tail); print("refs", len(refs), "->", len(order), "| dropped:", dropped)
