#!/usr/bin/env python3
"""V1.37 -> V1.38 (md) and JNE V1.26 -> V1.27: seventh internal review. New title; equal-length windows, EOG controls and
8-32 Hz band (analysis/review7_v38.py); evoked response and scalp regions in Dreyer2023; summary Table 6 (former
Table 6 becomes 7); wording. Usage: python revise_v138.py md <in> <out> | python revise_v138.py xml <dir>"""
import sys, re
xml = sys.argv[1] == "xml"
T0 = "Is a shared training recipe neutral? A preregistered case study of compact motor-imagery EEG decoders under four recipes"
T1 = "Is a shared training recipe neutral? An augmentation, the classification head and cue-locked signal in a preregistered comparison of motor-imagery EEG decoders"
MAIN = "As registered, the recipe effect differed across architectures, mostly because R3 often failed with CSOANet-v2, and R1 narrowed EEGNet's lead over CSOANet-v2 by 3.5 points (95% confidence interval 2.3–4.7; 1.5–5.6 with runs as clusters). Within subjects, no registered hypothesis was supported. Post hoc, the narrowing came from a crop-and-shift augmentation in R1; without it, the contrast disappeared. The second test confirmed the crop's bias (10.7 points; 7.3–14.2) and R3's failures (25 of 30 runs). Further post hoc analyses implicated the classification head and the first second after the cue. Swapping heads moved the crop's cost with the head in three of four datasets. With equally long windows starting 1 s later, the crop's cost to EEGNet fell from 4.4 to 0.2 points in the main data and from 8.8 to 1.9 in Dreyer2023, where accuracy dropped from 86% to 68%. Regressing electro-oculogram channels out of the EEG changed neither."
RW = [
("If the crop acts on early, time-locked signal", "**Window start.** If the crop acts on early, time-locked signal, its cost should fall when the window starts later. With windows starting 0.5 s and 1 s after the cue (Figure 6a), the crop's effect on the EEGNet − CSOANet-v2 gap fell from 4.78 to 2.00 (0.97, 3.06) and 0.18 (−0.91, 1.35) in the main data and from 10.86 to 2.32 (0.22, 4.24) and 2.53 (1.13, 3.98) in Dreyer2023. Those windows are also shorter, so the crop's absolute shift is smaller. With windows of equal length (3 s; 2 s in Cho2017), the crop cost EEGNet 4.37 points (2.04, 6.63) from the cue and 0.21 (−0.63, 1.14) from 1 s in the main data, and 8.82 (6.33, 11.59) and 1.91 (0.93, 2.85) in Dreyer2023; the gap effect fell from 2.56 to 0.16 (change −2.40; −4.99, 0.23) and from 4.41 to 1.57 (change −2.83; −5.57, 0.06). The content of the first second therefore matters, not only the length of the window. Three qualifications apply: the fall in the asymmetry itself is at the edge of detection; a smaller asymmetry remains in Dreyer2023 (1.57; 0.24, 2.89); and the 3-s window from the cue cost EEGNet less there than the 5-s one (8.82 against 15.23), as a smaller shift would. Accuracy fell with the first second: from 0–3 s to 1–4 s, EEGNet lost 7.07 points in the main data (3.18, 10.91) and 17.72 in Dreyer2023 (16.17, 19.38), and CSOANet-v2 4.00 and 6.88."),
("Dreyer2023 includes three EOG and two EMG channels", "**What is the early signal?** In Dreyer2023, the difference between the class-average waveforms peaked 0.20 s after the cue at the parietal electrodes, with opposite signs on the two sides (P4 +12.2 and P3 −9.9 standard errors; no later peak exceeded 6), and occluding the parietal channels cost 16.9 points against 6.3 for the central ones; in Lee2019-MI and Cho2017 the central and temporal channels mattered most (13.9 and 11.4 points). The early signal in Dreyer2023 is thus a lateralised, phase-locked parietal response, as a lateralised visual cue would evoke, not the desynchronisation over central sites that imagery produces. It is not ocular: EEGNet trained on the three EOG channels alone reached 53.9 % (50.6, 57.2), and regressing those channels out of the EEG changed neither EEGNet's accuracy (−0.01; −1.10, 1.21) nor the crop's cost (13.97 against 15.23; Figure 6b shows a linear classifier). A band-pass of 8–32 Hz did not remove it in Dreyer2023 (EEGNet 83.3 % against 85.6 %; gap effect 13.70; 10.01, 17.48) but did in the main data, where EEGNet fell by 7.24 points (3.76, 10.42) and the gap effect to 1.20 (−0.51, 2.95). The early signal therefore differs between datasets, and a narrower band does not generally avoid it."),
]
SUB = [
("; the window-start runs below address this.", "; the equal-length windows below address this."),
("The crop's effect on the EEGNet − CSOANet-v2 gap followed the difference between the two models in their reliance on the most sensitive early segment, but occlusion is only descriptive: the occluded models", "Occlusion is only descriptive: the occluded models"),
("; neither change had an interval excluding zero, and both point against the prediction.", "; neither change had an interval excluding zero, so the swap was not replicated there."),
("an interval that excludes the cross-subject estimate of 4.78, with EEGNet at only 57 %.", "an interval that excludes the cross-subject estimate of 4.78; EEGNet reached only 57 % there, so this condition can hardly test the account."),
("and the window-start runs locate the effect:", "and the window runs locate most of the effect:"),
("The EOG channels do not explain that signal, and we do not know what it is.", "In Dreyer2023 that signal is a parietal response locked to the cue and is not ocular; in the other datasets we have not identified it."),
("cannot tell a better decoder of imagery from a better detector of cue-locked activity.", "cannot tell how much of a decoder's accuracy comes from the first second."),
("were known, ; the mechanism held across subjects in three datasets but not on PhysioNet-MI or within subjects, and it has", "were known; the mechanism held across subjects in three datasets, was not replicated on PhysioNet-MI and could not be tested within subjects, and it has"),
("What the early, cue-locked signal is remains unknown; auxiliary channels were available in one dataset only.", "The early signal was characterised in one dataset only."),
("all contrasts are listed in Supplementary S9.22.", "all contrasts are listed in Supplementary S9.22. The mechanism analyses added later (window start and length, auxiliary channels, band-pass, PhysioNet-MI, within subjects) belong to no family and are unadjusted."),
("and decoded the EOG and EMG channels of Dreyer2023.", "decoded the EOG and EMG channels of Dreyer2023, and ran the further checks listed in Appendix B."),
("EEGNet and CSOANet-v2 were also run within subjects under R1nc (324 runs).", "EEGNet and CSOANet-v2 were also run within subjects under R1nc (324 runs). Three checks followed (S9.24): windows of equal length (0–3 s against 1–4 s; 0–2 s against 1–3 s in Cho2017; 320 runs); a band-pass of 8–32 Hz (160 runs); and, on Dreyer2023, EEGNet trained on the EOG channels alone and on the EEG with those channels regressed out (50 runs)."),
("PhysioNet-MI head swap, within-subject R1nc (to 10 Dec)", "PhysioNet-MI head swap, within-subject R1nc, equal-length windows, 8–32 Hz band, EOG controls (to 11 Dec)"),
("This account held across subjects in three datasets, not in a fourth and not within subjects, and was not preregistered.", "This account held across subjects in three datasets and was not replicated in a fourth; it was not preregistered."),
]
CAP = " Post hoc tests of the account of the crop's bias (cost of the crop, R1nc − R1, in points). The account predicts that the cost follows the head and falls when the first second after the cue is removed."
HEAD = ["Condition", "Head swap: change in cost (EEGNet to global average; CSOANet-v2 to flatten)", "Equal-length windows: cost to EEGNet from 0 s; from 1 s", "As predicted"]
ROWS = [["Lee2019-MI and Cho2017, across subjects", "−3.95; +2.76", "4.37; 0.21", "yes"], ["Dreyer2023, across subjects", "−9.24; +9.76", "8.82; 1.91", "yes; a smaller asymmetry remains"],
        ["PhysioNet-MI, across subjects", "+1.51; −0.59 (intervals include zero)", "not run", "not replicated"], ["Lee2019-MI, within subjects", "not run", "not run", "not testable (EEGNet at 57 %)"]]
norm = lambda s: s.replace("Supplementary S", "supplementary material S").replace("'", "’") if xml else s
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
assert t.count(T0) >= 1; t = t.replace(T0, T1); t = t.replace("Table 6", "Table 7").replace("table 6", "table 7")
def one(o, n):
    global t
    for oo, nn in ((norm(o), norm(n)), (o.replace("Supplementary S", "supplementary material S") if xml else o, norm(n))):
        if t.count(oo) == 1: t = t.replace(oo, nn); return
    raise AssertionError(o[:70])
for o, n in SUB: one(o, n)
if not xml:
    L = t.split("\n")
    for a, new in RW:
        ix = [i for i, l in enumerate(L) if a in l]; assert len(ix) == 1, a; L[ix[0]] = new
    t = "\n".join(L)
    a = t.index("**Main results.** ") + 18; b = t.index(" **Significance.**"); t = t[:a] + MAIN + t[b:]
    tab = "**Table 6.**" + CAP + "\n\n| " + " | ".join(HEAD) + " |\n|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in ROWS) + "\n\n"
    i = t.index("![**Figure 5.**"); t = t[:i] + tab + t[i:]; assert 'date: "8 December 2026"' in t; t = t.replace('date: "8 December 2026"', 'date: "11 December 2026"')
    open(sys.argv[3], "w", encoding="utf8").write(t); print("abstract words", len(t.split("# Abstract")[1].split("**Keywords")[0].replace("**", "").split())); sys.exit()
esc = lambda s: norm(s)
for a, new in RW:
    an = norm(a); i = t.find(an); assert t.count(an) == 1, a; s = t.rfind("<w:p>", 0, i); e = t.find("</w:p>", i) + 6; ppr = re.search(r"<w:pPr>.*?</w:pPr>", t[s:e], re.S).group(0)
    m = re.match(r"^\*\*(.+?)\*\*(.*)$", new, re.S); t = t[:s] + f'<w:p>{ppr}<w:r><w:rPr><w:b/></w:rPr><w:t>{esc(m.group(1))}</w:t></w:r><w:r><w:t xml:space="preserve">{esc(m.group(2))}</w:t></w:r></w:p>' + t[e:]
m = re.search(re.escape(">Main results. </w:t></w:r>") + r'<w:r>(?:<w:rPr>.*?</w:rPr>)?<w:t[^>]*>(.*?)</w:t>', t); assert m; t = t[:m.start(1)] + MAIN + t[m.end(1):]
i2 = t.find(">Table 2.<"); ppr = re.search(r"<w:pPr>.*?</w:pPr>", t[t.rfind("<w:p>", 0, i2):t.find("</w:p>", i2)], re.S).group(0)
def cell(s, head):
    b = '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>' if head else ""
    return f'<w:tc>{b}<w:p><w:pPr><w:pStyle w:val="IOPP-TableContent2"/><w:jc w:val="left"/></w:pPr><w:r><w:rPr><w:sz w:val="16"/></w:rPr><w:t xml:space="preserve">{s}</w:t></w:r></w:p></w:tc>'
tbl = (f'<w:p>{ppr}<w:r><w:rPr><w:rStyle w:val="IOPP-LabelChar"/></w:rPr><w:t>Table 6.</w:t></w:r><w:r><w:t xml:space="preserve">{CAP}</w:t></w:r></w:p>'
       '<w:tbl><w:tblPr><w:tblW w:type="pct" w:w="5000"/><w:jc w:val="start"/><w:tblBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tblBorders></w:tblPr><w:tblGrid>'
       + "".join(f'<w:gridCol w:w="{w}"/>' for w in (2100, 2300, 1900, 1618)) + '</w:tblGrid><w:tr><w:trPr><w:tblHeader w:val="true"/></w:trPr>' + "".join(cell(h, True) for h in HEAD) + "</w:tr>"
       + "".join("<w:tr>" + "".join(cell(c, False) for c in r) + "</w:tr>" for r in ROWS) + "</w:tbl>")
i5 = t.find(">Figure 5.<"); a = t.rfind("<w:p>", 0, t.rfind("<w:drawing>", 0, i5)); t = t[:a] + tbl + t[a:]
open(f, "w", encoding="utf8").write(t); print("ok")
