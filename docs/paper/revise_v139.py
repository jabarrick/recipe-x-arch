#!/usr/bin/env python3
"""V1.38 -> V1.39 (md) and JNE V1.27 -> V1.28: Table 5 completed (feature-map sizes and head parameters, from the model
code), Table B1 (datasets and their cues, from the dataset descriptions). Usage: python revise_v139.py md <in> <out> | xml <dir>"""
import sys, re
xml = sys.argv[1] == "xml"
CAP5_OLD = "a head that averages over time is not."
CAP5_NEW = "a head that averages over time is not. Sizes are for the Lee2019-MI input (1,000 samples); each swapped head has as many parameters as the head it replaces has in the other architecture."
H5 = ["Model", "Last feature map", "Classification head", "Head parameters", "Weights depend on time position"]
R5 = [["EEGNet-8,2", "16 maps × 31 time steps", "flatten → linear", "994", "yes"], ["ShallowConvNet(-MN)", "40 maps × 61 pooled time steps", "convolution spanning all pooled time steps (equivalent to flatten → linear)", "4,882", "yes"],
      ["MI-BMInet", "32 maps × T/64 time steps", "flatten → linear", "32 × T/64 × 2 + 2", "yes"], ["CSOANet-v2", "16 maps × 31 time steps", "global average over time and space → linear", "34", "no"],
      ["EEGNet-GAP (swapped)", "as EEGNet", "global average over time and space → linear", "34", "no"], ["CSOANet-v2-flat (swapped)", "as CSOANet-v2", "flatten → linear", "994", "yes"]]
CAPB = " Datasets as used here (left- and right-hand trials) and the form of the cue, from the dataset descriptions. PhysioNet-MI was used for pilots and post hoc runs only, at its native 160 Hz; the others were resampled to 250 Hz."
HB = ["Dataset", "Subjects", "EEG channels", "Trials per subject", "Window after the cue", "Cue"]
RB = [["Lee2019-MI", "54", "62", "200 (two sessions)", "0–4 s", "an arrow to the right or left; 4 s of imagery"], ["Cho2017", "52", "64", "200 (240 for some)", "0–3 s", "a text instruction, “left hand” or “right hand”, for 3 s"],
      ["Dreyer2023", "86", "27", "240", "0–5 s", "a visual cue for 1.25 s, then 3.75 s of visual feedback (a bar)"], ["PhysioNet-MI", "105", "64", "about 45", "0–4 s", "a target on the left or right side of the screen, until the end of the trial"]]
ADD = ("The early signal therefore differs between datasets, and a narrower band does not generally avoid it.", "The early signal therefore differs between datasets, and a narrower band does not generally avoid it. The cues differ too (Table B1): an arrow in Lee2019-MI, a text instruction in Cho2017, and a target on the left or right of the screen in PhysioNet-MI.")
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ((CAP5_OLD, CAP5_NEW), ADD): assert t.count(o) == 1, o; t = t.replace(o, n)
mdtab = lambda H, R: "| " + " | ".join(H) + " |\n|" + "---|" * len(H) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in R) + "\n"
if not xml:
    a = t.index("| Model | Last feature map |"); b = t.index("\n\n", a); t = t[:a] + mdtab(H5, R5).rstrip("\n") + t[b:]
    i = t.index("# Appendix C"); t = t[:i] + "**Table B1.**" + CAPB + "\n\n" + mdtab(HB, RB) + "\n" + t[i:]
    assert 'date: "11 December 2026"' in t; open(sys.argv[3], "w", encoding="utf8").write(t); print("ok md"); sys.exit()
def cell(s, head):
    b = '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>' if head else ""
    return f'<w:tc>{b}<w:p><w:pPr><w:pStyle w:val="IOPP-TableContent2"/><w:jc w:val="left"/></w:pPr><w:r><w:rPr><w:sz w:val="16"/></w:rPr><w:t xml:space="preserve">{s}</w:t></w:r></w:p></w:tc>'
def table(H, R, widths):
    return ('<w:tbl><w:tblPr><w:tblW w:type="pct" w:w="5000"/><w:jc w:val="start"/><w:tblBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tblBorders></w:tblPr><w:tblGrid>'
            + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid><w:tr><w:trPr><w:tblHeader w:val="true"/></w:trPr>' + "".join(cell(h, True) for h in H) + "</w:tr>" + "".join("<w:tr>" + "".join(cell(c, False) for c in r) + "</w:tr>" for r in R) + "</w:tbl>")
i5 = t.find(">Table 5.<"); a = t.find("<w:tbl>", i5); b = t.find("</w:tbl>", a) + 8; assert "EEGNet-GAP (swapped)" in t[a:b]; t = t[:a] + table(H5, R5, (1600, 1600, 2500, 1100, 1118)) + t[b:]
i2 = t.find(">Table 2.<"); ppr = re.search(r"<w:pPr>.*?</w:pPr>", t[t.rfind("<w:p>", 0, i2):t.find("</w:p>", i2)], re.S).group(0)
m = re.search(r">Appendix C\.? [^<]*<", t); assert m, "Appendix C heading"; h = t.rfind("<w:p>", 0, m.start())
t = t[:h] + f'<w:p>{ppr}<w:r><w:rPr><w:rStyle w:val="IOPP-LabelChar"/></w:rPr><w:t>Table B1.</w:t></w:r><w:r><w:t xml:space="preserve">{CAPB}</w:t></w:r></w:p>' + table(HB, RB, (1300, 800, 900, 1300, 1100, 2518)) + t[h:]
open(f, "w", encoding="utf8").write(t); print("ok xml")
