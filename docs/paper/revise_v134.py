#!/usr/bin/env python3
"""V1.33 -> V1.34 (md) and JNE V1.22 -> V1.23 (document.xml): Table 5 (classification heads, from Supplementary Table
S10.6) in Section 4.3, former Table 5 renumbered 6, Figure 7 (independent test).
Usage: python revise_v134.py md <in> <out> | python revise_v134.py xml <unpacked dir>"""
import sys, re
xml = sys.argv[1] == "xml"
CAP5 = "Classification heads of the four architectures and of the two models with swapped heads (study implementations). A head whose weights depend on the time position is sensitive to where in the window a signal lies; a head that averages over time is not."
HEAD = ["Model", "Last feature map", "Classification head", "Weights depend on time position"]
ROWS = [["EEGNet-8,2", "16 maps × T/32 time steps", "flatten → linear", "yes"],
        ["ShallowConvNet(-MN)", "40 maps × pooled time steps", "convolution spanning all pooled time steps (equivalent to flatten → linear)", "yes"],
        ["MI-BMInet", "32 maps × T/64 time steps", "flatten → linear", "yes"],
        ["CSOANet-v2", "maps × remaining time steps", "global average over time and space → linear", "no"],
        ["EEGNet-GAP (swapped)", "as EEGNet", "global average over time and space → linear", "no"],
        ["CSOANet-v2-flat (swapped)", "as CSOANet-v2", "flatten → linear", "yes"]]
CAP7 = " Independent test (Dreyer2023): the estimates of Table 6 with 95 % CIs (diamonds and bars) and the three subject splits (circles). Top: the three registered hypotheses. Bottom: effects by architecture (descriptive). Shaded band: ±2-point SESOI."
if not xml:
    t = open(sys.argv[2], encoding="utf8").read(); t = t.replace("Table 5", "Table 6")
    assert t.count("(Supplementary Table S10.6)") == 1; t = t.replace("(Supplementary Table S10.6)", "(Table 5)")
    assert t.count("were supported (Table 6)") == 1; t = t.replace("were supported (Table 6)", "were supported (Table 6; Figure 7)")
    tab = "**Table 5.** " + CAP5 + "\n\n| " + " | ".join(HEAD) + " |\n|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in ROWS) + "\n\n"
    i = t.index("**Head swap.**"); t = t[:i] + tab + t[i:]
    i = t.index("# 5 Discussion"); t = t[:i] + "![**Figure 7.**" + CAP7 + "](figs/fig7_independent_JNE_V1.0.png)\n\n" + t[i:]
    open(sys.argv[3], "w", encoding="utf8").write(t); sys.exit()
d = sys.argv[2]; f = f"{d}/word/document.xml"; t = open(f, encoding="utf8").read()
t = t.replace("Table 5", "Table 6").replace("table 5", "table 6")
m = re.search(r"\((?:[Ss]upplementary[^()]{0,30})S10\.6\)", t); assert m, "S10.6"; print("replaced:", m.group(0)); t = t[:m.start()] + "(Table 5)" + t[m.end():]
assert t.count("were supported (Table 6)") == 1; t = t.replace("were supported (Table 6)", "were supported (Table 6; Figure 7)")
i2 = t.find(">Table 2.<"); cp = t[t.rfind("<w:p>", 0, i2):t.find("</w:p>", i2) + 6]; ppr = re.search(r"<w:pPr>.*?</w:pPr>", cp, re.S).group(0)
cap = f'<w:p>{ppr}<w:r><w:rPr><w:rStyle w:val="IOPP-LabelChar"/></w:rPr><w:t>Table 5.</w:t></w:r><w:r><w:t xml:space="preserve"> {CAP5}</w:t></w:r></w:p>'
def cell(s, head): 
    b = '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr>' if head else ""
    return f'<w:tc>{b}<w:p><w:pPr><w:pStyle w:val="IOPP-TableContent2"/><w:jc w:val="left"/></w:pPr><w:r><w:rPr><w:sz w:val="16"/></w:rPr><w:t xml:space="preserve">{s}</w:t></w:r></w:p></w:tc>'
grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in (1900, 1900, 2900, 1218))
tbl = ('<w:tbl><w:tblPr><w:tblW w:type="pct" w:w="5000"/><w:jc w:val="start"/><w:tblBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tblBorders></w:tblPr>'
       f'<w:tblGrid>{grid}</w:tblGrid><w:tr><w:trPr><w:tblHeader w:val="true"/></w:trPr>' + "".join(cell(h, True) for h in HEAD) + "</w:tr>" + "".join("<w:tr>" + "".join(cell(c, False) for c in r) + "</w:tr>" for r in ROWS) + "</w:tbl>")
ih = t.rfind("<w:p>", 0, t.find(">Head swap.<")); t = t[:ih] + cap + tbl + t[ih:]
i6 = t.find(">Figure 6.<"); a = t.rfind("<w:p>", 0, t.rfind("<w:drawing>", 0, i6)); b = t.rfind("<w:p>", 0, i6); fig = t[a:b]; cy0 = re.search(r'cy="(\d+)"', fig).group(1); cy = int(5495544 * 3.3 / 5.9)
fig = fig.replace('r:embed="rId22"', 'r:embed="rId23"').replace(f'cy="{cy0}"', f'cy="{cy}"').replace('id="8" name="Picture 8"', 'id="9" name="Picture 9"'); assert "rId23" in fig
cap7 = f'<w:p><w:pPr><w:pStyle w:val="IOPP-CaptionText"/><w:spacing w:before="40" w:after="200"/></w:pPr><w:r><w:rPr><w:rStyle w:val="IOPP-LabelChar"/></w:rPr><w:t>Figure 7.</w:t></w:r><w:r><w:t xml:space="preserve">{CAP7}</w:t></w:r></w:p>'
h = t.find("Discussion</w:t>"); assert h > 0 and t.count("Discussion</w:t>") == 1; h = t.rfind("<w:p>", 0, h); t = t[:h] + fig + cap7 + t[h:]
rels = f"{d}/word/_rels/document.xml.rels"; r = open(rels).read(); assert "rId23" not in r
open(rels, "w").write(r.replace("</Relationships>", '<Relationship Id="rId23" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image9.png"/></Relationships>'))
open(f, "w", encoding="utf8").write(t); print("ok")
