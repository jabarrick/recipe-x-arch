#!/usr/bin/env python3
"""V1.32 -> V1.33 (md) and JNE V1.21 -> V1.22 (document.xml): results of the runs made after the sixth internal review
(analysis/review6_v33.py), new Figure 6, redrawn Figures 5 and D1, R5 in Table 2, five new references.
Usage: python revise_v133.py md <in.md> <out.md>   |   python revise_v133.py xml <unpacked docx dir>"""
import sys, re
mode = sys.argv[1]; xml = mode == "xml"
AB = {
 "Approach": "EEGNet, ShallowConvNet, MI-BMInet and the first author's CSOANet-v2 were trained under four recipes: (R1) the recipe developed with CSOANet, which combines several augmentations with label smoothing; (R2) EEGNet's published recipe; (R3) MI-BMInet's; and (R4) R1 without augmentation or label smoothing. Data were Lee2019-MI and Cho2017 (106 subjects, cross-subject, three seeds); a second preregistered test used Dreyer2023 (86 subjects).",
 "Main results": "As registered, the recipe effect differed across architectures, mostly because R3 often failed to train CSOANet-v2, and R1 narrowed EEGNet's lead over CSOANet-v2 by 3.5 points of balanced accuracy (95% confidence interval 2.3–4.7; 1.5–5.6 with training runs as clusters). Within subjects, no registered hypothesis was supported. Post hoc, the narrowing came from a crop-and-shift augmentation in R1, applied in training only; without it, the contrast disappeared. The second test confirmed the crop's bias (10.7 points; 7.3–14.2) and R3's failures (25 of 30 runs). Swapping classification heads moved the crop's cost with the head, most strongly in Dreyer2023, where flatten heads lost 14–15 points and global-average heads 4–6. The cost came through the first second after the cue: with windows starting 1 s later, the asymmetry vanished in the main data (0.2 points; −0.9 to 1.4) and fell to 2.5 in Dreyer2023, where EEGNet's accuracy dropped from 86% to 69%. Electro-oculogram channels did not carry this early information.",
 "Significance": "A shared recipe can favour the model it was developed with through an interaction between an augmentation, the classification head and early, cue-locked signal. Augmentations should be switched off one at a time for every compared architecture, and the trial window treated as part of the recipe.",
}
P_DREYER = ("Head swap in the independent dataset.", " We repeated the swap on Dreyer2023 (folds of split 0, one seed, 40 runs; Figure 5b). The crop cost EEGNet 15.23 points (13.35, 17.19) with its flatten head and 6.00 (4.39, 7.60) with a global-average head, a change of −9.24 (−12.01, −6.78); it cost CSOANet-v2 4.37 (2.12, 6.52) with its global-average head and 14.13 (12.43, 15.84) with a flatten head, a change of +9.76 (6.24, 13.39). On the logit scale the changes were −0.76 (−0.91, −0.61) and +0.83 (0.70, 0.97). With the same head, the costs of the two architectures did not differ detectably (1.63; −0.66, 3.83 with global-average heads, and 1.10; −0.08, 2.35 with flatten heads). Accuracy without the crop followed the head as well: 85.6 % and 85.2 % for the two models with flatten heads, 74.0 % and 72.2 % for the two with global-average heads. In this dataset, the comparison between the two architectures is a comparison between their heads.")
P_WINDOW = ("Window start.", " If the crop acts on early, time-locked signal, its cost should fall when the window starts later. We retrained EEGNet and CSOANet-v2, with original and swapped heads, under R1 and R1nc on windows starting 0.5 s and 1 s after the cue (Figure 6a). In the main data, EEGNet's cost fell from 5.86 to 2.46 (1.25, 3.76) and 0.16 (−0.62, 1.06), and the crop's effect on the EEGNet − CSOANet-v2 gap from 4.78 to 2.00 (0.97, 3.06) and 0.18 (−0.91, 1.35). In Dreyer2023 (original heads), EEGNet's cost fell from 15.23 to 3.60 (2.11, 5.05) and 2.33 (1.26, 3.49), and the gap effect from 10.86 to 2.32 (0.22, 4.24) and 2.53 (1.13, 3.98). Most of the crop's bias therefore came through the first second after the cue; in Dreyer2023 a smaller bias remained. Accuracy without the crop fell too. From the full window to a start at 1 s, EEGNet lost 7.41 points in the main data (3.92, 10.87) and 16.35 in Dreyer2023 (14.38, 18.41; from 85.6 % to 69.3 %), and CSOANet-v2 3.28 (1.72, 4.87) and 6.20 (3.74, 8.67), so EEGNet's lead under R1nc shrank from 6.28 to 2.14 points (1.46, 2.97) and from 13.40 to 3.24 (1.79, 4.62). One model did not follow the pattern fully: with a flatten head, CSOANet-v2 still lost 1.24 points to the crop (0.53, 1.86) at 1 s in the main data.")
P_EOG = ("Is the early information ocular?", " Dreyer2023 includes three EOG and two EMG channels, which the study had not used. With a shrinkage linear discriminant on binned amplitudes and log-variance, trained across subjects with the folds of split 0, the first 0.5 s gave 63.1 % (60.9, 65.3) from the 27 EEG channels, 52.6 % (48.9, 56.1) from the EOG channels and 49.2 % from the EMG channels (Figure 6b); from the whole window, the EOG channels reached 52.3 % (50.3, 54.2). Later EEG segments gave 55–58 % each. Eye and muscle activity recorded by these channels therefore does not account for the early information, although a linear classifier bounds only what is linearly available. Whether that information is an evoked response to the cue or early activity related to imagery, we cannot say.")
CAP6 = ("Figure 6.", " The first second after the cue (post hoc). (a) Cost of the crop (R1nc − R1) for trial windows starting 0, 0.5 and 1 s after the cue; filled markers, flatten heads; open markers, global-average heads (wild cluster bootstrap 95 % CIs). (b) Balanced accuracy of a linear classifier trained across subjects on single 0.5-s segments of the EEG, EOG and EMG channels of Dreyer2023 (95 % CIs with folds as clusters; dotted line, chance).")
CITE = {"borra24": "Borra et al., 2024", "borra25": "Borra et al., 2025", "zhang": "Zhang, 2019", "azulay": "Azulay and Weiss, 2019", "kayhan": "Kayhan and van Gemert, 2020"}
def cite(*k): return "[" + ", ".join("@" + x for x in k) + "]" if xml else "(" + "; ".join(CITE[x] for x in k) + ")"
C = [
("and spares one that averages over time.", "and spares one that averages over time. Varying the start of the trial window shows that the harm comes through the first second after the cue."),
("compared channel-attention modules inside one base architecture under a single protocol.", "compared channel-attention modules inside one base architecture under a single protocol. SpeechBrain-MOABB " + cite("borra24") + " and a later protocol " + cite("borra25") + " also standardise hyperparameter search and evaluation over several seeds."),
("a model not compared here.", "a model not compared here. After a further internal review, we repeated the head swap on Dreyer2023, retrained on trial windows starting 0.5 s and 1 s after the cue, and decoded the EOG and EMG channels of Dreyer2023."),
("Post hoc: R1ct, R1ns, R1nc, R2va and ShallowConvNet-MN (Appendix B).", "Post hoc: R1ct, R1ns, R1nc, R2va, R5 and ShallowConvNet-MN (Appendix B)."),
("; only two of the four architectures were swapped, and only on the two main datasets.", "; only two of the four architectures were swapped."),
("(b) Cost of the crop (R1nc − R1) with the original and swapped classification heads, Lee2019-MI and Cho2017 (wild cluster bootstrap 95 % CIs).", "Shaded bands: 95 % intervals over the retained models. (b) Cost of the crop (R1nc − R1) with the original and swapped (*) classification heads, in the main datasets and in Dreyer2023 (wild cluster bootstrap 95 % CIs)."),
("Shift-type augmentation and the classification head", "The crop, the classification head and the first second"),
("It is a post hoc result on two datasets, and it does not separate the head from how much a model learns from the early window (Section 4.3). We therefore offer as a hypothesis, not a finding, that augmentations which move the signal in time relative to test (a random crop with offset, a time shift, a rearrangement of segments) are not neutral between architectures with different heads.",
 "The swap gave the same result, more than twice as large, in Dreyer2023, and the window-start runs locate the effect: the crop harms a flatten head because that head uses signal locked to the first second after the cue, which the crop displaces. Convolutional networks are known not to be invariant to translation, and their later layers can use absolute position " + cite("zhang", "azulay", "kayhan") + "; a flatten-and-dense head makes that use explicit. These results are post hoc, and they do not show that the head matters apart from that early signal. We therefore offer as a hypothesis, not a finding, that augmentations which move the signal in time relative to test (a random crop with offset, a time shift, a rearrangement of segments) are not neutral between architectures with different heads when the window contains time-locked signal."),
("If that information was evoked by the cue (Section 4.3), this concerns any decoder trained on these windows: the cross-subject accuracies of 84–87 % on Dreyer2023 partly reflect it, and the choice of trial window is itself a recipe decision that can favour some architectures.",
 "This concerns any decoder trained on such windows. Starting the window 1 s after the cue cost EEGNet 16 points on Dreyer2023 and 7 in the main data and cut its lead over CSOANet-v2 to 2–3 points, so the 84–87 % reached on Dreyer2023, and much of the difference between flatten and global-average heads, rest on the first second. The EOG channels do not explain that signal, and we do not know what it is. The trial window is therefore a recipe decision that can favour some architectures, and a benchmark that reports one window cannot tell a better decoder of imagery from a better detector of cue-locked activity."),
("we have not established whether that information is neural or ocular, or whether the crop's effect survives without it. [W: window-start runs and the EOG check, in progress.]",
 "most of the crop's effect, and much of the accuracy of the models with flatten heads, depend on it. The EOG and EMG channels of Dreyer2023 do not explain it, but we have not established what it is, and it was examined with auxiliary channels in one dataset only."),
(" [FP32b: R1 and R1nc in full precision, in progress.]", " The crop contrasts were the same in full precision on Lee2019-MI."),
("the crop harms classifiers whose weights depend on time position, a mechanism that remains to be confirmed on new data.",
 "the crop displaces signal locked to the first second after the cue, which a flatten head uses and a global-average head largely ignores. The swap gave the same result in the independent dataset, and the crop's effect faded when the window started after that second; these analyses were not preregistered."),
("as suspect when the architectures' heads differ;", "as suspect when the architectures' heads differ, and report accuracy also for a window that excludes the first second after the cue;"),
("Each keeps its architecture's constraints. Both were trained under R1 and R1nc (120 runs) and compared with the original heads.",
 "Each keeps its architecture's constraints. Both were trained under R1 and R1nc (120 runs) and compared with the original heads. Later, the swap was repeated on Dreyer2023 (folds of split 0, seed 0; 40 runs), and the four models were retrained on windows starting 0.5 s and 1 s after the cue (Lee2019-MI and Cho2017, 480 runs; Dreyer2023, original heads, 80 runs)."),
("and the drop in balanced accuracy recorded.", "and the drop in balanced accuracy recorded. The EOG and EMG channels of Dreyer2023 were epoched with the study's preprocessing, without re-referencing, and decoded segment by segment with a shrinkage linear discriminant."),
("and of CSOANet-v2 under R3 (15 runs);", "of CSOANet-v2 under R3 (15 runs), and of EEGNet and CSOANet-v2 under R1 and R1nc (60 runs);"),
("Single runs differed by up to 3.9 points of test accuracy between the two precisions.", "Single runs differed by up to 3.9 points of test accuracy between the two precisions. The crop contrasts were also unchanged: in full precision the crop cost EEGNet 6.97 points (3.68, 10.31; t(4)) against 7.92 with mixed precision, and CSOANet-v2 1.56 against 2.10; its effect on the gap between them was 5.42 (1.62, 9.27) against 5.82, and no difference between the precisions had an interval excluding zero."),
("R5, full-precision checks (to 8 Dec)", "R5, full-precision checks, window-start runs, EOG check (to 9 Dec)"),
]
def norm(s): return s.replace("Supplementary S", "supplementary material S").replace("'", "’") if xml else s
miss = 0
def sub(t, old, new):
    global miss
    for o, n in ([(norm(old), norm(new)), (old.replace("Supplementary S", "supplementary material S"), norm(new))] if xml else [(old, new)]):
        if t.count(o) == 1: return t.replace(o, n)
    print("MISS", old[:70]); miss += 1; return t

if not xml:
    t = open(sys.argv[2], encoding="utf8").read()
    for o, n in C: t = sub(t, o, n)
    for k, v in AB.items():
        nxt = {"Approach": "**Main results.**", "Main results": "**Significance.**", "Significance": "\n\n**Keywords"}[k]
        a = t.index(f"**{k}.** ") + len(f"**{k}.** "); b = t.index(nxt, a); t = t[:a] + v + (" " if k != "Significance" else "") + t[b:]
    new = "\n\n".join(f"**{a}**{b}" for a, b in (P_DREYER, P_WINDOW, P_EOG))
    a = t.index("![**Figure 5.**"); e = t.index("\n", a)
    t = t[:a] + new + "\n\n" + t[a:e] + f"\n\n![**{CAP6[0]}**{CAP6[1]}](figs/fig6_window_eog_JNE_V1.0.png)" + t[e:]
    t = t.replace("figs/fig5_mechanism_JNE_V1.0.png", "figs/fig5_mechanism_JNE_V1.1.png").replace("figs/figD1_crop_variants_JNE_V1.0.png", "figs/figD1_crop_variants_JNE_V1.1.png")
    rows = {"| | R1 | R1ct | R1ns | R1nc | R2 | R2va | R3 | R4 |": " R5 |", "|:------------------|:------|:------|:------|:------|:------|:------|:------|:------|": ":------|",
            "| EEGNet | 70.6 |": " 75.6 |", "| ShallowConvNet | 69.8 |": " — |", "| ShallowConvNet-MN | 69.7 |": " 75.3 |", "| MI-BMInet | 73.2 |": " 76.1 |", "| CSOANet-v2 | **69.1** |": " 70.2 |"}
    L = t.split("\n")
    for i, l in enumerate(L):
        for k, v in rows.items():
            if l.startswith(k): L[i] = l + v
    t = "\n".join(L)
    R = {"Bouthillier, X.": "Borra, D., Paissan, F., & Ravanelli, M. (2024). SpeechBrain-MOABB: an open-source Python library for benchmarking deep neural networks applied to EEG signals. *Computers in Biology and Medicine*, 182, 109097. https://doi.org/10.1016/j.compbiomed.2024.109097\n\nBorra, D., Magosso, E., & Ravanelli, M. (2025). A protocol for trustworthy EEG decoding with neural networks. *Neural Networks*, 182, 106847. https://doi.org/10.1016/j.neunet.2024.106847",
         "Bengio, Y., & Grandvalet": "Azulay, A., & Weiss, Y. (2019). Why do deep convolutional networks generalize so poorly to small image transformations? *Journal of Machine Learning Research*, 20(184), 1–25.",
         "Kessler, R.": "Kayhan, O. S., & van Gemert, J. C. (2020). On translation invariance in CNNs: convolutional layers can exploit absolute spatial location. In *2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 14262–14273). https://doi.org/10.1109/CVPR42600.2020.01428"}
    for anchor, entry in R.items():
        i = t.index("\n" + anchor); t = t[:i] + "\n" + entry + "\n" + t[i:]
    t = t.rstrip("\n") + "\n\nZhang, R. (2019). Making convolutional networks shift-invariant again. In *Proceedings of the 36th International Conference on Machine Learning*, Proceedings of Machine Learning Research, 97, 7324–7334.\n"
    open(sys.argv[3], "w", encoding="utf8").write(t); print("misses", miss); sys.exit()

# ------------------------------------------------------------------ docx
d = sys.argv[2]; f = f"{d}/word/document.xml"; t = open(f, encoding="utf8").read()
esc = lambda s: norm(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
for o, n in C: t = sub(t, o, n)
for k, v in AB.items():
    m = re.search(re.escape(f">{k}. </w:t></w:r>") + r'<w:r>(?:<w:rPr>.*?</w:rPr>)?<w:t[^>]*>(.*?)</w:t>', t); assert m, k
    t = t[:m.start(1)] + esc(v).replace("’", "'") + t[m.end(1):]
par = lambda lead, body: f'<w:p><w:pPr><w:pStyle w:val="IOPP-maintext"/></w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t>{esc(lead)}</w:t></w:r><w:r><w:t xml:space="preserve">{esc(body)}</w:t></w:r></w:p>'
i5 = t.find(">Figure 5.<"); a = t.rfind("<w:p>", 0, t.rfind("<w:drawing>", 0, i5)); cap_s = t.rfind("<w:p>", 0, i5); cap_e = t.find("</w:p>", i5) + 6
fig5 = t[a:cap_s]; cy = int(5495544 * 2.9 / 5.9)
fig6 = fig5.replace('r:embed="rId20"', 'r:embed="rId22"').replace('cy="5004816"', f'cy="{cy}"').replace('id="5" name="Picture 5"', 'id="8" name="Picture 8"')
assert 'rId22' in fig6 and str(cy) in fig6
cap6 = f'<w:p><w:pPr><w:pStyle w:val="IOPP-CaptionText"/><w:spacing w:before="40" w:after="200"/></w:pPr><w:r><w:rPr><w:rStyle w:val="IOPP-LabelChar"/></w:rPr><w:t>{CAP6[0]}</w:t></w:r><w:r><w:t xml:space="preserve">{esc(CAP6[1])}</w:t></w:r></w:p>'
t = t[:a] + par(*P_DREYER) + par(*P_WINDOW) + par(*P_EOG) + t[a:cap_e] + fig6 + cap6 + t[cap_e:]
rels = f"{d}/word/_rels/document.xml.rels"; r = open(rels).read(); assert "rId22" not in r
open(rels, "w").write(r.replace("</Relationships>", '<Relationship Id="rId22" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image8.png"/></Relationships>'))
# Table 2: R5 column
i2 = t.find(">Table 2.<"); a = t.find("<w:tbl>", i2); b = t.find("</w:tbl>", a) + 8; tb = t[a:b]
tb = tb.replace('<w:gridCol w:w="739"/>' * 8, '<w:gridCol w:w="657"/>' * 9); vals = ["R5", "75.6", "—", "75.3", "76.1", "70.2"]; rows = re.findall(r"<w:tr>.*?</w:tr>", tb, flags=re.S); assert len(rows) == 6, len(rows)
for row, v in zip(rows, vals):
    cells = re.findall(r"<w:tc>.*?</w:tc>", row, flags=re.S); last = cells[-1]; new = re.sub(r"(<w:t[^>]*>)[^<]*(</w:t>)", lambda m: m.group(1) + v + m.group(2), last, count=1)
    new = new.replace("<w:b/>", ""); tb = tb.replace(row, row.replace(last + "</w:tr>", last + new + "</w:tr>"))
t = t[:a] + tb + t[b:]
# references: renumber by first citation, insert the new entries
it = lambda s: f'<w:r><w:rPr><w:i/></w:rPr><w:t>{s}</w:t></w:r>'; bo = lambda s: f'<w:r><w:rPr><w:b/></w:rPr><w:t>{s}</w:t></w:r>'; tx = lambda s: f'<w:r><w:t xml:space="preserve">{esc(s)}</w:t></w:r>'
ref = lambda body: '<w:p><w:pPr><w:pStyle w:val="IOPRefs"/><w:tabs><w:tab w:pos="539" w:val="left"/></w:tabs><w:ind w:left="539" w:hanging="539"/></w:pPr>' + body + '</w:p>'
NEW = {"borra24": ref(tx("Borra D, Paissan F and Ravanelli M 2024 SpeechBrain-MOABB: an open-source Python library for benchmarking deep neural networks applied to EEG signals ") + it("Comput. Biol. Med.") + tx(" ") + bo("182") + tx(" 109097 (https://doi.org/10.1016/j.compbiomed.2024.109097)")),
       "borra25": ref(tx("Borra D, Magosso E and Ravanelli M 2025 A protocol for trustworthy EEG decoding with neural networks ") + it("Neural Netw.") + tx(" ") + bo("182") + tx(" 106847 (https://doi.org/10.1016/j.neunet.2024.106847)")),
       "zhang": ref(tx("Zhang R 2019 Making convolutional networks shift-invariant again ") + it("Proc. 36th Int. Conf. on Machine Learning") + tx(" (Proc. Machine Learning Research vol 97) pp 7324–34")),
       "azulay": ref(tx("Azulay A and Weiss Y 2019 Why do deep convolutional networks generalize so poorly to small image transformations? ") + it("J. Mach. Learn. Res.") + tx(" ") + bo("20") + tx("(184) 1–25")),
       "kayhan": ref(tx("Kayhan O S and van Gemert J C 2020 On translation invariance in CNNs: convolutional layers can exploit absolute spatial location ") + it("2020 IEEE/CVF Conf. on Computer Vision and Pattern Recognition (CVPR)") + tx(" pp 14262–73 (https://doi.org/10.1109/CVPR42600.2020.01428)"))}
r0 = t.find("<w:p>", t.rfind("</w:p>", 0, t.find('w:val="IOPRefs"')))  # start of first reference paragraph
r1 = t.rfind("</w:p>", 0, len(t)); r1 = t.find("</w:p>", t.rfind('w:val="IOPRefs"')) + 6
body, refs, tail = t[:r0], re.findall(r"<w:p>.*?</w:p>", t[r0:r1], flags=re.S), t[r1:]; assert len(refs) == 37, len(refs)
pat = re.compile(r"\[((?:\d+|@\w+)(?:(?:, ?|–)(?:\d+|@\w+))*)\]")
def expand(s):
    out = []
    for part in re.split(r", ?", s):
        if "–" in part: x, y = part.split("–"); out += [str(k) for k in range(int(x), int(y) + 1)]
        else: out.append(part)
    return out
order = []
for m in pat.finditer(re.sub(r"<[^>]+>", "", body)):
    for k in expand(m.group(1)):
        if k not in order: order.append(k)
assert len([k for k in order if k.startswith("@")]) == 5 and len(order) == 42, (len(order), order)
num = {k: i + 1 for i, k in enumerate(order)}
def fmt(m):
    n = sorted(num[k] for k in expand(m.group(1))); out = []; i = 0
    while i < len(n):
        j = i
        while j + 1 < len(n) and n[j + 1] == n[j] + 1: j += 1
        out.append(f"{n[i]}–{n[j]}" if j - i >= 2 else ", ".join(str(x) for x in n[i:j + 1])); i = j + 1
    return "[" + ", ".join(out) + "]"
body = re.sub(r"(<w:t[^>]*>)([^<]*)(</w:t>)", lambda m: m.group(1) + pat.sub(fmt, m.group(2)) + m.group(3), body)
newrefs = [NEW[k[1:]] if k.startswith("@") else refs[int(k) - 1] for k in order]
t = body + "".join(newrefs) + tail; assert "@" not in re.sub(r"<[^>]+>", "", body).replace("Gao@", "")
open(f, "w", encoding="utf8").write(t); print("misses", miss, "| refs", len(newrefs), "| new numbers", {k: num[k] for k in order if k.startswith("@")})
