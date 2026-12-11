#!/usr/bin/env python3
"""V1.35 -> V1.36 (md) and JNE V1.24 -> V1.25: head swap on PhysioNet-MI and within-subject R1nc
(analysis/review6b_v36.py). Usage: python revise_v136.py md <in> <out> | python revise_v136.py xml <dir>"""
import sys, re
xml = sys.argv[1] == "xml"
NEW = ("Where the account did not carry over.", " On PhysioNet-MI (105 subjects, two seeds; t(4) intervals over five folds), the crop cost every model 1.9–5.2 points and its cost did not follow the head: EEGNet lost 3.68 points (1.88, 5.49) with its flatten head and 5.20 (3.50, 6.89) with a global-average head, and CSOANet-v2 2.48 (−1.39, 6.35) with its global-average head and 1.90 (−0.49, 4.28) with a flatten head. Neither change had an interval excluding zero (+1.51; −0.90, 3.93, and −0.59; −5.21, 4.04), and both point against the prediction. This agrees with the occlusion result that the two original models relied equally on the first segment in that dataset (Figure 5a), and it shows that the head alone does not determine the crop's cost. Within subjects (Lee2019-MI; EEGNet and CSOANet-v2 under R1nc, 324 runs), removing the crop changed EEGNet by −1.07 points (−4.68, 2.55) and CSOANet-v2 by +1.22 (−0.21, 2.64), a gap effect of −2.28 (−5.77, 1.20), an interval that excludes the cross-subject estimate of 4.78. Within subjects, where EEGNet reached only 57 %, the crop thus had no detectable cost and produced no asymmetry.")
C = [
("then indicated the mechanism: the crop displaces", "then indicated the mechanism, in three of the four datasets we examined: the crop displaces"),
("which the crop displaces. Convolutional networks", "which the crop displaces. The account is incomplete: on PhysioNet-MI the swap did not move the crop's cost, and within subjects the crop had no detectable cost (Section 4.3). Convolutional networks"),
("and the mechanism has not been tested on data the authors had not seen, nor at any other shift magnitude.", "; the mechanism held across subjects in three datasets but not on PhysioNet-MI or within subjects, and it has not been tested on data the authors had not seen, nor at any other shift magnitude."),
(" Within subjects no asymmetry was detected (H2b 0.78; −3.05, 4.62), and the corrected design was not run there.", " Within subjects, only EEGNet and CSOANet-v2 were run without the crop."),
("which a flatten head uses and a global-average head largely ignores. The neutrality", "which a flatten head uses and a global-average head largely ignores. This account held across subjects in three datasets, not in a fourth and not within subjects, and was not preregistered. The neutrality"),
("Dreyer2023, original heads, 80 runs).", "Dreyer2023, original heads, 80 runs), and the swap was run on PhysioNet-MI (two seeds, 40 runs). EEGNet and CSOANet-v2 were also run within subjects under R1nc (324 runs)."),
("window-start runs, EOG check (to 9 Dec)", "window-start runs, EOG check, PhysioNet-MI head swap, within-subject R1nc (to 10 Dec)"),
("and were not repeated with the corrected design.", "and were not repeated with the corrected design, except for EEGNet and CSOANet-v2 under R1nc (Section 4.3)."),
("Swapping classification heads moved the crop's cost with the head, most strongly in Dreyer2023, where flatten heads lost 14–15 points and global-average heads 4–6.", "Swapping classification heads moved the crop's cost with the head in three datasets (in Dreyer2023, flatten heads lost 14–15 points, global-average heads 4–6) but not in a fourth."),
("Post hoc, the narrowing came from a crop-and-shift augmentation in R1, applied in training only; without it, the contrast disappeared.", "Post hoc, the narrowing came from a crop-and-shift augmentation in R1; without it, the contrast disappeared."),
]
norm = lambda s: s.replace("'", "’") if xml else s
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in C:
    done = False
    for oo, nn in ((norm(o), norm(n)), (o, n)):
        if t.count(oo) == 1: t = t.replace(oo, nn); done = True; break
    assert done, o[:60]
if xml:
    esc = lambda s: norm(s); i5 = t.find(">Figure 5.<"); a = t.rfind("<w:p>", 0, t.rfind("<w:drawing>", 0, i5))
    t = t[:a] + f'<w:p><w:pPr><w:pStyle w:val="IOPP-maintext"/></w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t>{NEW[0]}</w:t></w:r><w:r><w:t xml:space="preserve">{esc(NEW[1])}</w:t></w:r></w:p>' + t[a:]
    open(f, "w", encoding="utf8").write(t)
else:
    a = t.index("![**Figure 5.**"); t = t[:a] + f"**{NEW[0]}**{NEW[1]}\n\n" + t[a:]; open(sys.argv[3], "w", encoding="utf8").write(t)
print("ok")
