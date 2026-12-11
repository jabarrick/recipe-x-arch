#!/usr/bin/env python3
"""V1.39 -> V1.40 (md) and JNE V1.28 -> V1.29: occlusion redone with one recipe (R1nc) for every dataset, on the registered
folds (the earlier occlusion scored the Lee2019-MI and Cho2017 models on a wrong split; S4 row 34). Figure 5 V1.2.
Usage: python revise_v140.py md <in> <out> | xml <dir>"""
import sys
xml = sys.argv[1] == "xml"
ED = [("Occlusion (Figure 5a) showed", "Occlusion of models trained under R1nc (Figure 5a) showed"),
      ("cost 16.2 points on average over the four architectures in Dreyer2023, 10.7 in PhysioNet-MI and 10.1 in Lee2019-MI; in Cho2017 the most sensitive segment was 0.5–1 s (10.4 points)",
       "cost 15.6 points on average over the four architectures in Dreyer2023, 10.7 in PhysioNet-MI and 8.4 in Lee2019-MI; in Cho2017 the most sensitive segment was 0.5–1 s (7.2 points)"),
      ("(5.3 points against 17.5–22.6)", "(6.1 points against 18.6–19.0)"),
      ("the occluded models were trained under different recipes, and occluding", "occluding"),
      ("cost 16.9 points against 6.3 for the central ones", "cost 8.6 points against 4.1 for the central ones"),
      ("(13.9 and 11.4 points)", "(6.8 and 4.0 points)"),
      ("for models trained without the crop (Dreyer2023: R4; Lee2019-MI and Cho2017: R2va, and R4 for ShallowConvNet-MN; PhysioNet-MI: R1nc)", "for models trained under R1nc"),
      ("on retained models trained without the crop, each", "on models trained under R1nc (retained; for Lee2019-MI and Cho2017, EEGNet, MI-BMInet and CSOANet-v2 were retrained, 90 runs), each"),
      ("EOG controls (to 11 Dec)", "EOG controls, occlusion under R1nc (to 11 Dec)")]
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ED: assert t.count(o) == 1, o; t = t.replace(o, n)
if not xml:
    o = "fig5_mechanism_JNE_V1.1.png"; assert t.count(o) == 1; t = t.replace(o, "fig5_mechanism_JNE_V1.2.png")
open(f if xml else sys.argv[3], "w", encoding="utf8").write(t); print("ok")
