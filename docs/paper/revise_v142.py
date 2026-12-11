#!/usr/bin/env python3
"""V1.41 -> V1.42 (md) and JNE V1.30 -> V1.31: the cue of Dreyer2023 in Table B1 and Section 4.3 as described in the
data descriptor (Dreyer et al., 2023, Run procedure). Usage: python revise_v142.py md <in> <out> | xml <dir>"""
import sys
xml = sys.argv[1] == "xml"
ED = [("a visual cue for 1.25 s, then 3.75 s of visual feedback (a bar)", "a red arrow pointing left or right for 1.25 s, then 3.75 s of visual feedback (a blue bar on the side of the task)"),
      ("an arrow in Lee2019-MI, a text instruction in Cho2017, and a target", "an arrow in Lee2019-MI and Dreyer2023, a text instruction in Cho2017, and a target")]
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ED: assert t.count(o) == 1, o; t = t.replace(o, n)
open(f if xml else sys.argv[3], "w", encoding="utf8").write(t); print("ok")
