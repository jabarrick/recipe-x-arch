#!/usr/bin/env python3
"""V1.42 -> V1.43 (md) and JNE V1.31 -> V1.32: CRediT roles of the co-authors as confirmed by the first author
(validation removed). Usage: python revise_v143.py md <in> <out> | xml <dir>"""
import sys
xml = sys.argv[1] == "xml"
ED = [("Yimin Zhang: validation, writing — review and editing. Ricardo P. M. Cruz: validation, writing — review and editing, supervision.",
       "Yimin Zhang: writing — review and editing. Ricardo P. M. Cruz: writing — review and editing, supervision.")]
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ED: assert t.count(o) == 1, o; t = t.replace(o, n)
open(f if xml else sys.argv[3], "w", encoding="utf8").write(t); print("ok")
