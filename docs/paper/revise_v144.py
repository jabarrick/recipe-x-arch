#!/usr/bin/env python3
"""V1.43 -> V1.44 (md) and JNE V1.32 -> V1.33: Zenodo record published (10.5281/zenodo.25107741); placeholder removed.
Usage: python revise_v144.py md <in> <out> | xml <dir>"""
import sys
xml = sys.argv[1] == "xml"
ED = [("The code and retained models are archived at Zenodo under the MIT licence (https://doi.org/10.5281/zenodo.24891638) [DOI reserved; the record is to be published before submission].",
       "The code, the retained models and the result tables are archived at Zenodo (https://doi.org/10.5281/zenodo.25107741; code under the MIT licence, models and result tables under CC BY 4.0).")]
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ED: assert t.count(o) == 1, o; t = t.replace(o, n)
assert "24891638" not in t and "[DOI" not in t
open(f if xml else sys.argv[3], "w", encoding="utf8").write(t); print("ok")
