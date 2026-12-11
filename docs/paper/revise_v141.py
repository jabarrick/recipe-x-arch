#!/usr/bin/env python3
"""V1.40 -> V1.41 (md) and JNE V1.29 -> V1.30: HEADS affiliation removed; correction to the earlier article stated as
submitted; AI-use statement confirmed by all authors (placeholder removed). Usage: python revise_v141.py md <in> <out> | xml <dir>"""
import sys
xml = sys.argv[1] == "xml"
ED = [("we are preparing a correction to that journal.", "we have submitted a correction to that journal."),
      (" [To be confirmed by all authors.]", "")]
MD = [("; Doctoral Programme in Health Data Science (HEADS), Faculty of Medicine, University of Porto)", ")")]
S = '<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>%s</w:t></w:r>'
XM = [(S % "1,2,*", S % "1,*"),
      ('<w:p><w:pPr><w:pStyle w:val="IOPP-affiliation"/></w:pPr>' + S % "2" + '<w:r><w:t xml:space="preserve"> Doctoral Programme in Health Data Science (HEADS), Faculty of Medicine, University of Porto, Porto, Portugal</w:t></w:r></w:p>', ""),
      (' and Ricardo P. M. Cruz</w:t></w:r>' + S % "3", ' and Ricardo P. M. Cruz</w:t></w:r>' + S % "2"),
      (S % "3" + '<w:r><w:t xml:space="preserve"> INESC TEC,', S % "2" + '<w:r><w:t xml:space="preserve"> INESC TEC,')]
f = sys.argv[2] if not xml else sys.argv[2] + "/word/document.xml"; t = open(f, encoding="utf8").read()
for o, n in ED + (XM if xml else MD): assert t.count(o) == 1, o[:80]; t = t.replace(o, n)
assert "HEADS" not in t and "Health Data Science" not in t
open(f if xml else sys.argv[3], "w", encoding="utf8").write(t); print("ok")
