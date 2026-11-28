"""Family-wise Holm adjustment of the exploratory contrasts (manuscript V1.19, Section 3.3).

Reads the contrasts computed by revision_v19.py (rev19/revision_v19.json, key "exploratory")
and revision_v20.py (rev20/revision_v20.json, key "contrasts"); no new estimation.
Families, fixed by question:
  crop       R1nc - R1 for each architecture and the EEGNet - CSOANet-v2 gap change (5)
  maxnorm    ShallowConvNet-MN - ShallowConvNet under each recipe (5)
  remaining  HB-type and HC-type contrasts of the corrected design (2)
  R2va       R2va - R2, mean of the four architectures (1)
Crop variants (R1ct, R1ns) and per-architecture R2va effects are descriptive: intervals only.
The registered H2b is not part of any family.
Usage: python -m analysis.families_v21 --rev19 rev19/revision_v19.json --rev20 rev20/revision_v20.json --out rev20/families_v21.json
"""
import argparse, json

A = ["EEGNet", "ShallowConvNet", "MI-BMInet", "CSOANet-v2"]
FAMILIES = {
    "crop": [f"R1nc-R1 | {a}" for a in A] + ["EEGNet-CSOANet-v2 gap: R1nc minus R1"],
    "maxnorm": [f"ShallowConvNet-MN - ShallowConvNet | {r}" for r in ["R1", "R1nc", "R2", "R3", "R4"]],
    "remaining": ["HB-type: ShallowConvNet-MN (R1nc - R4) minus mean of others",
                  "HC-type: CSOANet-v2 (R3 - R4) minus mean of others"],
    "R2va": ["R2va-R2 | mean of four"],
}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); out = [0.0] * m; run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rev19", required=True); ap.add_argument("--rev20", required=True)
    ap.add_argument("--out", required=True); o = ap.parse_args()
    src = dict(json.load(open(o.rev19))["exploratory"]); src.update(json.load(open(o.rev20))["contrasts"])
    res = {}
    for fam, keys in FAMILIES.items():
        adj = holm([src[k]["p"] for k in keys])
        for k, pa in zip(keys, adj):
            res[k] = dict(src[k]); res[k]["family"] = fam; res[k]["p_holm_family"] = round(pa, 4)
    json.dump(res, open(o.out, "w"), indent=1)
    for k, v in res.items():
        print(f"{v['family']:9s} {k:62s} {v['mean']:+6.2f}  p={v['p']:.4f}  Holm={v['p_holm_family']:.4f}")


if __name__ == "__main__":
    main()
