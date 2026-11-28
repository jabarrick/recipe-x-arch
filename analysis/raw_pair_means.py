"""Raw subject-mean pairwise differences for main-text Table 3 (manuscript V1.19).

Categories in Table 3 come from revision_v20.py (random-intercept t(9) intervals); the numbers
printed beside them are the raw means of the per-subject differences, seed-averaged, F1, float32.
Usage: python -m analysis.raw_pair_means   (run from the repository root; writes rev20/raw_pair_means.json)
"""
import argparse, itertools, json, warnings
warnings.filterwarnings("ignore")
from .revision_v19 import load, design, DESIGNS, A


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="data"); ap.add_argument("--nc", default="nc")
    ap.add_argument("--rev6", default="rev6"); ap.add_argument("--out", default="rev20/raw_pair_means.json"); o = ap.parse_args()
    g = load(argparse.Namespace(res=o.res, nc=o.nc, rev6=o.rev6)); out = {}
    for n in ("registered", "corrected"):
        spec = DESIGNS[n]; d = design(g, **spec); R = ["R1" if r == "R1nc" else r for r in spec["recipes"]]
        y = d.pivot_table(index="subject", columns=["architecture", "recipe"], values="y")
        out[n] = {f"{p} - {q}|{r}": round(float((y[(p, r)] - y[(q, r)]).mean()), 2)
                  for p, q in itertools.combinations(A, 2) for r in R}
    json.dump(out, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
