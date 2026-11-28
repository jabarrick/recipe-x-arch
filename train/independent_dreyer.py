#!/usr/bin/env python3
"""Independent preregistered test (OSF 8st47, Amendment 4; supersedes the design of Amendment 3 before any download).
Dreyer2023 (MOABB 1.7.2), left vs right hand MI.

Frozen together with analysis/independent_analysis.py BEFORE the dataset is downloaded.
Uses the frozen confirmatory driver unchanged, with:
  - unit "IND" = Dreyer2023, cross-subject, 10 folds, 10 % validation subjects;
  - three subject splits (split seeds 0, 1, 2), one training seed per split (equal to the split seed);
  - nominal 240 trials per subject for the registered 80 % exclusion rule;
  - architectures EEGNet, ShallowConvNet-MN (reference max-norm constraints), MI-BMInet, CSOANet-v2;
  - recipes R1, R1nc (R1 without cropping), R2, R3 and R4;
  - every trained model saved under <out>/models/.
One call per split; outputs go to results/independent/split<S>/IND_long.csv:
  python -m train.independent_dreyer --csoanet-root ..\\csoanet2026_v2_deploy --unit IND --split-seed 0 --seeds 0 ^
         --out results\\independent\\split0 --archs EEGNet ShallowConvNet-MN MI-BMInet CSOANet-v2 --recipes R1 R1nc R2 R3 R4
  (and --split-seed 1 --seeds 1 --out ...split1; --split-seed 2 --seeds 2 --out ...split2)
Dry run before download (pilot cache, no confirmatory data): add --pilot-dryrun --max-subjects 20 --epochs 2.
"""
import sys
import numpy as np
from train import explore_rev6 as E          # registers R1nc and ShallowConvNet-MN, model saving, cache redirect
from train import confirmatory as K

N_FOLDS = 10
K.UNITS["IND"] = ("Dreyer2023", "cross-subject")
K.NOMINAL_TRIALS = 240
K.load_unit = E._load                        # IND has its own cache in --out (no confirmatory cache)


def _pop_split_seed(argv):
    if "--split-seed" in argv:
        i = argv.index("--split-seed"); s = int(argv[i + 1]); del argv[i:i + 2]; return s
    return 0


SPLIT_SEED = _pop_split_seed(sys.argv)


def folds(g, sess, protocol, val_frac, split_seed=None):
    split_seed = SPLIT_SEED if split_seed is None else split_seed
    subs = np.unique(g); rng = np.random.default_rng(split_seed); rng.shuffle(subs)
    for k, test in enumerate(np.array_split(subs, N_FOLDS)):
        rest = np.setdiff1d(subs, test); rest = rest[rng.permutation(len(rest))]
        n_val = max(1, int(round(len(rest) * val_frac)))
        tr_s, va_s = rest[n_val:], rest[:n_val]
        yield k, *(np.flatnonzero(np.isin(g, x)) for x in (tr_s, va_s, test)), test


K.folds = folds

if __name__ == "__main__":
    if "--stage" not in sys.argv:
        sys.argv += ["--stage", "recipes"]
    print(f"split seed {SPLIT_SEED}")
    K.main()
