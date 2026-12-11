---
title: "Covering letter"
---

To the Editors, *Journal of Neural Engineering*

[Date of submission]

Dear Editors,

We submit the manuscript **"Is a shared training recipe neutral? An augmentation, the classification head and cue-locked signal in a preregistered comparison of motor-imagery EEG decoders"** for consideration as a **Paper** in *Journal of Neural Engineering*.

Compact motor-imagery decoders are routinely compared under one shared training recipe. In a preregistered comparison (four architectures, four recipes, 106 subjects; OSF 8st47), one of the recipes had been developed together with one of the compared models, our own. The registered analysis found that this recipe favoured that model. We traced the bias to one augmentation, a crop that shifts the signal in training only, and a second preregistered test on an independent dataset (86 subjects) confirmed it with a larger effect.

Further analyses, which were not preregistered and are reported as such, indicate how the bias arises: the crop displaces signal locked to the first second after the cue, which classifiers with a flatten head use and a global-average head largely ignores. Swapping heads between architectures moved the crop's cost with the head in three datasets and not in a fourth, and we report both. Two results may interest readers beyond this case: starting the trial window one second after the cue lowered the accuracy of a standard decoder by 7 to 18 points, and in cross-subject benchmarks the shared training run, not only the subject, is a unit of uncertainty.

**Conflict of interest.** The first author developed CSOANet (Gao and Diniz 2026, *Comput. Methods Biomech. Biomed. Eng. Imaging Vis.* 14 2684109) and the R1 training recipe evaluated in this study; the other authors were not involved in either. While preparing this study we found that the published Methods of that earlier article did not describe the training of its baselines accurately; [we have submitted a correction to that journal / a correction is in preparation — to be updated before submission] (section 5.4). The direction of the main contrast and every decision threshold were preregistered before data access, and our own model had the lowest accuracy across subjects under every recipe. We have no other competing interests.

**Preregistration, data and code.** The preregistration, its four amendments and all per-subject results are public on OSF; the code is public on GitHub and archived at Zenodo (https://doi.org/10.5281/zenodo.24891638). Deviations from the registration are listed in supplementary material S4.

**Use of generative AI.** As stated in the manuscript, an AI assistant was used to write and check scripts, to run analyses from the authors' specifications, and to draft and edit text; the authors verified the outputs and take full responsibility for the content.

**Review.** We request single-anonymous review, because the preregistration identifies the authors.

The manuscript is original, has not been published elsewhere and is not under consideration by another journal. All authors have approved the submission.

Yours sincerely,

Yu Gao (corresponding author), on behalf of all authors
Doctoral Programme in Electrical and Computer Engineering (PDEEC), Faculty of Engineering, University of Porto
Yu_Gao@alumni.baylor.edu
