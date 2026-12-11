# 给 C1 的说明：MI-BMInet 与 CSOANet-v2 的 int8 数值的可复现性（V1.0，2026-12-06）

整理：Claude（应 Yu Gao 的要求）。计算由 Claude 运行，Yu Gao 尚未复核。本文件是新增的未跟踪文件，没有改动任何已有稿件。

## 发生了什么

Study C3 重新量化 C1 保留的后续模型（Lee2019-MI，R2va，每个架构 15 个模型）时，float32 的准确率在四个架构上都与 C1 的 `results/exploratory_rev6/F1a_long.csv` 逐行相同；int8 的准确率在 EEGNet 和 ShallowConvNet 上几乎逐行相同，在 MI-BMInet 和 CSOANet-v2 上有一半左右的行不同。

| 架构 | 行数（被试 × 模型） | int8 与 C1 不同的行 | 均值差（复算 − C1）及 95% 区间 | 每行平均绝对差 |
|---|---|---|---|---|
| EEGNet | 162 | 2 | +0.000 [−0.009, +0.009] | 0.006 |
| ShallowConvNet | 162 | 8 | +0.006 [−0.009, +0.025] | 0.025 |
| MI-BMInet | 162 | 97 | +0.114 [−0.009, +0.253] | 0.485 |
| CSOANet-v2 | 162 | 74 | −0.034 [−0.123, +0.052] | 0.336 |

## 原因

这两个架构的 int8 图里，平均池化的核是偶数（8 和 4），输入和输出共用同一个量化尺度和零点，所以 7% 到 21% 的池化输出恰好落在两个整数码的正中间。ONNX Runtime 对这种平局的取向由浮点舍入的末位决定。校准数据只要有单精度舍入量级的差别（C1 用 float32 算增益，复算用 float64），各层的尺度就差约 10⁻⁷，平局的取向随之改变。实验上，把校准数据整体乘以 1 ± 10⁻⁶，一个 MI-BMInet 模型的 2,200 个测试试次里有 44 和 58 个预测翻转；EEGNet 是 0 和 1 个。EEGNet 的池化在浮点 ELU 之后按浮点执行，ShallowConvNet 的池化核是 75 且输入输出尺度不同，都没有这种平局。

## 对 C1 的影响

数值没有算错，均值差的区间都含 0。受影响的是可复现性的表述：这两个架构的 int8 准确率只能复现到均值约四分之一个百分点以内，不能逐被试复现。C1 里凡是涉及这两个架构、且 float32 与 int8 之差或架构之间 int8 之差小于这个量级的比较，请 C1 的作者核对一遍；这一步没有替 C1 做。

## 建议加进补充材料的一段（英文，可直接粘贴后再改）

> **Reproducibility of the int8 results for MI-BMInet and CSOANet-v2.** In the quantised graphs of these two architectures the average-pooling layers have even kernels (8 and 4) and share one scale and zero point between input and output, so that 7–21% of the pooled values fall exactly halfway between two integer codes. ONNX Runtime resolves such ties through floating-point rounding, and the outcome changes with differences in the calibration inputs at the level of single-precision rounding: a relative change of 10⁻⁶ in the calibration data altered the predicted class in up to 2.6% of the test trials of one MI-BMInet model, against at most 0.05% for EEGNet. When the retained follow-up models (Lee2019-MI, recipe R2va, 15 models per architecture) were quantised again, the float32 accuracies were reproduced exactly for all four architectures; the int8 accuracies were reproduced in 160 of 162 subject-by-model values for EEGNet and 154 of 162 for ShallowConvNet, but in only 65 of 162 for MI-BMInet and 88 of 162 for CSOANet-v2. The mean differences were +0.11 (95% CI −0.01 to +0.25) and −0.03 (−0.12 to +0.05) percentage points. The int8 accuracies of these two architectures are therefore reproducible to within about a quarter of a percentage point in the mean, not subject by subject.

数字的出处：`csoanet2026_v2_deploy\c3_phase1\r5_checks_V1.0\`（r5b.py、r5f.py、r5k.py）和《Study C3 审稿意见处理_第五轮_V1.0》第 1.2 节。
