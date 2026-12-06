# C1 静态成本表更正说明（V1.0，2026-12-06）

来源：Study C3 阶段一的对话。整理：Claude（应 Yu Gao 的要求）。以下计算由 Claude 运行，Yu Gao 尚未复核。

## 1. 错误：MI-BMInet 的 MACs 和流式内存被低估

| 输入尺寸 | 现有数值（补充材料 S5 表、表 S10.1） | 更正后 |
|---|---|---|
| 62 x 1000（Lee2019-MI） | MACs 1.985 M，stream 31.3 kB | 4.225 M，64.5 kB |
| 64 x 750（Cho2017） | MACs 1.537 M，stream 23.5 kB | 3.216 M，48.9 kB |

整窗峰值内存（91.9 / 70.4 kB）、参数量、Flash 不变。其余三个架构不受影响。

原因：CSOANet2026 仓库的 `deploy/profile_model.py` 从 `onnx.shape_inference` 读张量大小。MI-BMInet 的
temporal、sep_dw、sep_pw 三个卷积前各有一个 Pad 节点，形状推断得不出它们输出的静态形状，`dim_value` 为 0，
这三个卷积的 MACs 被记为 0，其后的张量在内存估计里也按 0 计。

证据：
- 前向钩子直接计数：62 x 1000 下卷积加全连接为 4,224,960（脚本 1,984,960）；64 x 750 下为 3,215,552（脚本 1,536,704）。
  逐层：spatial 1,984,000；temporal 2,048,000；sep_dw 64,000；sep_pw 128,000；fc 960。
- ST Edge AI Core 4.1.0 对量化图的计数：62 x 1000 下 4,261,170。
- 其余五种图形式在 13 个尺寸上，钩子计数与脚本完全相同（`results/c3_phase1/r4/mac_check_V1.0.csv`）。
- 把形状改为取自图的一次实际运行后，78 行中只有 MI-BMInet 的 13 行变化
  （脚本 `csoanet2026_v2_deploy/c3_phase1/c3_profile_fix_V1_0.py`，结果 `results/c3_phase1/r4/static_grid_250Hz_V1.2.csv`）。

受影响的文件：
- `docs/paper/JNE/Supplementary_JNE_V1.8.*`：S5 静态成本表的两行 MI-BMInet；表 S10.1 的 MI-BMInet 一行（1.99 M / 1.54 M 应为 4.22 M / 3.22 M）。
- `docs/static_cost_V1.0.csv`、`docs/static_cost_V1.1.csv`：需要在修好脚本后重新生成。
- `csoanet2026_v2_deploy/deploy/profile_model.py`：需要修（形状取自实际运行，或导出时把 padding 写进卷积）。
- 正文 `Manuscript_JNE_V1.12.md` 没有引用 MACs 数值，未见受影响之处。

对比较的影响：原表中 MI-BMInet 的 MACs 略低于 CSOANet-v2（1.99 对 2.08 M）；更正后 CSOANet-v2 约为 MI-BMInet 的一半。

## 2. 相关的第二件事：两种等价的低成本导出形式

- EEGNet 把空间卷积放到时间卷积之前（CSOANet2026 仓库的 `EEGNetSpatialFirst`）：62 x 1000 下 MACs 63.18 -> 3.18 M，峰值内存 544.9 -> 76.2 kB。
- ShallowConvNet 的时间卷积与空间卷积合并成一个卷积：157.38 -> 60.56 M，2424.3 -> 98.7 kB。
- 在 C1 保留的后续运行模型上（每个架构 90 个检查点），两种形式的 fp32 预测逐试次相同。
- S5 表和表 S10.1 目前只列了原形式；`tools/static_cost.py` 的说明却写着 "Table 9" 和 "EEGNet spatial-first"，两处都与现稿不符。
- 换成空间在前形式后，EEGNet 的整窗峰值内存与 CSOANet-v2 相同。

## 3. 已备好的草稿（未提交，原文件未动）

- `Supplementary_JNE_V1.9.md/.docx`：在 S5 表后加入“Equivalent export forms”一段和四行的表；表 S10.1 题注加一句。
- `Supplementary_JNE_V1.10.md/.docx`：在 V1.9 基础上更正 MI-BMInet 的三处数值，并加一段 “Correction” 说明。

## 4. 需要在 C1 这边决定的

1. V1.10 的更正和 V1.9 的补充是否进投稿版；措辞是否需要改。
2. S4 偏离表是否加一行（冻结后的更正）。
3. 是否知会合作者 Yimin Zhang。
4. 修 `profile_model.py`、重新生成两个 csv、改 `tools/static_cost.py` 的说明，并提交。
5. 草稿中的 int8 数值（EEGNet −0.12 到 +0.07，ShallowConvNet −0.22 到 +0.14 个百分点）来自 C3 的计算，
   详见 `results/c3_phase1/r4/`，使用前请复核。
