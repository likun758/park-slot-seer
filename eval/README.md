# ④ 整体评测与分析

本目录汇总各阶段和商业模型在**同一套标签**上的表现，并给出整个项目的结论。各阶段自己的评测和分析放在 [`sft/`](../sft/) 和 [`dpo/`](../dpo/) 目录下。

| 文件 | 作用 |
|---|---|
| [`compare_stages.py`](compare_stages.py) | 把所有模型分别在两套测试标签上打分，生成 [`results/summary.md`](results/summary.md) |
| [`baseline_commercial.py`](baseline_commercial.py) | 测试 Qwen、Doubao、Gemini 的零样本基线，结果在 `results/baselines/` |
| [`make_figures.py`](make_figures.py) | 重新生成 `docs/images/` 中的示例图和 loss 曲线 |

```bash
uv run python eval/compare_stages.py                 # 汇总参考结果（不需要 GPU，也不需要下载数据）
uv run python eval/compare_stages.py --runs outputs  # 汇总自己复现的结果
uv sync --extra baseline && cp .env.example .env     # 填好 key 后：
uv run python eval/baseline_commercial.py --provider gemini
```

## 评测指标

测试集 500 张图，坐标统一归一化到 0–1000。各项指标的定义见 [`src/park_slot_seer/metrics.py`](../src/park_slot_seer/metrics.py)：

| 指标 | 定义 |
|---|---|
| **最大框准确率**（主指标） | 面积最大的预测框，其文本属于该图的真值即算正确；预测与真值都为空也算正确。这个框通常是离车最近的车位 |
| 文本 P/R/F1 | 预测文本出现在真值中即算正确，不做一一匹配 |
| 检测 P/R/F1 | 与任一真值框的 IoU ≥ 0.5 即算正确 |
| 端到端 P/R/F1 | 一一匹配，要求 IoU ≥ 0.5 且文本完全一致 |
| 整图全对率 | 所有预测与真值恰好一一匹配 |

![评测指标示意](../docs/images/metrics.svg)

## 结果

| 模型 | 最大框准确率（`test`） | 最大框准确率（`test_correct`） | 文本 F1 | 检测 F1 | 端到端 F1 | 整图全对 |
|---|---|---|---|---|---|---|
| 1 SFT，只训 LM（`lm`） | 74.0 | **74.8** | 0.699 | 0.882 | 0.667 | 65.6 |
| 2 + 解冻 ViT（`enable_vit`） | 87.0 | **88.8** | 0.863 | 0.939 | 0.838 | 81.4 |
| 3 + 修正后训练标签（`enable_vit_correct`） | 86.2 | **88.4** | 0.846 | 0.944 | 0.822 | 80.6 |
| 4a DPO（基于 3） | 87.0 | **89.2** | 0.851 | 0.941 | 0.829 | 80.6 |
| 4b KTO（基于 3） | 87.2 | **89.2** | 0.849 | 0.939 | 0.827 | 80.6 |
| Qwen3-VL-Plus（零样本） | 75.4 | 76.0 | 0.684 | 0.788 | 0.628 | 56.4 |
| Doubao-Seed-2.0-Lite（零样本） | 74.0 | 74.6 | 0.684 | 0.785 | 0.626 | 56.0 |
| Gemini-3-Flash-Preview（零样本） | 77.8 | 78.0 | 0.691 | 0.337 | 0.266 | 35.4 |

表中数据由 `compare_stages.py` 生成，测试会检查 `results/summary.md` 与脚本输出保持一致。F1 和整图全对两列使用 `test_correct` 标签。

推理速度（vLLM，单卡，2B 模型）：首 token 约 80 ms，生成速度约 135 token/s（见 [`dpo/results/dpo/test_correct.log`](../dpo/results/dpo/test_correct.log)）。

## 逐图配对比较

所有模型都在同样的 500 张图上评测，所以比较两个模型时，应该看结果发生变化的那些图：之前错、之后对的是“改对”，反之是“改错”，再用 McNemar 检验判断差异是否显著。数字由 `compare_stages.py` 生成，见 [`results/summary.md`](results/summary.md#paired-comparison-largest-box-accuracy-test_correct)。

![逐图配对比较](../docs/images/paired.svg)

## 结论

1. **唯一确定的提升来自解冻视觉编码器（+14 pp）。**79 张改对、9 张改错，p < 0.001。只训语言模型时，反复调参也只能到 74.8%。
2. **阶段 2、3、4 之间的差距都不显著。**单个准确率在 89% 附近的标准误约为 ±1.4 pp（1 张图 = 0.2 pp）。逐图看，DPO 相对基座改对 4 张、改错 0 张（p = 0.12），KTO 改对 5 张、改错 1 张（p = 0.22）：方向一致，但样本太少，不能当作显著提升。
3. **发布的 DPO 模型不是每项指标都最好。**它只在最大框准确率上最高；端到端 F1（0.838）和整图全对率（81.4%）最高的是阶段 2 `enable_vit`。
4. **修正训练标签没有带来可测量的提升。**最初记录的“修正数据带来 87.0 → 88.4”，全部来自测试标签的修正：同一个模型（stage 2）换用修正后的测试标签，从 87.0 涨到 88.8；用同一套标签比较，stage 3 与 stage 2 相差 −2 张（13 张改对、15 张改错，p = 0.85）。修正训练标签的作用在于让难样本挖掘更干净（见 [`sft/`](../sft/README.md#阶段-3-enable_vit_correct用修正后的标签训练)）。
5. **单次训练的波动不小。**每个阶段都只训练了一次。只换训练标签重训，就有 28 张图的结果翻转。要确认阶段之间 1 pp 以内的差异，需要用多个随机种子重复训练。
6. **DPO 数据有已知问题。**140 对增强样本的过滤条件写反，等于在教模型少报车位，所以 DPO 的“漏检增加”不能全部解读为学会了不答（见 [`dpo/`](../dpo/README.md#发布版-train_dpojson-的已知问题)）。
7. **对比时必须使用同一套测试标签。**这也是本目录要用两套标签分别打分的原因。

## 商业模型基线

- 三个模型的零样本准确率都低于 80%。在私有的垂直数据上，2B 小模型经过后训练就能明显超过它们。
- 它们的准确率不足以承担自动标注，数据仍然需要人工标注和质检。
- **注意**：基线使用的 prompt 要求输出 `<bbox>x1 y1 x2 y2</bbox>` 字符串，与微调模型的 prompt 不同，也没有说明坐标系。Gemini 的框明显不在 0–1000 坐标系中（检测 F1 只有 0.34）。所以框级指标只能作为参考，以文本为基础的最大框准确率才是更公平的对比。
- 当时通过第三方 API 中转调用；脚本中的 endpoint 已改为通过 `.env` 配置。
