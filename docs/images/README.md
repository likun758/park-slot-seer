# docs/images — 文档中的图

所有图都由脚本生成，数字直接从仓库里的参考结果（`*/results/`）计算，不手工填写。`tests/test_figures.py` 会检查提交的 SVG 与脚本输出一致：改了结果或脚本后，需要重新生成。

```bash
uv run python docs/images/src/build.py          # 重新生成全部 SVG（不需要 GPU，也不需要数据集）
uv run python docs/images/src/gen_examples.py   # 示例图和 loss 曲线（需要数据集 / 训练产物）
```

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `pipeline.svg` | 核心流程：数据清洗 → SFT 三个阶段 → DPO / KTO | `src/gen_pipeline.py` |
| `architecture.svg` | 项目架构：阶段目录、执行引擎、存储 | `src/gen_architecture.py` |
| `data_cleaning.svg` | 用 stage 2 模型的错误找出错误标注 | `src/gen_analysis.py` |
| `dpo_data.svg` | DPO 偏好数据的构建 | `src/gen_analysis.py` |
| `metrics.svg` | 各阶段与商业模型的指标 | `src/gen_analysis.py` |
| `paired.svg` | 相邻阶段的逐图配对比较（McNemar） | `src/gen_analysis.py` |
| `examples/` | DPO 模型在 5 张测试图上的预测 | `src/gen_examples.py`，需要 `data/parking/` |
| `loss/` | 各阶段的训练 loss 曲线 | `src/gen_examples.py`，从 `saves/<阶段>/training_loss.png` 复制 |

`src/_svg.py` 是画图用的公共函数和配色。
