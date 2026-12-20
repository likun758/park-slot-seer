# park_slot_seer：公共库与 `pss` 命令

各阶段共用的代码。`pss`（**P**ark **S**lot **S**eer）命令的入口是 [`cli.py`](cli.py)，在 `pyproject.toml` 中注册为 `pss = "park_slot_seer.cli:main"`。`uv sync` 后用 `uv run pss ...` 运行，激活 `.venv` 后可以直接写 `pss ...`。

## 命令

| 命令 | 模块 | 作用 | 需要 GPU |
|---|---|---|---|
| `pss serve <模型>` | [`serve.py`](serve.py) | 用 vLLM 部署合并后的模型（本地目录或 Hub 名称），提供 OpenAI 兼容的 API：`http://localhost:8000`，模型名 `qwen3-2b`。所有阶段都使用这里固定的推理设置 | 是 |
| `pss predict --data ... --output ...` | [`predict.py`](predict.py) | 让已部署的模型预测一个 ShareGPT 标注文件，写出 `[{"image_path", "gt", "pred"}]`，打印指标并保存为 `<output>.log` | 是（先 `serve`） |
| `pss evaluate <预测文件> [--gt ...]` | [`evaluate.py`](evaluate.py) | 对已保存的预测重新计算指标。`--gt` 按图片文件名换一套标签打分（例如用 `test_correct` 的标签给旧预测打分） | 否 |
| `pss analyze badcases <预测文件...>` | [`analysis.py`](analysis.py) | 找出面积最大的框读错的图片，输出待人工复核的清单；多个文件按图片路径去重 | 否 |
| `pss analyze errors <预测文件>` | [`analysis.py`](analysis.py) | 按错误类型统计：字符错检、内容缺失、多余字符、漏检、无中生有 | 否 |
| `pss visualize <预测文件>` | [`visualize.py`](visualize.py) | 把预测框和标注框画到图片上，默认输出到 `outputs/figures/` | 否 |

每个命令的参数见 `pss <命令> --help`。

## 模块

| 模块 | 内容 |
|---|---|
| [`cli.py`](cli.py) | `pss` 的参数解析，把子命令分发到下面的模块 |
| [`serve.py`](serve.py) | vLLM 启动参数（端口、模型名、显存、上下文长度等） |
| [`predict.py`](predict.py) | 逐张请求已部署的模型（流式），解析回答，保存预测和指标 |
| [`evaluate.py`](evaluate.py) | 复算指标；`label_map` / `relabel` 用另一套标签替换预测文件中的 `gt` |
| [`metrics.py`](metrics.py) | 指标的定义：最大框准确率（主指标）、文本和检测的 P/R、端到端（IoU ≥ 0.5 且文本一致）、完全匹配 |
| [`analysis.py`](analysis.py) | `is_badcase`（有输出且最大框读错）和错误类型的划分 |
| [`visualize.py`](visualize.py) | 画框 |
| [`io.py`](io.py) | JSON 读写、从 ShareGPT 标注和模型回答中解析车位、图片转 data URL |
| [`prompts.py`](prompts.py) | 训练和推理使用的提示词。模型是用这里的 `USER_PROMPT` 训练的，修改它会改变模型的输入分布 |

框的坐标都是 Qwen3-VL 的 0–1000 归一化坐标 `[x1, y1, x2, y2]`。

## 谁在用

| 调用方 | 使用的命令或模块 |
|---|---|
| `sft/evaluate.sh`、`dpo/evaluate.sh` | `pss predict` → `pss analyze errors` → `pss analyze badcases` |
| `sft/mine_badcases.sh` | `pss predict`、`pss analyze errors`，最后用 `pss analyze badcases` 合并训练集和增强数据的 bad case |
| `dpo/mine_hardcases.sh` | `pss predict` |
| `data/prepare_sft.py`、`data/augment_*.py`、`data/apply_corrections.py` | `io`、`prompts` |
| `dpo/build_dpo_data.py` | `analysis.is_badcase`、`io`、`prompts` |
| `eval/compare_stages.py` | `evaluate`、`metrics` |
| `eval/baseline_commercial.py` | `io`、`metrics`、`prompts` |
| `docs/images/src/gen_examples.py` | `visualize` |

`sft/`、`dpo/` 中的脚本优先使用 PATH 中的 `pss`，找不到时自动改用 `uv run pss`。
