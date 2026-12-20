# park_slot_seer：公共库与 `pss` 命令

各阶段共用的代码。`pss`（**P**ark **S**lot **S**eer）命令的入口是 [`cli.py`](cli.py)，在 `pyproject.toml` 中注册为 `pss = "park_slot_seer.cli:main"`。`uv sync` 后用 `uv run pss ...` 运行，激活 `.venv` 后可以直接写 `pss ...`。

命令一览（作用、是否需要 GPU）见项目 README 的 [`pss` 命令](../../README.md#pss-命令)；各命令的参数见 `pss <命令> --help`。

## 模块

| 模块 | 内容 |
|---|---|
| [`cli.py`](cli.py) | `pss` 的参数解析，把子命令分发到下面的模块 |
| [`serve.py`](serve.py) | `pss serve`：用 vLLM 部署合并后的模型（本地目录或 Hub 名称），API 在 `http://localhost:8000`，模型名 `qwen3-2b`。所有阶段都使用这里固定的启动参数（显存、上下文长度等） |
| [`predict.py`](predict.py) | `pss predict`：逐张请求已部署的模型（流式），写出 `[{"image_path", "gt", "pred"}]`，打印指标并保存为 `<output>.log` |
| [`evaluate.py`](evaluate.py) | `pss evaluate`：复算指标。`--gt` 按图片文件名换一套标签打分（`label_map` / `relabel`） |
| [`metrics.py`](metrics.py) | 指标的定义：最大框准确率（主指标）、文本和检测的 P/R、端到端（IoU ≥ 0.5 且文本一致）、完全匹配 |
| [`analysis.py`](analysis.py) | `pss analyze`：`badcases` 导出最大框读错的图片（`is_badcase`，多个文件按图片路径去重）；`errors` 按字符错检、内容缺失、多余字符、漏检、无中生有统计 |
| [`visualize.py`](visualize.py) | `pss visualize`：把预测框和标注框画到图片上，默认输出到 `outputs/figures/` |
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
