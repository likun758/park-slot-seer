# outputs/ — 复现运行的输出

你自己运行脚本产生的结果都写到这里，内容不进 git。各阶段目录下 `results/` 中的**已发布参考结果不会被覆盖**，两者可以放在一起对比。

```
outputs/
├── <阶段>/                          bash sft/evaluate.sh <阶段>、bash dpo/evaluate.sh <阶段>
│   ├── test_correct.json            预测结果（image_path / gt / pred）
│   ├── test_correct.log             指标
│   ├── test_correct_errors.json     错误类型统计
│   └── test_correct_badcases.json   人工复核清单
├── enable_vit/mining/               bash sft/mine_badcases.sh：训练集及增强数据的预测 + badcases.json
├── dpo/mining/                      bash dpo/mine_hardcases.sh：难样本挖掘预测（build_dpo_data.py 的输入）
├── dpo/train_dpo_reference.json     build_dpo_data.py --mining-dir dpo/results/mining 重建的发布版偏好数据
├── baselines/<provider>.json/.log   python eval/baseline_commercial.py --provider <provider>
└── figures/                         pss visualize 的默认输出
```

与参考结果对比：

```bash
uv run python eval/compare_stages.py --runs outputs                  # 汇总 outputs/<阶段>/test_correct.json
uv run pss evaluate outputs/dpo/test_correct.json                    # 复算单个文件
```

这里的内容都可以随时删除并重新生成。
