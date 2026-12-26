# 统一评测协议（C11）

本文件说明 `ml/evaluation.py` 与 `ml/train.py` 的评测口径。后续 C13–C17 的超参数实验应通过该模块计算指标；原始基线口径仍可在 `reports/baseline_rerun.json` 与 Git 标签 `baseline-v0` 中复查。

## 1. 固定类别顺序

分类标签固定为：

```
abuse, ad, normal, privacy
```

`macro_f1()` 不通过 `set()` 遍历类别；如果某类没有真实样本或预测，该类 F1 记 0 并计入四类平均。`run_supervised` 的矩阵标签为 0–3，`run_llm` 的标签为字符串，两种输入都按同一固定顺序计算。

## 2. 有监督评测协议

- 数据：全量 900 行文本（包含 groupB 标注噪声）；同一完整原文视为一个组。
- 切分：按原文字符串完全相等分组，再按组大小做近似行数的分层，切成 train/val/test，比例为 0.6/0.2/0.2，随机种子 42。
- 分割结果（当前数据）：train 538 / val 184 / test 178 行；121 个唯一文本组全部只出现在一个集合中。
- 每个类别的行数：

| 集合 | abuse | ad | normal | privacy | 合计 |
|---|---:|---:|---:|---:|---:|
| train | 106 | 113 | 238 | 81 | 538 |
| val | 31 | 39 | 83 | 31 | 184 |
| test | 33 | 38 | 79 | 28 | 178 |

- 选参：所有候选参数只在 train 上拟合、在 val 上比较；不能用 test 选参数。
- 最终评估：选定参数后，在 train+val 上重新拟合一次，再在 test 上评估一次。`run_supervised` 输出的 `test_*` 只用于最终报告，不参与排序；表格按验证集指标排序。
- 与旧基线区别：旧基线使用按行随机切分、seed=7，同一文本可能跨 train/test；旧结果保留在 `reports/baseline_rerun.json`，不用于选新参数。
- groupA-clean 对照：`evaluation.clean_groupA_texts()` 可取出 824 行 groupA 标注（121 条唯一文本、无标签冲突），用于数据质量对照；它不替代上述主协议，也不删除 groupB 噪声。

## 3. 推荐评测协议

- P@K/R@K：候选物品必须满足 `R_train[i,j] == 0`，排除训练集已交互内容；R@K 的分母是测试集全部交互数。
- 冷启动 raw：训练交互数 < 3 的全部冷用户，分母包含测试集没有交互的用户。
- 冷启动 scorable：上述冷用户中测试交互数 > 0 的用户，剔除零测试交互用户后单独计算 P@K。
- 当前基线切分下：raw 冷用户 20 个，scorable 冷用户 17 个；不可评分的 3 个用户是 u0286、u0307、u0320。
- `recommendation_metrics()` 同时返回 P@K、R@K、raw/scorable 冷启动 P@K 与用户数；实验不再只保留单一冷启动字段。

## 4. 统一入口

- `ml/evaluation.py`：`macro_f1`、`classification_metrics`、`precision_at_k`、`recall_at_k`、`cold_start_metrics`、`recommendation_metrics`、`group_stratified_split`。
- `ml/train.py`：有监督、推荐、LLM 三个实验分支都调用上述入口；不再保留 `train.py` 内部的独立 Macro-F1 实现。
- `ml/recommend.py` 中原有 P@K/R@K 低层函数保留用于兼容和基线复现；新实验通过 `evaluation` 入口调用统一口径。

## 5. 当前限制

- 按原文分组后，组大小差异较大；行比例是近似分层，不能保证每个类别严格等于 60/20/20。
- 该协议仍包含 groupB 标签噪声，因此测到的是“无文本泄漏但仍有标注噪声”的效果；需要报告干净口径时，另行说明使用了 groupA 子集。
