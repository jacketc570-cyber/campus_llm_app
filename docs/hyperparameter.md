# 超参数选择说明（C41 按当前 reports 同步）

本文解释 C14（逻辑回归）与 C15（K-Means）的当前选择。数字全部来自
`reports/search_logreg.json`、`reports/search_cluster.json` 及对应曲线/图；
C37 重新生成报告后，旧版说明中的选中参数和 test 数值已不再成立，本文已同步。

## 1. 评测纪律

### 1.1 逻辑回归

- 数据切分固定为 `group_stratified_split(seed=42)`：train=538、val=184、
  test=178；同一完整原文不跨集合。
- 搜索 12 个参数组合 × seed 7/17/27，共 36 个 trial；每个 trial 只在 train
  上拟合、在 val 上比较。
- 选择依据是 3 个 seed 的验证集 Macro-F1 均值；并列时比较标准差，再比较耗时。
- 测试集不参与搜索。选定参数和 seed 后，在 train+val 上重拟合，测试集只评估
  一次；最终候选是所有验证集比较完成之后才确定的。

### 1.2 K-Means

- 使用行 L2 归一化的 320×60 交互矩阵，对全部 320 个用户拟合；没有标签测试集。
- 搜索 k=2…8 × seed 42/43/44，共 21 个 trial；选择每个 k 的 3-seed 轮廓系数
  均值。轮廓系数是内部指标，不是分类准确率。

## 2. 逻辑回归：当前选中 `lr=0.2, l2=0.01, epochs=200`

### 2.1 选中结果

| 配置 | val Macro-F1 mean | val Macro-F1 std | 备注 |
|---|---:|---:|---|
| **lr=0.2, l2=0.01, epochs=200（选中）** | **0.895783** | **0.000168** | 3-seed 均值最高且标准差最小 |
| lr=0.2, l2=0.1, epochs=400 | 0.886041 | 0.013945 | 均值第二 |
| lr=0.5, l2=0.01, epochs=200 | 0.881329 | 0.016078 | 均值第三 |
| lr=0.2, l2=0.001, epochs=400 | 0.881073 | 0.018161 | — |
| lr=0.2, l2=0.001, epochs=200 | 0.871252 | 0.017430 | — |

完整 12 组聚合见 `reports/search_logreg.json → aggregates`。选中配置的最佳
seed=27（trial `t0009`，该 trial val Macro-F1=0.895902）；3 个 seed 的均值
`0.895783`、标准差 `0.000168`。

选定后在 train+val（722 行）重拟合，测试（178 行）只评估一次：

```text
accuracy = 0.8595505617977528
macro_f1 = 0.8312006431172271
n_test   = 178
params   = {lr: 0.2, l2: 0.01, epochs: 200}
seed     = 27
```

来源：`reports/search_logreg.json → selected、final_test`。

### 2.2 为什么不是单次最高或旧文档的 `lr=0.5`

- 选参依据是 3 个 seed 的验证集均值/方差，而不是单个 trial 的最大值；
  单次峰值可能来自随机初始化波动。
- 当前选中配置的验证均值比第二名高约 `0.009742`，标准差也小得多；在本地
  毫秒级搜索成本下，以稳定性优先。
- `lr=0.5, l2=0.01, epochs=200` 在当前 reports 中排第三（均值 `0.881329`），
  已不再是选中配置。若文档/截图出现旧 `lr=0.5` 和旧 test 数值，应视为
  C37 重新生成 reports 之前的历史文案。
- 当前最终 test Macro-F1 `0.8312` 低于验证均值 `0.8958`，存在泛化差距；
  测试集只评估一次，不能回到测试集继续调参。

### 2.3 曲线与图

- `reports/figures/logreg_val_curve.png`：3 个 seed 的验证集 Macro-F1 曲线；
- `reports/figures/logreg_loss.png`：选中配置 3 个 seed 的训练损失曲线。

训练损失并不保证单调下降；完整曲线数据在 `reports/curves/logreg.csv`。
选参仍以验证集最终指标与跨 seed 稳定性为准，不把最后一轮 loss 当作唯一依据。

## 3. K-Means：当前选中 `k=2`

| k | mean silhouette | silhouette std | best seed | inertia mean |
|---:|---:|---:|---:|---:|
| **2（选中）** | **0.143334** | **0.000075** | 43 | 205.131781 |
| 3 | 0.107571 | 0.007409 | 42 | 198.396681 |
| 4 | 0.081398 | 0.009736 | 42 | 190.890500 |
| 5 | 0.078242 | 0.008168 | 43 | 186.238744 |
| 7 | 0.068050 | 0.032260 | 42 | 178.657717 |
| 8 | 0.065481 | 0.027871 | 42 | 176.515116 |
| 6 | 0.057526 | 0.031338 | 44 | 182.038599 |

来源：`reports/search_cluster.json → aggregates、selected`。选中 k=2，
3-seed 平均 silhouette=`0.143334`、标准差=`0.000075`、平均 inertia=`205.131781`，
最佳 seed=43（`t0002`，best silhouette=`0.143387`）。

- 当前候选中 k=2 的跨 seed 均值最高，且初始化方差很小；k=6/7/8 的标准差
  明显更大。
- 绝对 silhouette `0.143334` 偏低，且只有 2 个簇；结论仅是“在无标签内部
  指标下当前候选最优”，不表示已经得到可解释的用户类型或外部业务验证。
- `reports/figures/kmeans_inertia.png` 展示选中 k 的 3 条 inertia 曲线；
  `reports/figures/kmeans_silhouette.png` 展示 k=2…8 的跨 seed 分布。

## 4. 复现与证据

```bash
python scripts/tune.py --task logreg --mode grid --sampling-seed 0
python scripts/tune.py --task kmeans --mode grid --sampling-seed 0
python scripts/make_figures.py
```

- `reports/search_logreg.json`：36 个 trial、12 组聚合、selected、final_test；
- `reports/search_cluster.json`：21 个 trial、k 的 3-seed 聚合、selected；
- `reports/curves/logreg.csv`、`reports/curves/kmeans.csv`：收敛曲线原始数据；
- `reports/figures/`：四张图；
- `reports/manifest.json`：C37 复现清单与输出哈希。

当前数值已由 C41 在干净虚拟环境中复跑确认；环境与差异见
`reports/verification.md`。
