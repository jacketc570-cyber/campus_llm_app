# C16 结果图与曲线

## 生成命令

```bash
python scripts/make_figures.py
```

脚本使用 matplotlib 的 `Agg` 后端，不弹窗、不依赖显示器；中文字体优先使用 Microsoft YaHei（备选 SimHei），并设置 `axes.unicode_minus=False`。输出固定为 160 DPI，四张图连续两次运行的文件哈希一致。

## 输入与输出

输入：

- `reports/search_logreg.json`（C14 的 trial、聚合和 selected）
- `reports/curves/logreg.csv`（C14 每个 trial 每个 epoch 的 loss）
- `reports/search_cluster.json`（C15 的 trial、聚合和 selected）
- `reports/curves/kmeans.csv`（C15 每个 trial 每个 iteration 的 inertia/silhouette）

输出（均位于 `reports/figures/`）：

| 文件 | 尺寸（像素） | DPI | 图题 | 数据源 | 一句话结论 |
|---|---|---:|---|---|---|
| `logreg_val_curve.png` | 1329×817 | 160 | 逻辑回归：验证集 Macro-F1 随 epochs 的变化 | `search_logreg.json` 的 `aggregates` | `lr=0.5, l2=0.01, epochs=200` 的验证集 Macro-F1 均值最高（0.8913，3 seed std 0.0030）；但 `lr=0.2, l2=0.01, epochs=200` 的 seed 方差很大（std≈0.1658），不能只看均值。 |
| `logreg_loss.png` | 1329×816 | 160 | 逻辑回归：选定参数（lr=0.5, l2=0.01, epochs=200）的训练损失 | `search_logreg.json` 的 `selected` + `curves/logreg.csv` | 选定参数的 3 个 seed 训练损失均在波动，并非单调下降；因此选参只依据验证集最终指标，不把“训练损失单调下降”当作判据。 |
| `kmeans_inertia.png` | 1328×816 | 160 | K-Means：选定 k=2 下 3 个 seed 的 Inertia 曲线 | `search_cluster.json` 的 `selected` + `curves/kmeans.csv` | 选定 k=2 的 3 个 seed 的 inertia 随 iteration 非增，脚本中已对非增性做断言检查。 |
| `kmeans_silhouette.png` | 1328×815 | 160 | K-Means：不同 k 的 Silhouette（均值 ± 标准差与每个 seed） | `search_cluster.json` 的 `aggregates` 与 `trials` | k=2 的 silhouette 均值最高（0.1433）且 seed 方差很小；但绝对值偏低，高 k（如 k=6/7/8）的 seed 波动明显更大。 |

## 图中标注口径

- `logreg_val_curve.png`：只使用 C14 每个参数组合的**最终验证集指标**（3 个 seed 的均值和标准差），没有伪造逐 epoch 验证曲线；C14 没有保存逐 epoch 验证指标。
- `logreg_loss.png`：只画 `search_logreg.json` 中 selected 参数对应的 3 个 seed；参数从 JSON 读取，脚本未硬编码 `lr/l2/epochs`。
- `kmeans_inertia.png`：只画 `search_cluster.json` 中 selected `k` 对应的 3 个 seed；`k` 从 JSON 读取，脚本未硬编码。
- `kmeans_silhouette.png`：折线和误差棒为每个 k 的 3 seed 均值 ± 标准差；同时画出三个 seed 各自的点，并用虚线标出 selected `k`。
- 图题、坐标轴、图例均为中文；脚本未加入时间戳、随机抖动或平滑滤波。

## 已知限制

- C14 只保存了每个 trial 的最终 val 指标，因此 `logreg_val_curve.png` 只有 epochs=200/400 两个横坐标，不能画连续的逐 epoch 验证曲线。
- `logreg_loss.png` 只展示选定参数的 seed 曲线，不代表所有 12 组参数；完整曲线见 `reports/curves/logreg.csv`。
- `kmeans_inertia.png` 只展示选定 k=2 的 3 条曲线，其他 k 的 inertia 曲线仍在 CSV 中，未在图中绘制。
- `kmeans_silhouette.png` 的误差棒是 3 个 seed 的离散程度；不表示测试集或跨数据集的方差。
- 四张图只从现有 JSON/CSV 读取数据，不修改搜索日志；重复运行命令应保持相同结果。
