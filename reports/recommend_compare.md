# 推荐算法与冷启动策略对比（C21）

## 1. 协议

- 外层切分：`ml.train._leave_out(R, ratio=0.2, seed=42)`，不按行随机；测试集只评估一次。
- 内层验证：从 Rtr 再按用户留出 `Rfit/Rval`（ratio=0.2, seed=43）。`ColdStartSocialMF` 的 `cold_weight` 只用 Rfit/Rval 选择，不使用 Rte。
- 最终模型均在 **Rtr** 上拟合；选参来自内层验证。C11 `evaluation.recommendation_metrics` 统计 P@10、R@10、cold raw/scorable。
- 覆盖率定义：item_coverage@10 = top-10 物品并集/60；user_hit_rate@10 = 至少命中 1 条测试交互的用户/320。

## 2. 验证集 cold_weight 选择

| cold_weight | val P@10 | val cold raw P@10 | val cold scorable P@10 |
|---:|---:|---:|---:|
| 0.0 | 0.119062 | 0.026316 | 0.035714 |
| 0.25 | 0.119062 | 0.026316 | 0.035714 |
| 0.5 | 0.118750 | 0.023684 | 0.032143 |
| 0.75 | 0.118750 | 0.023684 | 0.032143 |
| 1.0 | 0.118125 | 0.018421 | 0.025000 |

选定 `cold_weight=0.0`；验证阶段无 test 参与。

## 3. 最终 test 对比

| 模型 | P@10 | R@10 | cold raw P@10 | cold scorable P@10 | item coverage@10 | user hit@10 | 耗时(s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.127813 | 0.421649 | 0.030000 | 0.035294 | 0.8667 | 0.5219 | 0.0001 |
| itemknn | 0.215312 | 0.710309 | 0.045000 | 0.052941 | 1.0000 | 0.7375 | 0.0004 |
| mf | 0.178125 | 0.587629 | 0.020000 | 0.023529 | 1.0000 | 0.6125 | 1.1245 |
| socialmf | 0.195000 | 0.643299 | 0.030000 | 0.035294 | 1.0000 | 0.6750 | 1.3525 |
| socialmf_cold | 0.195937 | 0.646392 | 0.045000 | 0.052941 | 1.0000 | 0.6844 | 1.3683 |

## 4. 与基线的变化

- ColdStartSocialMF 相对 SocialMF：P@10 +0.000938，R@10 +0.003093，cold raw P@10 +0.015000，cold scorable P@10 +0.017647。
- ColdStartSocialMF 相对 ItemKNN：P@10 -0.019375，R@10 -0.063918，cold raw P@10 +0.000000，cold scorable P@10 +0.000000。
- C18 before → C19 SocialMF 修复后：整体 P@10 0.142188→0.195000，cold scorable P@10 0.011765→0.035294。

## 5. 上线判断

- 不建议替换 ItemKNN 作为主推荐；若系统已采用 SocialMF，可把冷启动回退作为局部补丁上线。
- `cold_weight=0.0`；社交邻居分支是否被验证集选中：False。
- selected cold_weight=0.0（验证集选参）。
- 验证集的 cold_weight=0 与 0.25 同分，按规则取更小的 0；因此社交邻居混合权重在验证集没有带来增益，最终收益来自 ItemKNN/Popularity 回退。
- 冷启动 scorable P@10：SocialMF=0.035294，Hybrid=0.052941；raw P@10 0.030000→0.045000。
- 整体 P@10：ItemKNN=0.215312，Hybrid=0.195937；Hybrid 的冷启动与 ItemKNN 相同，但整体并未超过 ItemKNN。
- 结论边界：本题数据上采样很小；hybrid 的冷启动收益等于 ItemKNN 回退，不能把它夸大为社交邻居模块的独立收益。

## 6. 文件

- 数字来源：`reports/recommend_compare.json`。
- C18 before 历史快照：`reports/coldstart_before.json`。
- 公式与边界：`docs/coldstart.md`。
