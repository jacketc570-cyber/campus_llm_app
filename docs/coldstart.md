# 冷启动回退策略（C20）

## 1. 问题定义

C18 在当前数据上的冷启动切分沿用 C11：`ml.train._leave_out(R, ratio=0.2, seed=42)`，按用户留出 80% 训练 / 20% 测试。冷用户定义为训练交互数 `< 3`。

当前数据共有 20 个冷用户：

- raw：全部 20 个冷用户都进入分母；
- scorable：其中测试交互数 `> 0` 的 17 个用户；
- 不可评分：3 个零测试交互用户 `u0286`、`u0307`、`u0320`，只保留在 raw 中、不进入 scorable 分母。

因此报告和比较时必须同时给出 raw/scorable 两个口径；3 个零测试用户不是模型推荐失败。

## 2. C18 → C19 进展

C18（SocialMF 修复符号前，`k=16, epochs=40, seed=42`）：

| 口径 | 用户数 | P@10 |
|---|---:|---:|
| 全体 | 320 | 0.1422 |
| 冷启动 raw | 20 | 0.0100 |
| 冷启动 scorable | 17 | 0.0118 |

C19 修正 SocialMF 的社交正则更新方向后，同一模型、seed 和 40 epochs 复算：

| 口径 | 用户数 | P@10 |
|---|---:|---:|
| 全体 | 320 | 0.1950 |
| 冷启动 raw | 20 | 0.0300 |
| 冷启动 scorable | 17 | 0.0353 |

C19 同时报告 R@10≈0.6433。C20 在此基线上增加冷用户回退，不修改 C11 的切分、指标、数据或 C18 报告口径。

## 3. 策略：ColdStartSocialMF

`ml/recommend.py` 新增 `ColdStartSocialMF`，接口：

```python
ColdStartSocialMF(
    k=16, epochs=40, lr=0.01, lam=0.05, alpha=0.6,
    seed=42, cold_min=3, cold_weight=0.5, itemknn_topk=30,
)
```

`fit(R, W)` 训练三个基础组件：

1. `SocialMF`（C19 修正后的方向）；
2. `ItemKNN(topk=itemknn_topk)`；
3. `Popularity`。

`score(R)` 按训练交互数把用户分为热用户和冷用户：

- **热用户**（训练交互数 `>= cold_min`）：直接使用 SocialMF 分数，不做混合或回退。
- **冷用户且有社交邻居**：

  ```
  neighbor_score_i = (sum_j W_ij * S_smf[j]) / (sum_j W_ij)
  score_i = cold_weight * neighbor_score_i
            + (1 - cold_weight) * fallback_i
  ```

  其中 `W_ii` 被显式排除（即使传入矩阵对角线非 0），只使用其他邻居的 SocialMF 分数；`Rte` 不参与计算。

- **冷用户但没有社交邻居**（W 行全 0，或排除自身后权重和为 0）：直接使用 `fallback_i`。
- **fallback 规则**：先取该用户的 ItemKNN 分数行；如果该行全为 0，则使用 Popularity 分数行。因此 ItemKNN 全零行不会被当成有效回退，0 训练交互用户也会得到有限分数。

## 4. 验证集选择 cold_weight

`select_cold_weight` 只接受训练/验证矩阵，不接受测试集：

```python
select_cold_weight(
    R_fit, R_val, W,
    candidates=(0.0, 0.25, 0.5, 0.75, 1.0),
    **kwargs,
)
```

- 对每个候选 beta，在 `R_fit` 上拟合、`score(R_fit)`，用 C11 `recommendation_metrics(R_fit, R_val, S, k=10)` 计算该候选的完整指标；
- 主选择指标：`cold_scorable_p_at_k`；
- 并列时：先比较 `cold_raw_p_at_k`，仍并列则选择较小的 beta；
- 返回 `(best_beta, rows)`，`rows` 中每个候选都保留完整 `recommendation_metrics`，供 C21 报告引用；
- C20 不读取或接收 `Rte`，不做最终测试结论。

C21 的**嵌套切分顺序**必须是：

1. 从 `Rtr` 再留出 `R_fit`/`R_val`（验证阶段，不接触 test）；
2. 在 `R_fit` 上训练、`R_val` 上计算指标并用 `select_cold_weight` 选 beta；
3. 选定 beta 后在 **`Rtr`** 上重新拟合（不是 `R_fit`）；
4. 最后只在 `Rte` 上评估一次。

## 5. 没有社交 / 没有交互的边界

- 无邻居冷用户直接走 ItemKNN → Popularity 回退，不会除以 0。
- 0 训练交互用户、ItemKNN 全零行、W 对角非零但无其他邻居的情况都返回有限分数，不产生 NaN。
- 热用户和 C19 的 SocialMF 结果保持不变；只有冷用户会触发回退。
- C20 不改变旧版 `Popularity`、`ItemKNN`、`MF`、`SocialMF` 的默认行为。

## 6. 与既有模型的关系

- 热用户仍由 SocialMF 打分，因此 `ColdStartSocialMF` 不是替换所有用户的全局混合。
- C21 会把该策略与纯 SocialMF、ItemKNN 在相同切分和相同评价口径下对比；最终的 test 结果由 C21 统一产生，C20 不提前报告或编造。
- C20 的验证选择函数只负责给出候选 beta 和验证指标，不把测试集用于调参。

## 7. 限制

- 冷用户的社交邻居可能自身也缺少训练交互，邻居分数不等于可靠的协同信号。
- 无邻居或 ItemKNN 全零行时使用全量 Popularity，会损失个性化。
- C20 只提供策略和验证集选择函数；`cold_weight` 的最终效果和 test 指标需要 C21 的嵌套切分与一次性测试来给出。
- raw 分母包含 3 个零测试交互用户，scorable 分母排除它们；二者不能混用或互相替代。
