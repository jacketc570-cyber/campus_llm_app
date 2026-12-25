# 数据质量审计（C09）

> 数据全部由 `scripts/gen_data.py` 合成，seed=20260101；本报告由 `python scripts/audit_data.py` 生成，只读数据、不修改数据。

## 1. 数据集规模

| 数据集 | 行数 | 字段 |
|---|---:|---|
| `users.csv` | 320 | user_id, age, dept, device, group_id, signup_day |
| `items.csv` | 60 | item_id, title, category, owner_id, created_ts |
| `interactions.csv` | 5290 | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise |
| `social.csv` | 971 | src, dst, weight |
| `texts.csv` | 900 | text_id, text, label, label_source |
| `context.csv` | 5290 | user_id, item_id, hour, device, is_evening |

## 2. 质量检查

| 检查 | 状态 | 结果 |
|---|---|---|
| six_datasets_loaded | pass | 行数: {'users': 320, 'items': 60, 'interactions': 5290, 'social': 971, 'texts': 900, 'context': 5290} |
| no_missing_values | pass | 空值数: {'users': 0, 'items': 0, 'interactions': 0, 'social': 0, 'texts': 0, 'context': 0} |
| foreign_keys | pass | {'interactions_user_item': True, 'items_owner': True, 'social_endpoints': True, 'context_user_item': True} |
| unique_user_item_pairs | pass | 5290/5290 |
| social_no_self_loop_or_reciprocal_duplicate | pass | 自环=0，双向重复=0 |
| context_alignment | pass | context 与 interactions 逐行 user_id/item_id/hour 对齐 |
| context_is_evening_consistent | pass | is_evening 存在=True，旧 is_weekend 存在=False，is_evening 数量=1333，与 hour>=18 一致=True |

## 3. 交互与矩阵

- 交互行数：5290；不重复 user-item 对：5290；稠密度：0.275521。
- 噪声标记：264 行（4.99%）。
- 时间范围：2026-03-01T00:00:00 至 2028-06-17T23:00:00，跨度约 839.96 天。
- 冷启动：20 个训练交互 < 3 的用户，其中 3 个测试集无交互：u0286, u0307, u0320。

## 4. 文本数据

- 文本行数：900；唯一文本：121；重复行：779。
- 标签分布：{'privacy': 140, 'abuse': 170, 'ad': 190, 'normal': 400}；label_source：{'groupA': 824, 'groupB': 76}。
- 冲突：49 个唯一文本出现多个标签，覆盖 408 行。


| 冲突文本（示例） | 标签 | 行数 |
|---|---|---:|
| 刷单返利日结，学生优先 | abuse, ad, normal | 38 |
| 求问校车时刻怎么安排 | ad, normal | 16 |
| 四六级模考资料免费领，加微信 | ad, normal | 15 |
| 第三章课后题体验不错，分享给大家 | abuse, normal | 14 |
| 第三章课后题，有人一起吗 | abuse, normal | 14 |

## 5. 社交关系与情境

- 社交边：971；自环：0；双向重复：0；度范围：1–15，均值：6.07；权重范围：0.3–0.999；构建后对称：True。
- context：与 interactions 对齐：True；is_evening：True（旧 is_weekend：False）；is_evening=1：1333 行；与 hour>=18 一致：True。

## 6. 需要继续处理的 warning

- 文本重复: 900 行只有 121 条唯一文本，重复 779 行。
- 标签冲突: 49 个唯一文本出现多个标签，覆盖 408 行。
- 时间跨度异常: 2026-03-01T00:00:00 至 2028-06-17T23:00:00，约 839.96 天。
- 冷启动分母含 3 个测试集无交互用户: u0286, u0307, u0320。
- 有 1 个用户没有任何交互: u0320。

