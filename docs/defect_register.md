# 缺陷台账（C08，C40 关闭版）

> 项目：面向校园社群的大模型推荐与内容审核平台
> 团队仓库：`jacketc570-cyber/campus_llm_app`
> 当前代码基线：`main` `48c0e33`（C37–C40 合并后；C41 验收分支 `release/day10-submission`）
> C40 关闭时分支/基线：`docs/day09-repro-report` / `2ce0c37`（C39）；C41 只修正引用并同步文档
> 编写：B（GitHub：`liaoshihao2026`）
> 日期：2026-12-29
> 范围：C40 只更新本文件；不改源代码、测试、reports、README、API 文档或性能文档。

## 0. 口径声明

### 0.1 状态和证据规则

- 本台账的关闭表仍使用 C08 的 `D01–D16` 编号，不另编序号。
- 状态固定为：**已修复 / 已缓解 / 已澄清口径 / 保留记录 / 未修复**。
- 每项必须有实际任务号、main 或分支提交、修改文件、测试或数据证据。
- 没有自动化覆盖的项写明“缺专项测试”或“无真实浏览器自动化测试”；不要把
  人工验证写成交互式浏览器自动化测试。
- C40 自身只做文档收口，因此 D14/D15/D16 等数据事实或未统一项没有被本轮
  写成“已修复”。

### 0.2 状态汇总

| 状态 | 编号 | 数量 |
|---|---|---:|
| 已修复 | D01、D02、D03、D04、D05、D06、D07、D08、D09、D10 | 10 |
| 已缓解 | D11 | 1 |
| 已澄清口径 | D12、D13 | 2 |
| 保留记录 | D14、D15 | 2 |
| 未修复 | D16 | 1 |
| 合计 | — | 16 |

说明：D08 修复后没有新增 context 字段专项自动化测试；D10 是代码/人工验证，
项目没有真实浏览器自动化测试；D11 的重复文本和标签冲突数据事实仍在，不能
算 16/16 全部关闭。

### 0.3 三套数字来源（D13 专用）

C08 原稿把“任务书表 2”、`baseline_rerun.json` 和代码包自带 reports 混在
一起。C40 明确区分：

| 来源 | 文件 / 字段 | 含义 |
|---|---|---|
| 任务书表 2 | `docs/实验任务书.md` 表 2 | 课程任务书给出的参考/目标数字，不是本仓库当前代码实测 |
| baseline-v0 隔离重跑 | `reports/baseline_rerun.json` | C08 在 `baseline-v0`（C01，`729154c`）上按当时代码重跑；只代表未修复基线 |
| 当前 C37 reports | `reports/supervised.json`、`reports/search_cluster.json`、`reports/recommend_compare.json`、`reports/llm_compare.json` 等 | C33–C36 修复后、C37 重新生成的结果；以 `reports/manifest.json` 为准 |

因此报告引用当前数字时必须写具体 JSON 路径和字段；不能拿任务书表 2 当成
本机结果，也不能把 `baseline_rerun.json` 当成修复后结果。

## 1. 逐条关闭表（D01–D16）

| 编号 | 现象 / 根因 | 最终状态 | 实际任务 / 提交 | 修改文件 | 证据（测试 / 数据 / 报告） |
|---|---|---|---|---|---|
| D01 | 推荐候选过滤写反：注释要排除已交互内容，实际用 `R[i,j] > 0` | **已修复** | C28，main `bef862c`（C08 旧计划号 C19 是错的） | `app/main.py`（C28 修复）；C29 后过滤逻辑位于 `ml/recommend_service.py` | C28 改为 `R[i,j] == 0`，补 `1<=k<=50`、user_id 校验和字符串 detail；`tests/test_app.py::test_recommend_excludes_read_items`、`test_own_original_item_filtered`；当前 `u0012 k=3` 返回 3 条未读，`u0001 k=10` 返回 `[]` |
| D02 | SocialMF 社交正则更新方向与目标函数相反 | **已修复** | C19，main `1ca42b6`（C08 旧计划号 C23 是错的；C19 只修社交方向） | `ml/recommend.py` | `tests/test_recommend.py::TestSocialMFRegularization.test_social_regularizer_decreases_on_small_graph`；当前 `reports/recommend_compare.json → results.socialmf` 的 P@10 为 `0.195`，`before_reference` 来自 `reports/coldstart_before.json` |
| D03 | 非 normal 证据固定取 `text[:12]`，不等于命中触发词 | **已修复** | C23，main `cd0e176`（C08 旧计划号 C28 是错的） | `ml/llm_client.py` | `tests/test_llm.py::TestEvidenceStatus.test_trigger_at_start_middle_and_end`、`test_no_match_and_normal`；`reports/llm_compare.json → evidence.before/after`：flagged 触发词支持从 `64/96` 变为 `96/96`，`evidence_in_text` 覆盖仍为 `96/200` |
| D04 | JSON 解析失败静默回退 normal，无 schema 校验/重试 | **已修复** | C24，main `3d435fc`（非旧计划 C28） | `ml/llm_client.py` | `tests/test_llm.py::TestJsonAndSchemaRetry.test_json_retry_success`、`test_schema_invalid_retries`、`test_schema_exhaustion_is_degraded`、`test_code_fence_is_accepted`；失败返回 `degraded=true`、`parse_error`、`attempts` |
| D05 | mock profile 缺失，默认模型名误落到 Qwen | **已修复** | C25，main `6aa82a5`（非旧计划 C28） | `ml/llm_client.py` | `tests/test_llm.py::TestNetworkAndBackend.test_default_mock_profile`、`test_unknown_backend_falls_back_to_mock`、`test_network_retry_and_fallback_metadata`；当前 `reports/llm.json` 为 `backend=mock`、`model=offline-mock`；旧 `baseline_rerun.json` 的 Qwen 字段是历史基线 |
| D06 | 逻辑回归偏置梯度用 `mean`，与权重梯度 `sum` 口径不一致 | **已修复** | C05，main `4f7cae1`（C08 旧提交 `eec8c8c` 是更早分支哈希） | `ml/supervised.py` | `tests/test_supervised.py::test_bias_gradient_uses_sum_over_samples`、`test_weight_and_bias_gradients_match_finite_difference`、`test_fit_reduces_loss_and_separates_simple_binary_data`；当前 `reports/search_logreg.json` 完成 36 trial |
| D07 | K-Means 初始 labels 全 0、重复拟合 | **已修复** | C06，main `12b8239`（C08 旧提交 `d99aab9` 是更早分支哈希） | `ml/cluster.py` | `tests/test_cluster.py` 五项：`test_k1_centroid_and_inertia_match_mean`、复现、标签边界、`choose_k` 调用次数、重复点/空簇；当前 `reports/search_cluster.json → selected.k=2`、`silhouette_mean=0.143334` |
| D08 | `is_weekend` 实际由 `hour >= 18` 生成 | **已修复（缺专项自动化测试）** | C07，main `4ed2f75`（C08 旧提交 `5fe2556` 是更早分支哈希） | `scripts/gen_data.py`、`data/context.csv`、`docs/architecture.md`、`docs/data_dictionary.md` | `reports/data_audit.json → context.is_evening_present=true`、`is_weekend_present=false`、`is_evening_consistent_with_hour=true`、`evening_count=1333`；**没有 context 字段专项自动化测试** |
| D09 | 发布不入池；缓存无上界/无 TTL | **已修复** | C30 main `b437f87`（入池/探索位/缓存失效）+ C34 main `6ff3b39`（LRU+TTL/预计算）；C35 复测 | `app/main.py`、`ml/recommend_service.py` | `tests/test_app.py::test_publish_approved_invalidates_cache_and_enters_pool`、`test_publish_blocked_not_in_pool`、`test_exploration_uses_newest_non_own`；`reports/perf_after.json → server.stats_end`：cache_size 600→256、hits 620、misses 605、evictions 349；`docs/performance.md` |
| D10 | 前端用动态 `innerHTML` 拼接，缺 XSS 防护 | **已修复（代码/人工验证；无真实浏览器自动化）** | C31，main `07b8597` | `app/static/index.html` | 动态文本改为文本节点；`tests/test_app.py::test_index_serves_four_sections` 只检查页面四功能区文本，不检查浏览器 XSS；项目没有 Playwright/Selenium 等真实浏览器自动化测试 |
| D11 | 文本重复与标签冲突 | **已缓解（数据事实仍保留）** | C10 main `dec5796` + C11 main `75e00ca` + C12 main `0f2300c` | `ml/data.py`、`ml/evaluation.py`、`tests/test_data_split.py` | `tests/test_data_split.py` 的 group split 泄漏/覆盖/复现测试；`tests/test_supervised.py` 指标测试；`reports/data_audit.json → texts`：900 行、121 条唯一文本、779 行重复、49 个冲突文本覆盖 408 行；`reports/label_audit.csv` 逐文本记录冲突。**重复和冲突没有从数据中删除** |
| D12 | 冷启动分母含不可评分用户 | **已澄清口径** | C11 main `75e00ca` + C18 main `563787b` + C21 main `8394f80` | `ml/evaluation.py`、`tests/test_evaluation.py`、`reports/recommend_compare.json` | `tests/test_evaluation.py::test_cold_start_raw_and_scorable_denominators`、`test_recommendation_metrics_contains_raw_and_scorable_fields`；`reports/recommend_compare.json → cold` 同时保留 raw/scorable；`reports/coldstart_before.json` 记录 20 个冷用户、3 个不可评分 `u0286/u0307/u0320` |
| D13 | 任务书表 2、baseline_rerun、当前 reports 三套数字混用 | **已澄清口径** | C37 main `fc6d6b5`（原 docs 分支 `32bb53b`，重新生成 reports）+ C40（本文件解释） | `reports/manifest.json`、`reports/*.json`、`reports/baseline_rerun.json`、`docs/defect_register.md` | `reports/manifest.json → summary` 为 8/8；当前 reports 与 baseline_rerun 分栏见 §2.2；`report/report.md` 由 C39 基于 C37 数据整理；`docs/hyperparameter.md` 的旧参数风险已在 C41 同步 |
| D14 | 时间戳跨度约 14 天参数生成，实际约 839.96 天 | **保留记录** | C09 审计记录，main `1ba9316` | `reports/data_audit.json`（审计证据；C40 不改数据） | `reports/data_audit.json → interactions.ts_min/ts_max/ts_span_days`：`2026-03-01T00:00:00`–`2028-06-17T23:00:00`，`839.96` 天；`warnings` 明确列出；没有修复数据生成参数 |
| D15 | 生成目标 6400，实际 interactions 5290 | **保留记录** | C09 审计记录，main `1ba9316` | `reports/data_audit.json`（审计证据；C40 不改数据） | `reports/data_audit.json → counts.interactions=5290`、`interactions.unique_user_item_pairs=5290`；任务书目标 6400 只是生成参数/目标，不能当成数据文件行数；没有改数据 |
| D16 | 注释写“词袋 + 二元特征”，实现是字符 unigram | **未修复** | C11 未统一；C40 不修改代码 | `ml/data.py:118-128` | 代码注释仍写“词袋 + 二元特征”，实现 `for c in t["text"]` 按字符计数；没有统一注释的实现修复提交；报告必须写字符级 unigram，不能写成词袋/二元特征 |

## 2. 关键缺陷的修复前后指标

### 2.1 D02：SocialMF 社交正则方向

来源：

- before：`reports/coldstart_before.json → overall.p_at_k`、`cold.scorable_p_at_k`；
- after：`reports/recommend_compare.json → results.socialmf` 中的
  `p_at_10` / `cold_scorable_p_at_10`，以及 `before_reference`。

| 指标 | before（C18 快照，C19 前） | after（C37 当前 SocialMF） |
|---|---:|---:|
| 整体 P@10 | 0.142188 | 0.195000 |
| 冷启动 scorable P@10 | 0.011765 | 0.035294 |

`reports/recommend_compare.json` 还包含 C21 的 `socialmf_cold`（hybrid）分支，
其总体/冷启动 scorable P@10 为 `0.195937` / `0.052941`（见
`results.socialmf_cold`）。这是 C21 的回退策略数字，不能写成 D02 的修复值；
D02 的修复值是 SocialMF 方向修正本身。`docs/coldstart.md` 的 before/after 与
当前 `recommend_compare.json` 一致，两类结论保持分开。

### 2.2 D03：证据窗口

来源：`reports/llm_compare.json → evidence.before` / `evidence.after`。

| 指标 | before（C01 规则） | after（C23 规则） |
|---|---:|---:|
| flagged 数 | 96（96/200 覆盖） | 96（96/200 覆盖） |
| evidence 在原文中的覆盖 | 96/96 flagged | 96/96 flagged |
| flagged 中证据含该标签触发词 | 64/96 | 96/96 |

注意：`96/200` 是 flagged coverage，不是“96 条证据都支持标签”；D03 的修复是
同一批 96 条 flagged 的触发词支持率从 `64/96` 提升到 `96/96`。

### 2.3 D09：缓存与发布入池

来源：`reports/perf_after.json → server.stats_end`、`docs/performance.md`、
`reports/perf_before.json → server.stats_end`。

| 指标 | before（C33 生产基线） | after（C34/C35） |
|---|---:|---:|
| cache_size（结束） | 600 | 256 |
| cache_capacity | 无上限 dict | 256 |
| cache_ttl_sec | 无 TTL | 60.0 |
| cache_hits | — | 620 |
| cache_misses | — | 605 |
| cache_evictions | — | 349 |
| cache_hit_rate | — | 0.5061 |

C30 负责发布入池、探索位和 `invalidate_cache()`；C34 负责有界 LRU+TTL 和
相似度预计算。命中率包含基准热场景预热，不是生产流量命中率；349 是容量
淘汰，不是 TTL 过期数。接口证据是
`tests/test_app.py::test_publish_approved_invalidates_cache_and_enters_pool`。

### 2.4 D12：冷启动分母

来源：`reports/coldstart_before.json → cold`、
`reports/recommend_compare.json → results.*.cold_raw_p_at_10` /
`cold_scorable_p_at_10`。

| 指标 | before（C18 快照） | after（C37 当前） |
|---|---:|---:|
| 冷启动用户数 | 20 raw | 20 raw |
| 不可评分用户 | 3（u0286/u0307/u0320） | 3（u0286/u0307/u0320） |
| scorable 用户数 | 17 | 17 |
| cold raw P@10 | 0.010000 | 0.030000 |
| cold scorable P@10 | 0.011765 | 0.035294 |

D12 的修复不是删除用户，而是把 raw/scorable 双口径写进代码和 reports；
接口/字段测试见 `tests/test_evaluation.py` 的两个冷启动测试。C21 hybrid 的
cold scorable 为 0.052941，与 SocialMF 自身的 0.035294 是不同对象，报告已
分别标注。

### 2.5 D13：三套基线数字对照

| 指标 | 任务书表 2（参考/目标） | baseline_rerun（baseline-v0） | 当前 C37 reports |
|---|---:|---:|---:|
| 有监督最优 Macro-F1 | 0.9055（KNN k=3） | 0.8999（NB） | 0.9065（NB/KNN） |
| KNN k=3 Macro-F1 | 0.9055 | 0.8767 | 0.9065 |
| K-Means 最优 silhouette | 0.2712（k=2） | 0.1432（k=2） | 0.1433（k=2） |
| ItemKNN P@10 | 0.2153 | 0.2153 | 0.2153 |
| MF P@10 | 0.1709 | 0.1781 | 0.1781 |
| SocialMF P@10 | 0.1528 | 0.1422 | 0.1950 |
| LLM Accuracy / Macro-F1 | 0.825 / 0.8091 | 0.825 / 0.8091 | 0.825 / 0.8091 |
| LLM evidence_in_text | 96/200 | 96/200 | 96/200 |

说明：

- **任务书表 2** 是课程参考/目标，不是当前代码实测；C08 最初把任务书和
  baseline 混用，导致 D13。
- **baseline_rerun** 是 C08 在 `baseline-v0` 上按旧代码重跑的隔离快照；它保留
  了 D01/D02/D06/D07 等修复前的行为，不能当修复后结果。其 LLM model 字段
  仍显示历史 Qwen 名称，这是 D05 修复前的记录。
- **当前 C37 reports** 来自修复后的代码和统一评测协议，来源分别是
  `reports/supervised.json`、`reports/search_cluster.json`、
  `reports/recommend_compare.json`、`reports/llm_compare.json`。报告引用时
  必须带 JSON 路径/字段，不再依赖任务书表 2 或旧截图。

差异链：

1. `baseline-v0`（C01）是起点；
2. D01/D02/D06/D07 等修复改变实现；
3. C11 统一评测协议（分组切分、raw/scorable、去重/标签审计）；
4. C37 重新生成 reports，C39 报告基于 C37 数据。

### 2.6 D13 额外发现的文档漂移（C40 记录，C41 已同步）

`docs/hyperparameter.md` 仍写旧的 LR 选中配置和旧 test 数值，与 C37 当前
`reports/search_logreg.json` 不一致：

| 项目 | 旧 `docs/hyperparameter.md` | 当前 `reports/search_logreg.json` |
|---|---|---|
| 选中参数 | `lr=0.5, l2=0.01, epochs=200` | `lr=0.2, l2=0.01, epochs=200` |
| 验证集 Macro-F1 均值 | 约 0.891287 | `selected.selection_mean_val_macro_f1=0.895783` |
| 最终 test | `accuracy=0.876404, macro_f1=0.855560` | `final_test.accuracy=0.859551, final_test.macro_f1=0.831201`（约 0.8312） |

C40 不改 `docs/hyperparameter.md`；C41 已按当前 `reports/search_logreg.json`
同步该文档的选中参数、验证指标和最终 test。报告和本台账必须引用当前
`reports/search_logreg.json`，不能继续引用历史 `lr=0.5` 文案。
C13/C14/C15/C17 等搜索/聚类任务的结果分别在 `reports/search_logreg.json`、
`reports/search_cluster.json`、`reports/figures/` 等文件，本台账只回指，不重复
抄整份报告。

## 3. 保留项、限制与未修复项

### 3.1 D11：重复与标签冲突仍保留

`reports/data_audit.json → texts` 记录：900 行只有 121 条唯一文本，重复 779 行；
49 个唯一文本有多标签冲突，覆盖 408 行。C10/C11/C12 的修复是分组切分、
raw/scorable、去重/标签审计和测试；C40 不删除重复文本，也不改标签。最终
报告引用数据质量时必须写“重复/冲突仍是数据事实，报告采用分组切分和标签
审计缓解，不是把冲突数据修成干净数据”。

### 3.2 D14/D15：数据时间跨度和规模仍是事实

- D14：`interactions.ts_span_days=839.96`，`ts_min=2026-03-01T00:00:00`，
  `ts_max=2028-06-17T23:00:00`；`warnings` 已记录，C40 不改数据生成参数。
- D15：`counts.interactions=5290`、`unique_user_item_pairs=5290`；目标
  6400 不能当作实际行数。C09 只做审计记录。
- D16：`ml/data.py:118-128` 的注释仍是“词袋 + 二元特征”，实现仍是字符
  unigram；C11 未统一，C40 明确保留为“未修复”。

### 3.3 D10 与 D08 的测试边界

- D10：C31 完成前端文本节点写入，没有动态 `innerHTML` 赋值；但项目没有
  Playwright/Selenium 等真实浏览器自动化测试。C32 的
  `test_index_serves_four_sections` 只检查页面包含四个功能区，不能证明 XSS
  修复；该靠代码审查和人工浏览器验证。
- D08：C07 改为 `is_evening`，数据审计能核对字段一致；但没有专门的 context
  字段自动化测试。C32 测试覆盖接口，不覆盖 context 列名。

### 3.4 已知文档/报告风险

- `docs/hyperparameter.md` 的旧参数已由 C41 同步；历史版本仍可在 Git 中查看，
  当前文档应与 `reports/search_logreg.json` 一致。
- `docs/coldstart.md` 的 before/after 与当前 `recommend_compare.json` 一致；
  C21 hybrid 与 D02 SocialMF 修复仍是两组不同结论，不能混写。
- 任务书表 2、`baseline_rerun.json` 和当前 C37 reports 始终分栏记录；不要
  为了对齐旧数字改报告。
- 性能数据 `docs/performance.md` 是本地、单机、mock、单次基准，不代表生产
  SLA 或推荐效果；C40 不修改性能报告。
- 当前测试 62 个；C40 只跑 unittest 回归，不运行 `scripts/reproduce.py`
  以免覆盖 reports。

## 4. 现场演示命令

以下命令均在仓库根目录执行；需要先安装 `requirements-dev.txt`，不访问
真实网络或真实 API key。

```bash
# D01：当前推荐已读过滤与 u0001 全读
python -m unittest tests.test_app.ApiTest.test_recommend_excludes_read_items -v

# D03：证据触发词位置与 no_match/normal
python -m unittest tests.test_llm.TestEvidenceStatus -v
```

可选补充：

```bash
# D02：SocialMF 社交正则方向
python -m unittest tests.test_recommend.TestSocialMFRegularization -v

# 全量回归；当前应 62 个通过
python -m unittest discover -s tests -v
```

D01 现场结果：`u0012 k=3` 返回 3 条未读；`u0001 k=10` 返回 `[]`。
D03 现场覆盖 ad/abuse/privacy 触发词在句首/句中/句尾，evidence 是原文连续
窗口并含触发词；normal 返回空证据。

## 5. 历史映射错误与 C08 原稿纠正

### 5.1 任务号纠正

| 编号 | C08 旧记录 | C40 采用的实际映射 |
|---|---|---|
| D01 | 待修 C19（计划示例） | C28，main `bef862c` |
| D02 | 待修 C23（计划示例） | C19，main `1ca42b6` |
| D03 | 待修 C28（计划示例） | C23，main `cd0e176` |
| D04 | 计划 C28（未确认） | C24，main `3d435fc` |
| D05 | 计划 C28（未确认） | C25，main `6aa82a5` |
| D09 | 计划 C19 | C30 `b437f87` + C34 `6ff3b39` |
| D10 | 计划任务号待确认 | C31，main `07b8597` |
| D11 | C10/C11 | C10 `dec5796` + C11 `75e00ca` + C12 `0f2300c` |
| D12 | C18 | C11 `75e00ca` + C18 `563787b` + C21 `8394f80` |
| D13 | C40 计划 | C37 main `fc6d6b5`（原 docs 分支 `32bb53b`）+ C40（本文） |
| D14 | C09 审计 | C09 `1ba9316`（只审计，不修复数据） |
| D15 | C09 审计 | C09 `1ba9316`（只审计，不修复数据） |
| D16 | C11 统一特征说明 | C11 未统一，仍未修复；提交 `—` |

### 5.2 main 哈希纠正

C08 旧稿记录的部分哈希来自更早分支，不是当前 main 合并提交：

- C05 / D06：旧 `eec8c8c` → 当前 main `4f7cae1`；
- C06 / D07：旧 `d99aab9` → 当前 main `12b8239`；
- C07 / D08：旧 `5fe2556` → 当前 main `4ed2f75`。

D01 和 D02 是两项独立的冲突修复：C28 只修推荐候选过滤/API 校验，C19 只修
SocialMF 社交正则更新方向；不能把 C19 写成 D01，也不能把 C23 写成 D02。
C30 负责发布入池、探索位和缓存失效，C34 负责有界 LRU+TTL 与相似度预计算，
两者共同关闭 D09。

### 5.3 原 C08 “待修 C19/C23/C28”说法处理

原稿开头把 C19/C23/C28 写成未来计划，并给出未经确认的一对一映射。本版已
删除这种说法，替换为当前 main 的实际提交和证据；C40 自身不计入“16 项全部
已修复”。D14/D15 是保留的数据事实，D16 是未修复项。
