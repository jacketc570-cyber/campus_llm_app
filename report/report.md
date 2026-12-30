# 面向校园社群的大模型推荐与内容审核平台

## 实验报告（定稿）

- 团队：A（Chen WeiWen，GitHub `jacketc570-cyber`）与 B（廖世豪，GitHub `liaoshihao2026`）
- 项目仓库：`jacketc570-cyber/campus_llm_app`
- 报告日期：2026-12-30
- 代码基线：`release/day10-submission` 的 `1af8374`（C42）；正式实验数据由 C37 生成，干净环境验收由 C41 完成
- 数据生成 seed：`20260101`
- 报告源文件：`report/report.md`；定稿 PDF：`report/final_report.pdf`

> 数据来源约定：本报告的性能与实验数字均来自 `reports/` 下的 JSON/Markdown；
> 表格后标明文件与字段。C37 的 `reports/manifest.json` 记录了 8 个复现步骤、
> 输出文件 SHA256 和 62 个通过的 unittest。C41 在干净虚拟环境中复跑 62/62
> 测试与 8/8 复现，见 `reports/verification.md`。历史 `reports/baseline_rerun.json`
> 是 C08 对 baseline-v0 的隔离重跑快照，不能与当前修复后的 reports 混用。

## 摘要

本项目面向校园社群中“信息多、用户冷启动、内容需要审核”的场景，完成了一个
可离线运行的推荐与内容审核平台。系统默认使用 ItemKNN 做 Top-K 推荐，使用
兼容 mock 与 OpenAI 风格远程服务的 LLM 客户端做内容审核，并在 FastAPI 后端
提供身份、发布、推荐流、审核记录四个功能区。

在数据审计、正确性修复与评测协议统一之后，主要结果如下：

- 数据包含 320 个用户、60 条内容、5290 条交互、971 条社交边和 900 条审核文本
  （`reports/data_audit.json → counts`）。
- 在 900 行按完整原文分组的切分上，逻辑回归、KNN、朴素贝叶斯和 CART 的对照中，
  验证集 Macro-F1 最高的三种模型同为 `0.8959`；测试集上 NB 与 KNN 的
  Macro-F1 同为 `0.9065`（表 3，`reports/supervised.json`）。
- 逻辑回归经 12 组参数 ×3 个 seed 的搜索，选中 `lr=0.2, l2=0.01, epochs=200`，
  验证集 Macro-F1 均值 `0.895783`，在 train+val 重拟合后的测试集
  Accuracy=`0.8596`、Macro-F1=`0.8312`（表 4）。
- 推荐对比中 ItemKNN 的 P@10 为 `0.2153`，高于 Popularity、MF 与 SocialMF；
  修复 SocialMF 方向后，其 P@10 从 `0.1422` 提升到 `0.1950`；冷启动回退将其
  scorable P@10 从 `0.0353` 提到 `0.0529`，但仍不建议用它替换 ItemKNN 主推荐
  （表 5、表 6）。
- LLM 审核在 200 条文本上的 Accuracy=`0.8250`、Macro-F1=`0.8091`；96 条
  flagged 的标签触发词支持从旧规则的 `64/96` 提升到 `96/96`。`96/200` 是
  flagged coverage，不是证据正确率（表 7）。
- 性能优化后，单用户冷 P95 从 `1.438 ms` 降到 `1.089 ms`（-24.3%），批量冷
  P95 从 `4.257 ms` 降到 `2.302 ms`（-45.9%）；缓存从无界增长（600 条）变为
  256 条上限。代价是 batch_hot P95 上升 13.8%，报告如实保留（表 8）。
- `scripts/reproduce.py` 的 8 个步骤全部通过，`python -m unittest discover -s tests -v`
  的 62 个测试全部通过（`reports/manifest.json → summary`）。

## 1. 需求与目标

### 1.1 业务背景

校园社群同时存在三类问题：

1. 用户面对大量内容，需要个性化推荐，并且推荐结果应排除已读内容；
2. 新用户交互少，单纯协同过滤容易给出无意义或退化的排序；
3. 用户发布内容中可能出现广告、辱骂、隐私泄露等风险，需要审核、证据与
   可追踪记录，且通过审核的新内容要能进入推荐流。

### 1.2 功能需求

- 使用固定校园用户、内容、交互、社交和文本数据完成离线实验；
- 提供 ItemKNN、MF、SocialMF、Popularity 等推荐算法及 P@K/R@K、冷启动和
  覆盖率指标；
- 提供有监督内容分类、聚类、调参与可视化；
- 提供 LLM 审核、结构化输出、证据抽取、解析失败重试、后端降级与元信息；
- 提供登录、发布审核、推荐流、审核记录四个功能区；
- 审核通过的新内容进入内存推荐池；不推荐自己的内容；提供探索位；
- 提供 API 与批量推荐；错误可定位；发布后缓存不能返回过期结果；
- 提供可复现实验脚本、测试、性能基准和运行文档。

### 1.3 非功能目标

- **离线优先**：默认 mock LLM，无需 GPU、网络或外部 key；
- **可解释**：推荐理由、审核标签、置信度和证据可见；
- **安全性**：前端不把动态内容拼进 HTML；API 不返回 API key；
- **可复现**：固定 seed、manifest、输出文件 SHA256 和全量测试；
- **性能**：有界 LRU+TTL 缓存、预计算相似度、批量按 `k` 分组；
- **边界清楚**：原型不做生产级鉴权、持久化、限流和 HTTPS；这些是已知限制，
  不把本地 mock 结果描述成生产 SLA。

## 2. 系统架构与数据流

### 2.1 模块划分

**表 1：模块职责**

| 模块 | 主要职责 |
|---|---|
| `app/main.py` | FastAPI 路由、启动预热、发布审核、推荐/批量/统计/审核记录接口 |
| `app/static/index.html` | 单页四功能区，安全 DOM 渲染，表单、可访问性和移动端布局 |
| `ml/data.py` | 六张 CSV 加载、矩阵构建、文本字符矩阵、社交边、切分辅助 |
| `ml/supervised.py` | LogisticRegression、KNN、GaussianNB、CART |
| `ml/cluster.py` | K-Means、轮廓系数、K 选择和迭代历史 |
| `ml/recommend.py` | Popularity、ItemKNN、MF、SocialMF、ColdStartSocialMF |
| `ml/recommend_service.py` | 候选、排序、解释、探索位、LRU+TTL 缓存、单查/批量统一入口 |
| `ml/llm_client.py` | mock/真实后端选择、审核 JSON 校验、重试、证据与降级元信息 |
| `ml/train.py` | 有监督、聚类、推荐、LLM 基线训练入口 |
| `scripts/reproduce.py` | 8 步离线复现与 manifest 生成 |
| `scripts/bench_api.py` | 本地 HTTP 性能基准与阶段剖析 |

### 2.2 在线请求链路

- 浏览器访问 `GET /` 得到单页前端。页面加载后、登录后、发布后或点击刷新时
  调用相应 API。
- `POST /api/publish`：校验 `user_id` 和 `text` → 调用
  `LLMClient.moderate(text)` → 写入内存审核记录 → 仅当 `label=="normal"` 时
  调用 `RecommendService.add_published_item()`，生成 `pNNNN` 并清空推荐缓存。
- `GET /api/recommend`：校验 `user_id` 和 `1≤k≤50` → 在服务内部查
  `user_id:k` 缓存 → 未命中时使用预计算的 top-k 掩码相似度对单用户行打分 →
  过滤已读和本人原始内容 → 生成基础推荐与最多一个探索位 → 写入缓存。
- `POST /api/recommend/batch`：先校验每个条目、查缓存，把合法未命中条目按 `k`
  分组，在一组内复用一次矩阵乘；结果按原顺序返回，单条错误隔离。
- `GET /api/stats` 暴露原始数据计数、LLM 后端、预热耗时和缓存观测；
  `GET /api/audit` 返回最近的审核记录。

所有业务状态都在进程内存中：发布内容池、审核记录和推荐缓存都在服务重启后
清空；原始 `data/*.csv` 不被发布接口写回。这一点是原型边界，不是持久化实现。

API 的完整请求、响应、字段和错误码见 [docs/api.md](../docs/api.md)；启动与
四功能区演示见 [README.md](../README.md)。

## 3. 数据审计与实验口径

### 3.1 数据规模

**表 2：六张数据集与审计检查**

| 数据集 | 行数 | 审计结论 |
|---|---:|---|
| `users.csv` | 320 | 无空值，用户编号被交互/社交/情境引用 |
| `items.csv` | 60 | 无空值，owner 外键有效 |
| `interactions.csv` | 5290 | `(user_id,item_id)` 5290/5290 唯一，外键有效 |
| `social.csv` | 971 | 无自环、无双向重复；边权范围合法 |
| `texts.csv` | 900 | 标签属于固定四类；文本存在重复与标签冲突 |
| `context.csv` | 5290 | 与 interactions 的 user/item/hour 逐行对齐 |

来源：`reports/data_audit.json → counts、checks`。审计中的
`six_datasets_loaded`、`no_missing_values`、`foreign_keys`、
`unique_user_item_pairs`、`social_no_self_loop_or_reciprocal_duplicate`、
`context_alignment`、`context_is_evening_consistent` 均为 pass；
`is_evening=1` 共 1333 行，与 `hour>=18` 一致。

### 3.2 审计发现及其处理

- 900 行文本只有 **121 条唯一文本**，重复 779 行；**49 个唯一文本有多个标签，
  覆盖 408 行**。因此实验切分不能按行随机切分，而使用
  `group_stratified_split`：同一完整原文只进入一个集合；分层时取组内多数
  标签，但原始行标签不改写（`ml/evaluation.py`、`reports/label_audit.csv`）。
- 交互时间实际从 2026-03-01 到 `2028-06-17`，跨度约 **839.96 天**。本报告
  不把它解释为“14 天”，也不据此声称做过严重的时间外推评估。
- 20 个训练交互数 `<3` 的冷用户中，有 3 个用户在测试集没有任何交互
  `u0286`、`u0307`、`u0320`；另有 1 个用户 `u0320` 没有任何交互。
  因此冷启动同时报告 raw（20 人）与 scorable（17 人）两个分母。
- 文本特征 `build_text_matrix` 实际实现是**字符级 unigram 计数**；注释仍写
  “词袋 + 二元特征”，该注释与实现未统一，是仍需关闭的缺陷 D16。

来源：`reports/data_audit.json → warnings`、`reports/label_audit.csv`、
`ml/data.py`。数据生成 seed 为 20260101，生成参数与实际行数的差别保留在
缺陷台账 D14/D15。

## 4. 有监督分类、聚类与超参数实验

### 4.1 评测纪律

有监督主对照使用全部 900 行文本，按完整原文分组后再按多数标签分层切分，
seed=42，比例为 0.6/0.2/0.2：训练 538 行、验证 184 行、测试 178 行。
模型参数只根据验证集选择，最终模型在 train+val 上重拟合，测试集只评估一次。
来源：`reports/supervised.json`，`ml/evaluation.py → group_stratified_split`。

**表 3：有监督模型对照**

| 模型 | 选中参数 | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1 |
|---|---|---:|---:|---:|
| LogisticRegression | `lr=0.2, l2=0.001` | 0.8959 | 0.8427 | 0.8139 |
| GaussianNB | — | 0.8959 | 0.9157 | 0.9065 |
| CART | `max_depth=6` | 0.8959 | 0.9045 | 0.8902 |
| KNN | `k=3` | 0.8589 | 0.9157 | 0.9065 |

来源：`reports/supervised.json → results`。测试集上 NB 与 KNN 的 Macro-F1 同为
`0.9065`；不把验证集并列的多个模型强行说成单一最优。

### 4.2 逻辑回归与 K-Means 调参

逻辑回归单独做了 12 组参数 × 3 个随机初始化 seed（7、17、27）的搜索，
共 36 个 trial，以验证集 Macro-F1 的 3-seed 均值为选择依据。最终选中
`lr=0.2, l2=0.01, epochs=200`，均值 `0.895783`，标准差 `0.000168`，
最佳 seed=27。选定后在 train+val（722 行）重拟合，测试（178 行）只评估一次：
Accuracy=`0.8596`，Macro-F1=`0.8312`。

K-Means 使用行 L2 归一化的 320×60 交互矩阵，搜索 `k=2…8` × 初始化
seed 42/43/44，共 21 个 trial，按 3 个 seed 的平均轮廓系数选择。选中
`k=2`，平均 silhouette=`0.143334`，标准差=`0.000075`，平均 inertia=`205.131781`。

**表 4：两个搜索的选中结果**

| 任务 | 搜索规模 | 选中配置 | 验证/内部指标 | 最终 test |
|---|---|---|---|---:|
| LogisticRegression | 12 配置 ×3 seed = 36 trial | `lr=0.2, l2=0.01, epochs=200` | val Macro-F1 mean=0.895783 | Acc=0.8596, Macro-F1=0.8312 |
| K-Means | 7 个 k ×3 seed = 21 trial | `k=2` | mean silhouette=0.143334 | 无标签 test；不声称业务分群准确率 |

来源：`reports/search_logreg.json → selected、final_test、search`；
`reports/search_cluster.json → selected、search`。以上数值来自 C37 重新生成的
reports，不能与历史提交中的旧选中值混用。

- 图 1 展示选中逻辑回归配置在不同 seed 下的验证集 Macro-F1；
- 图 2 展示对应 3 个 seed 的训练损失曲线，损失有震荡，因此不能只看最后一轮
  loss 选参；
- 图 3、图 4 分别展示 `k=2` 三个初始化的 inertia 收敛和不同 k 的 silhouette
  分布。

![图 1：选中配置的验证集 Macro-F1 曲线](../reports/figures/logreg_val_curve.png)

*图 1  逻辑回归 3 个 seed 的验证集 Macro-F1；数据源
`reports/search_logreg.json`、`reports/curves/logreg.csv`。*

![图 2：选中配置的训练损失曲线](../reports/figures/logreg_loss.png)

*图 2  选中配置 3 个 seed 的训练损失；数据源同图 1。*

![图 3：k=2 的三个 seed inertia 曲线](../reports/figures/kmeans_inertia.png)

*图 3  K-Means 在 k=2 下的收敛曲线；数据源
`reports/search_cluster.json`、`reports/curves/kmeans.csv`。*

![图 4：不同 k 的 silhouette 分布](../reports/figures/kmeans_silhouette.png)

*图 4  K-Means 的 k=2…8 跨 seed 轮廓系数；数据源
`reports/search_cluster.json`。*

轮廓系数绝对值 `0.143334` 偏低，且只有 2 个簇，因此本报告只声称“在当前
候选 k 中内部指标最优”，不把 k=2 解释为已经得到稳定的校园用户类型。

## 5. 推荐系统、SocialMF 修复与冷启动

### 5.1 实验口径

推荐实验按用户做 80/20 留出：`ml.train._leave_out(R, ratio=0.2, seed=42)`，
训练 4320 条交互、测试 970 条，320 个用户、60 个内容，top-10。冷用户定义
为训练交互数 `<3`：raw 分母 20 人，scorable 分母只保留测试交互数 `>0` 的
17 人，`u0286`、`u0307`、`u0320` 只进入 raw。来源：
`reports/recommend_compare.json → protocol`。

### 5.2 模型对比

**表 5：推荐模型与冷启动指标**

| 模型 | P@10 | R@10 | 冷 raw P@10 (20 人) | 冷 scorable P@10 (17 人) | 物品覆盖@10 | 用户命中率@10 |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 0.127813 | 0.421649 | 0.030000 | 0.035294 | 0.866667 | 0.521875 |
| ItemKNN | 0.215312 | 0.710309 | 0.045000 | 0.052941 | 1.000000 | 0.737500 |
| MF | 0.178125 | 0.587629 | 0.020000 | 0.023529 | 1.000000 | 0.612500 |
| SocialMF | 0.195000 | 0.643299 | 0.030000 | 0.035294 | 1.000000 | 0.675000 |
| SocialMF + ColdStart | 0.195937 | 0.646392 | 0.045000 | 0.052941 | 1.000000 | 0.684375 |

来源：`reports/recommend_compare.json → results`。P@K 的候选必须从训练集中
排除已交互物品；R@K 的分母是测试集全部交互。ItemKNN 的整体 P@10 最高，
冷启动回退和主推荐不应混为一个模型结论。

### 5.3 SocialMF 方向修复与冷启动回退

SocialMF 的目标函数含
`+alpha * Σ W_ij ||P_i - P_j||^2`。原实现使用
`P_i += lr * alpha * diff`（`diff=Σ W_ij(P_i-P_j)`），更新方向与目标函数
的负梯度相反，社交项把相邻用户向量推远。C19 修正为沿负梯度方向更新；同一
seed、同一 80/20 切分下的结果如下：

**表 6：SocialMF 修复前后与冷启动回退**

| 配置 | 全体 P@10 | 冷 raw P@10 (20) | 冷 scorable P@10 (17) |
|---|---:|---:|---:|
| C18 before：方向未修复的 SocialMF | 0.142188 | 0.010000 | 0.011765 |
| C19：方向修复后的 SocialMF | 0.195000 | 0.030000 | 0.035294 |
| C21：ColdStartSocialMF（beta=0.0） | 0.195937 | 0.045000 | 0.052941 |

来源：`reports/coldstart_before.json → overall、cold`；
`reports/recommend_compare.json → results、validation、deployment`。
其中 C21 的验证集只用于选择 `cold_weight`，五个候选
`{0.0, 0.25, 0.5, 0.75, 1.0}` 在验证集上选了 `0.0`；因此“社交邻居混合分支”
没有在最终权重中生效，冷启动收益来自 ItemKNN/Popularity 回退（训练不足时
社交邻居本身也可能不可靠）。

部署结论：**不将 ColdStartSocialMF 作为全局主推荐替换 ItemKNN**。ItemKNN
整体 P@10 为 `0.215312`，高于混合模型的 `0.195937`；在已采用 SocialMF 的
系统中，可把冷启动回退作为局部补丁。该决策来自
`reports/recommend_compare.json → deployment`。

在线服务使用 ItemKNN(topk=30) 作为基础推荐，预览服务层同时负责过滤已读/
本人内容、探索位、缓存与批量结果；离线推荐指标与在线 mock 推荐服务不是同一
条执行链路，报告不把离线 P@10 冒充线上 A/B 结果。

## 6. 大模型审核、证据与降级

### 6.1 设计

`LLMClient` 支持 `mock` 与 OpenAI 风格远程后端。默认 `mock/offline-mock`
按触发词做规则审核，不访问网络。真实后端返回 JSON 时校验：

- `label` 只能是 `normal/ad/abuse/privacy`；
- `confidence` 在 `[0,1]`；
- `evidence` 是字符串；
- 解析前剥离 Markdown 代码围栏；失败时附“只返回 JSON”的修复提示重试，
  默认最多 3 次；
- 网络异常最多重试 `max_network_attempts` 次，耗尽后回退 mock 并标记
  `degraded/mode/network_attempts/fallback_reason`；
- 未知 backend 显式落到 mock，不把模型名误报成 Qwen；
- 结果不包含 API key。

审核证据不是固定截取前 12 字，而是按标签的触发词定位后取原文连续窗口；
`evidence_status` 区分 `normal`、`matched`、`no_match`。来源：
`ml/llm_client.py`、`docs/api.md → 审核记录/audit 对象`。

### 6.2 结果

**表 7：200 条文本上的审核指标**

| 指标 | 数值 | 口径 |
|---|---:|---|
| Accuracy | 0.8250 | 固定 200 条、标签与预测比较 |
| Macro-F1 | 0.809132 | 固定四类宏平均 |
| flagged coverage | 96/200 (0.48) | 预测为非 normal 的比例，不是证据正确率 |
| flagged 标签计数 | privacy 19 / abuse 42 / ad 35 | normal 104 条 |
| 证据在原文中 | 96/200 | 仅对非 normal 预测统计 |
| 标签触发词支持（旧规则） | 64/96 | C01 的 `text[:12]` |
| 标签触发词支持（C23 窗口） | 96/96 | 标签触发词所在原文窗口 |
| parse failure / degraded | 0 / 0 | mock 调用 |
| attempts 总数 / 重试 trial | 200 / 0 | 200 条各尝试 1 次 |
| mode / network_attempts | mock / 0 | 本轮没有真实网络请求 |

来源：`reports/llm.json`、`reports/llm_compare.json → classification、flagged、
evidence、quality`。96/200 与 64/96 的含义不同：前者是 200 条里 96 条被模型
标为非 normal，后者是在这 96 条中旧证据片段包含对应标签触发词的数量；C23
改为触发词窗口后支持数为 96/96。证据“在原文中”只是可回溯性，不等于证据
语义充分或标签一定正确。

### 6.3 边界

本轮 LLM 指标来自规则 mock，不能外推为真实 Qwen/DeepSeek 等模型的质量。
真实后端若网络或 JSON 失败会回退 mock，响应中保留 `degraded=true` 与
`fallback_reason`；调用方应检查这些字段。当前 `published` 仍只按
`audit.label=="normal"` 判定，没有置信度阈值或人工复核层，这是原型的
安全边界。

## 7. 性能优化与缓存

基准使用真实本地 HTTP（`uvicorn` 单进程、`http.client` 持久连接）、并发 1、
每组 100 个请求、固定 250 人用户池；冷/热分母分开，热场景预热不计时，百分位
为线性插值。数据：320 用户、60 内容、5290 交互，LLM 为 mock/offline-mock。
详细方法与原始样本见 [docs/performance.md](../docs/performance.md) 和
`reports/perf_before.json`、`reports/perf_after.json`。

**表 8：端到端 P50/P95/P99**

| 场景 | before P50 | after P50 | before P95 | after P95 | P95 变化 | before P99 | after P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| single_cold | 1.0879 | 0.6394 | 1.4380 | 1.0890 | -24.3% | 1.6079 | 1.3682 |
| single_hot | 0.5405 | 0.5237 | 0.8275 | 0.7819 | -5.5% | 0.9799 | 1.1108 |
| batch_cold | 3.4373 | 1.7311 | 4.2573 | 2.3015 | -45.9% | 4.4396 | 2.4013 |
| batch_hot | 0.9729 | 1.0784 | 1.3965 | 1.5893 | +13.8% | 1.6363 | 2.0171 |

来源：`reports/perf_before.json`、`reports/perf_after.json` 的 `scenarios[]`
的 `p50_ms/p95_ms/p99_ms`；P95 变化按 `(after-before)/before×100%` 计算。

**表 9：缓存观测**

| 指标 | before | after |
|---|---:|---:|
| 结束 `cache_size` | 600 | 256 |
| `cache_capacity` | 无上限 dict | 256 |
| `cache_ttl_sec` | 无 TTL | 60.0 |
| `cache_hits` | — | 620 |
| `cache_misses` | — | 605 |
| `cache_evictions` | — | 349 |
| `cache_hit_rate` | — | 0.5061 |

来源：`reports/perf_after.json → server.stats_end`；命中率包含
single_hot/batch_hot 的预热命中（按场景拆分见 `docs/performance.md` §4.3），
不是生产流量命中率。`cache_hits/cache_misses/cache_evictions` 是累计值；
`invalidate_cache()` 只清空条目，不回退计数。

**表 10：single_cold 进程内阶段 P95（ms）**

| 阶段 | before | after | 变化 |
|---|---:|---:|---:|
| 校验 | 0.0016 | 0.0005 | -68.8% |
| 打分 | 0.4418 | 0.0034 | -99.2% |
| 排序 argsort | 0.0065 | 0.0019 | -70.8% |
| 候选生成/首条组装 | 0.0556 | 0.0346 | -37.8% |
| 解释生成 | 0.0359 | 0.0201 | -44.0% |
| 序列化 | 0.0352 | 0.0189 | -46.3% |
| 其他（缓存/后续组装） | 0.0349 | 0.0201 | -42.4% |
| service 总耗时 | 0.5730 | 0.0785 | -86.3% |
| service 总计 + 序列化 | 0.6075 | 0.0992 | -83.7% |

来源：`reports/perf_after.json → before_stage_profile.stages` 与
`stage_profile.stages`。阶段数据是进程内插桩，不含 HTTP/FastAPI/uvicorn 开销；
各阶段 P95 不可相加，不能把 `0.5730→0.0785` 当成 HTTP P95 降幅。阶段边界：
校验=`_validate_request`；打分=基线 `model.score(R)` / 优化后 `_score_row(i)`；
排序=实际 `argsort`；候选生成=从 argsort 结束到首次 `LLM.explain` 开始；
解释=所有 `LLM.explain` 累计；序列化=服务返回后 `json.dumps+encode`；其他=
总 service 时间减以上阶段。

解释：

- C34 在启动时预算 ItemKNN top-k 掩码相似度，单用户只计算所需行；批量同 k
  组只做一次矩阵乘，因此冷请求和批量冷请求明显下降；打分阶段 P95 从
  `0.4418 ms` 降到 `0.0034 ms`。
- 缓存由无界 dict 变为容量 256、TTL 60 秒的 LRU；600 个唯一 key 最终只保留
  256 个。发布入池调用 `invalidate_cache()`，C32 测试验证 `cache_size` 从
  1 变 0 且新内容可作为其他用户探索位出现。
- 热路径本来已经命中 dict 缓存，C34 的 LRU/TTL 记账与 TTL 检查是常数开销；
  batch_hot 的 P95/P99 分别上升 13.8%/23.3%，单用户 hot 的 P99 也上升 13.4%。
  不能把本优化描述为“所有指标都更快”。
- 本基准是单次、单机、localhost、并发 1、mock LLM；不能等同于线上 QPS、
  真实模型延迟或推荐效果。

## 8. 可解释性与安全

### 8.1 推荐解释

基础推荐的 `reason` 由 `RecommendService` 调用 `LLMClient.explain` 生成，
输入是类别模板“与你关注方向相近的《类别》内容”；mock 后端返回固定风格的
中文句。推荐卡片同时展示 `item_id`、类别、分数、理由和 `exploration` 标记，
让使用者能从条目级别核验来源。该理由是模板式解释，不是 SHAP 或因果归因；
真实模型下可能出现更自然但不可逐项验证的表述，需要另行评估。

### 8.2 审核解释

审核结果展示标签、置信度、原文证据窗口、`evidence_status`、解析/网络尝试
和降级标记。证据窗口由标签触发词定位，便于回溯原文；它仍然只是规则可解释
信号，不等于语义充分性证明。

### 8.3 前端与密钥安全

- 前端动态文本统一通过 `textContent` / `createTextNode` 写入，没有拼接
  动态 `innerHTML`；C31 的页面也补充了 label、aria-live、键盘焦点、移动端
  单列布局。
- 当前自动化测试覆盖 API 与页面入口，不覆盖真实浏览器自动化；浏览器演示
  属于人工验证范围。
- API 返回的审核结果不包含 `LLM_API_KEY`，C26 的测试覆盖成功与降级路径；
  README 只使用 `<your-api-key>` 占位符，`.env*` 被 git 忽略且不会被应用
  自动加载。

## 9. 缺陷修复与已知局限

### 9.1 已处理的核心缺陷

**表 11：C08 台账的当前处理摘要**

| 编号 | 问题 | 当前处理/证据 |
|---|---|---|
| D01 | 推荐候选条件写成 `R[i,j]>0`，返回已读 | C28 改为 `R[i,j]==0`；C32 的推荐/API 测试覆盖 |
| D02 | SocialMF 社交项更新方向反了 | C19 修正；`docs/coldstart.md` 的 before/after 与表 6 |
| D03 | 证据固定 `text[:12]`，无触发词定位 | C23 改为标签触发词窗口；触发词支持 64/96→96/96 |
| D04 | JSON 解析失败静默回退 normal | C24 增加 schema 校验、修复提示、重试与 degraded；`tests/test_llm.py` |
| D05 | mock 无 profile，模型名误落 Qwen | C25 增加 `mock/offline-mock` profile 与未知 backend 显式降级 |
| D06 | 逻辑回归偏置梯度按 mean 缩小 | C05 修复；`tests/test_supervised.py` 有限差分/损失测试 |
| D07 | K-Means 初始 labels、重复拟合和空簇边界 | C06 修复；`tests/test_cluster.py` |
| D08 | `is_weekend` 实际由 hour 生成 | C07 改为 `is_evening`；数据审计 `context_is_evening_consistent=pass` |
| D09 | 发布不入池、缓存无上限/TTL/失效 | C30 发布入池与探索位，C34 LRU+TTL、缓存失效和统计；`tests/test_app.py` |
| D10 | 前端动态值拼进 `innerHTML` | C31 改用文本节点、aria-live/label；无浏览器自动化测试，保留人工验证边界 |
| D11 | 文本重复和标签冲突 | 组切分避免同一原文跨集合；标签审计记录冲突；未重新标注 |
| D12 | 冷启动分母混入 3 个不可评分用户 | C18 起同时报告 raw/scorable；C21 沿用 17 人 scorable |
| D13 | 任务书表 2、包自带 reports、baseline_rerun 数字不一致 | C37 依据当前代码重新生成 reports，历史 `baseline_rerun.json` 保留为 baseline-v0 快照；最终逐条关闭以更新后的缺陷台账为准 |
| D14 | 交互时间跨度约 840 天而生成器注释/参数易误解 | 数据审计如实记录；不把本数据当成 14 天或严格时间外推 |
| D15 | 生成目标 6400 与实际 5290 的差异 | 报告按实际 5290 写；生成数据边界保留 |
| D16 | `build_text_matrix` 注释写词袋+二元，实际字符 unigram | 本报告按字符 unigram 描述；注释仍未统一，属于已知待修文档/实现注释问题 |

来源：`docs/defect_register.md`（C08 编号）、`docs/coldstart.md`、
`tests/`、`reports/` 与对应代码。D14–D16 是数据/文档事实，不在本报告中
被包装成已经修复。完整的逐条关闭表以最终 `docs/defect_register.md` 为准。

### 9.2 系统局限

- **无鉴权**：`/api/login` 只检查用户存在性，不签发 token/session；所有请求
  以调用方传入的 `user_id` 为准，不能用于公网多租户部署。
- **内存态**：审核记录、发布内容池、缓存都在进程内存，重启清空；发布内容
  不写回 `data/*.csv`。`/api/stats.items` 仍是原始 60 条。
- **默认 mock**：LLM 审核和推荐解释的默认后端是离线规则；真实后端需要环境
  配置，未在本次报告中做质量对比。真实后端失败会降级并带 `degraded`；
  `published` 目前只看 label，调用方必须检查降级字段。
- **数据局限**：文本重复/标签冲突保留、时间跨度异常、冷用户无测试交互；
  组切分只避免泄漏，不会创造更多真实标签。
- **可解释性局限**：推荐理由是模板式解释，审核证据是触发词窗口，不是
  SHAP、因果归因或语义蕴含证明。
- **性能局限**：性能结果来自本地 mock、单次、并发 1 的基准；batch_hot
  出现回退，不能把它写成“整体提速”或生产 SLA。
- **测试边界**：62 个 unittest 覆盖 API 与核心算法；前端没有真实浏览器
  自动化测试，真实 LLM 外网路径没有在本次报告中验证。

## 10. 复现与测试

C37 的 `scripts/reproduce.py` 在当前仓库执行 8 个步骤：数据审计、标签审计、
逻辑回归调参、K-Means 调参、`ml/train.py --all --epochs 40`、冷启动对比、
四张图、全量 unittest。当前 `reports/manifest.json` 记录 8/8 通过，62 个测试
全部通过，总耗时约 26.6 秒（本地机器）；每步的命令、seed、耗时、Git SHA 和
输出文件 SHA256 都在 manifest 中，日志在 `reports/reproduce.log`。

C41 又从零创建 `.venv` 并按 `requirements-dev.txt` 安装依赖复跑：62/62 测试、
8/8 复现、真实 HTTP 冒烟全部通过；干净环境为 Python 3.12.14、NumPy 2.6.0
（C37 正式报告为 NumPy 2.3.5），核心实验数值一致，只有 `supervised.json`
并列模型行的顺序与计时字段不同。详细记录见 `reports/verification.md`，
可复用冒烟脚本为 `scripts/smoke_release.py`。

```bash
# 安装开发依赖后
python -m unittest discover -s tests -v
python scripts/reproduce.py
```

复现结果以当前 `reports/manifest.json` 与各 `reports/*.json` 为准；性能基准
需要全新启动的本地服务，单独执行 `scripts/bench_api.py`，不包含在离线
reproduce 中。运行与 API 说明见 [README.md](../README.md) 与
[docs/api.md](../docs/api.md)。

## 11. 图表索引

### 图索引

| 编号 | 图名 | 数据/来源 |
|---|---|---|
| 图 1 | 选中逻辑回归配置的验证集 Macro-F1 | `reports/search_logreg.json`、`reports/curves/logreg.csv` |
| 图 2 | 选中逻辑回归配置的训练损失 | 同上 |
| 图 3 | K-Means（k=2）的三个 seed inertia 曲线 | `reports/search_cluster.json`、`reports/curves/kmeans.csv` |
| 图 4 | K-Means k=2…8 的 silhouette 分布 | `reports/search_cluster.json` |

### 表索引

| 编号 | 表名 | 数据/来源 |
|---|---|---|
| 表 1 | 模块职责 | `app/`、`ml/`、`scripts/`、`tests/`、`docs/` |
| 表 2 | 六张数据集与审计检查 | `reports/data_audit.json` |
| 表 3 | 有监督模型对照 | `reports/supervised.json` |
| 表 4 | 两个搜索的选中结果 | `reports/search_logreg.json`、`reports/search_cluster.json` |
| 表 5 | 推荐模型与冷启动指标 | `reports/recommend_compare.json` |
| 表 6 | SocialMF 修复前后与冷启动回退 | `reports/coldstart_before.json`、`reports/recommend_compare.json` |
| 表 7 | 200 条文本上的审核指标 | `reports/llm.json`、`reports/llm_compare.json` |
| 表 8 | 端到端 P50/P95/P99 | `reports/perf_before.json`、`reports/perf_after.json` |
| 表 9 | 缓存观测 | `reports/perf_before.json`、`reports/perf_after.json` |
| 表 10 | single_cold 阶段 P95 | `reports/perf_after.json → stage_profile / before_stage_profile` |
| 表 11 | C08 台账当前处理摘要 | `docs/defect_register.md`、`tests/`、`reports/` |
| 表 12 | 团队分工与贡献汇总 | `docs/contribution.md`、`git shortlog -sn --no-merges` |

## 12. 5 分钟演示提纲

1. **0:00–0:40 架构与问题**：打开 README，说明单页四功能区、FastAPI、
   RecommendService、LLMClient 和默认 mock；指出 62 个测试与 8 步复现。
2. **0:40–1:50 四功能区演示**：登录 `u0008`，发布正常文本，看到 normal 与
   `p0001`；切到 `u0012`，在推荐流最后观察 `p0001` 的探索标记；发布
   `微信代写，私聊`，看到 ad 拦截与证据。强调发布者看不到自己的内容，
   重启会清空内存态。
3. **1:50–2:40 算法结果**：用表 3/表 5 说明有监督对照与推荐模型比较；
   展示 ItemKNN 的 P@10=0.2153、SocialMF 修复后 0.1950、冷启动回退
   0.0529 且 beta 选中 0.0，部署结论是不替换 ItemKNN。
4. **2:40–3:30 LLM 与可解释性**：展示表 7 的 Accuracy 0.825、Macro-F1
   0.8091，解释 96/200 是 flagged coverage，证据支持从 64/96 到 96/96；
   说明 JSON 重试、降级元信息和不泄露 key。
5. **3:30–4:20 性能与复现**：展示表 8–10 的 before/after、缓存 600→256、
   打分阶段下降；同时指出 batch_hot P95 +13.8% 的代价；切到终端展示
   `python scripts/reproduce.py` 的 manifest 与 62 个测试。
6. **4:20–5:00 局限与收尾**：无鉴权、内存态、mock 默认、字符 unigram/重复
   标签/时间跨度等数据边界，以及非生产 SLA；最后指向
    `docs/performance.md`、`docs/api.md` 和 `reports/manifest.json`。

## 13. 团队分工与贡献

两位成员按任务交错完成工作，Git 作者与提交记录可核对。截至 C42 共 42 个非合并
提交，A（Chen WeiWen）21 个、B（廖世豪）21 个；计划到 C46 双方各 23 个，任务
与交付物一一对应。本项目没有逐项精确计时，贡献比例按任务分工、提交记录和
交付物工程量综合评估；双方确认工作量相当，贡献占比为 A **50.0%** / B
**50.0%**。完整分工、账号与依据见 [docs/contribution.md](../docs/contribution.md)；
报告数字到命令、seed 与输出字段的对应关系见
[docs/repro_index.md](../docs/repro_index.md)。

**表 12：团队分工与贡献汇总**

| 成员 | GitHub | 已完成任务（截至 C42） | 计划任务（至 C46） | 主要工程量 | 贡献占比 |
|---|---|---:|---:|---|---:|
| A（Chen WeiWen） | `jacketc570-cyber` | 21 | 23 | 评测协议与调参、SocialMF 修复与冷启动、LLM 证据与降级、推荐服务、性能基准、报告与验收 | 50.0% |
| B（廖世豪） | `liaoshihao2026` | 21 | 23 | 数据与标签审计、K-Means 与图表、发布入池与缓存、LLM/推荐/API 测试、README/API、缺陷台账、贡献与复现索引 | 50.0% |
| 合计 | — | 42 | 46 | — | 100.0% |

来源：`docs/contribution.md` §4、`git shortlog -sn --no-merges`（C42 后 A 21 /
B 21）。表内“已完成”不含 C43–C46 计划任务；贡献占比按双方确认的工程量口径
记录，不拆分小时数。答辩分工：A 主讲系统、算法、LLM、性能与复现；B 主讲数据、
测试、API/前端演示与发布。C43 报告由 A 定稿，C44 PPT 由 B 制作，C45 演示脚本
由 A 编写，C46 仓库发布由 B 完成。

## 附录：仓库交付物与数据来源

- 报告定稿：`report/final_report.pdf`、`report/final_report.docx`、`report/report.md`、
  `scripts/export_final_report.py`
- 分工与复现索引：`docs/contribution.md`、`docs/repro_index.md`
- 复现入口：`scripts/reproduce.py`、`reports/manifest.json`、`reports/reproduce.log`
- 实验数据：`reports/*.json`、`reports/curves/*.csv`、`reports/figures/*.png`
- 性能基准：`scripts/bench_api.py`、`reports/perf_before.*`、`reports/perf_after.*`
- 验收与冒烟：`reports/verification.md`、`scripts/smoke_release.py`
- 运行与 API：`README.md`、`docs/api.md`、`docs/performance.md`
- 架构：`docs/architecture.md`；数据字典：`docs/data_dictionary.md`
- 冷启动：`docs/coldstart.md`；缺陷台账：`docs/defect_register.md`
- 自动化测试：`tests/test_app.py`、`tests/test_llm.py`、`tests/test_recommend.py`
  等，共 62 个
