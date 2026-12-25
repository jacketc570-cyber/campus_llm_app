# 缺陷台账（C08）

> 项目：面向校园社群的大模型推荐与内容审核平台
> 团队仓库：`jacketc570-cyber/campus_llm_app`
> 分支：`fix/day02-core-correctness`（C07 基线）
> 当前基线提交：`5fe2556`（C07）
> 编写：B（GitHub：`liaoshihao2026`）
> 日期：2026-12-25
> 范围：只登记、不修业务代码；C08 只新增 `docs/defect_register.md` 和 `reports/baseline_rerun.json`。

## 0. 使用约定

- 本台账用 **D01–D16** 作为唯一引用键；最终报告和 C40 的关闭表直接引用这些编号，不再另编一套序号。
- 状态分为：**已修复 / 待修 / 待评估 / 待核实 / 待确认 / 记录**。
- 原始位置以 `baseline-v0`（C01，`729154c`）为准；修复后的代码和文档以当前 C07 分支为准。
- 已修复提交：C05 `eec8c8c`、C06 `d99aab9`、C07 `5fe2556`。
- 待修任务号：C09/C10/C11/C18/C40 来自 C03 `docs/data_dictionary.md` 的 DQ 表；C19/C23/C28 是 C08 任务书给出的计划任务示例，具体一对一映射仍需 A 确认（未确认处已标注）。
- 基线数字统一引用 `reports/baseline_rerun.json`；任务书表 2 和代码包自带 `reports/` 只作为对照，不作为本机复现结果。

## 1. 问题台账

| 编号 | 类别 | 位置 | 原始行为 / 现象 | 证据或复现 | 影响 | 状态 / 修复提交 / 计划任务 | 报告使用方式 |
|---|---|---|---|---|---|---|---|
| D01 | 推荐 / API 候选过滤 | `app/main.py:79`（baseline-v0 行号） | 注释要求“过滤已交互内容”，实际条件为 `R[i, j] > 0`，选出的是已经交互过的内容 | 见 §3.1 的命令；u0001 返回的 10 个候选全部已在 R 行中；与 `ml/recommend.py:108,116,128` 的 `R_train[i,j] == 0` 口径相反 | 推荐可重复推送已读内容；候选数可能不足 k；不能作为正确推荐结果展示 | **待修**；计划 C19（C08 任务书示例，待 A 确认） | 报告“接口/局限”引用；修复前不要用 `/api/recommend` 的候选说明推荐效果 |
| D02 | 推荐 / SocialMF 社交正则 | `ml/recommend.py:93-96` | 目标函数含 `+ alpha * sum W_ij ||P_i-P_j||^2`，更新却是 `P_i += lr*alpha*diff`，方向与负梯度相反（且系数不完全对应） | 见 §3.2 小图；R 全零时只看社交项，拟合后 P 距离由约 0.0258 变为 0.0290（变大） | 社交正则无法把相邻用户向量拉近；SocialMF 结果不能说明社交正则生效 | **待修**；计划 C23（C08 任务书示例，待 A 确认） | SocialMF 结果只作“待核实”；报告不能声称社交正则方向正确 |
| D03 | LLM 审核 / 证据 | `ml/llm_client.py:40-48` | 非 normal 标签的 `extract_evidence` 固定返回 `text[:12]`，不按命中词定位 | 见 §3.3；mock 对含“微信/代写”的文本返回 label=ad，但 evidence 是前 12 字，不含触发词 | 证据片段不一定支持标签；“证据在原文中”不等于“证据可信” | **待修**；计划 C28（C08 任务书示例，待 A 确认） | 报告审核章节引用 `96/200` 时须说明它只检验“片段在原文中”，不证明证据充分 |
| D04 | LLM 审核 / 解析与重试 | `ml/llm_client.py:89-102` | JSON 解析失败只回退为 `normal/0.0/""`，没有 schema 校验、重试或错误上报 | 代码路径：`json.loads` 异常 → 固定 normal；`chat` 异常也会回退 mock | 真实模型输出异常时被静默当成 normal，审核结果可能漏拦 | **待修**；计划 C28（待 A 确认） | 报告中说明大模型模块的降级边界；不能把降级结果当模型准确率 |
| D05 | LLM 审核 / 后端标识 | `ml/llm_client.py:20-26, 54-56` | `PROFILES` 没有 `mock`；默认 mock 时 model 落到 `local` 的 `Qwen2.5-7B-Instruct` | `LLMClient(backend="mock").model` 及 `reports/llm.json` 的 model 显示 Qwen，backend 仍为 mock | `/api/stats` 与报告会把离线 mock 误显示成 Qwen 模型 | **待修**；计划 C28（待 A 确认） | 报告必须写“实际后端为 mock，model 字段当前显示 Qwen 是已知问题”；不能据此声称已接入 Qwen |
| D06 | 有监督 / 逻辑回归梯度 | `ml/supervised.py:40-41`（baseline-v0）；修复后当前行 `ml/supervised.py:52-53` | 权重梯度按样本求和（`X.T @ err`），偏置却用 `err.mean(axis=0)`；同一损失口径不一致 | C05 diff；`tests/test_supervised.py` 有限差分与偏置梯度测试 | 偏置梯度被缩小为 1/n，模型优化与报告中的损失口径不一致 | **已修复：C05 `eec8c8c`**；改了 `ml/supervised.py`；测试 `tests/test_supervised.py`（3 个） | 报告 LR 部分引用 C05；说明修复前后口径；不要把 baseline-v0 的旧结果当修复后结果 |
| D07 | 聚类 / K-Means 初始化与重复拟合 | `ml/cluster.py:10, 44-46`（baseline-v0） | 初始 labels 全 0；第一次分配若恰好全归簇 0 会提前 break；`choose_k` 每个 k 调用两次 kmeans | C06 diff；`tests/test_cluster.py` 中 k=1、可复现、边界、调用次数和空簇测试 | k=1 时质心/inertia 不按最终均值计算；choose_k 耗时翻倍 | **已修复：C06 `d99aab9`**；改了 `ml/cluster.py`；测试 `tests/test_cluster.py`（5 个） | 报告 KMeans 部分引用 C06；baseline_rerun 仍是 baseline-v0 的旧实现，报告需区分 |
| D08 | 数据 / 情境字段语义 | `scripts/gen_data.py:147-148`（baseline-v0） | `is_weekend` 实际由 `hour >= 18` 生成；字段名和内容不符 | C07 diff：改为 `is_evening`，更新 `data/context.csv` 表头和 3 个文档；`is_evening=1` 共 1333 行 | 直接把 is_weekend 当“周末”会误解用户情境；下游特征可能误用 | **已修复：C07 `5fe2556`**；改了 `scripts/gen_data.py`、`data/context.csv`、`docs/architecture.md`、`docs/data_dictionary.md`；**没有新增专项自动化测试** | 报告字段说明统一用 `is_evening`；引用 baseline-v0 数据时注明旧字段名；建议后续补 context 字段测试 |
| D09 | 服务 / 缓存 / 发布入池 | `app/main.py:33, 57-89` | 推荐缓存是无 TTL/LRU/失效的内存字典；发布只返回 published 并记录审核，不把内容加入 items/R | 代码：缓存键仅 `f"{user_id}:{k}"`，发布成功分支无 R/items 写入；`/api/stats` 的 cache_size 可查看增长 | 新内容不进入推荐池；缓存过期/失效策略缺失；重启即丢 | **待修**；计划 C19（同组接口任务，待 A 确认） | 报告在“当前上线能力/局限”说明；不能声称发布即入池或缓存有 TTL |
| D10 | 前端安全 / XSS | `app/static/index.html:81-83` | 用模板字符串把 `text`、`reason`、`title`、`evidence` 等动态值直接拼进 `innerHTML`，没有转义 | 代码审阅；发布文本、推荐标题/理由和审核记录均进入 innerHTML | 恶意文本可在浏览器执行脚本或破坏页面 | **待修**；计划任务号待确认（后续前端/安全任务） | 报告“前端局限/安全”引用；不要展示为已修复 |
| D11 | 数据质量 / 文本重复与标签冲突 | `data/texts.csv` | 900 行仅 121 条唯一文本；重复 779 行；49 个文本字符串对应多个标签，覆盖 408 行 | 数据审计脚本（见 C03 `docs/data_dictionary.md` DQ-02）；可用 `Counter(text)` 和标签集合复算 | 按行随机切分会让同一文本副本进入训练/测试，抬高分类指标；标签冲突影响标注一致性 | **待评估**；计划 C10/C11（C03 DQ-02） | 报告数据质量/D2 实验设计引用；最终指标需说明是否采用去重/分组切分 |
| D12 | 评测 / 冷启动分母 | `ml/train.py:97-110` | `_leave_out` 后 20 个冷启动用户（Rtr<3）中有 3 个 Rte 无交互：u0286、u0307、u0320 | 数据审计（C03 DQ-06）；`cold_start_users` 的分母为 20，其中 3 人无法命中测试集 | 冷启动 P@K 分母含不可评分用户，口径偏低且不透明 | **待评估**；计划 C18（C03 DQ-06） | 报告冷启动指标引用 `baseline_rerun.json` 时说明 raw 口径；后续 C18 采用 raw/scorable 双口径 |
| D13 | 评测 / 基线数字不一致 | `docs/实验任务书.md`、`reports/`、`reports/baseline_rerun.json` | 任务书、代码包自带 reports、baseline-v0 隔离重跑三套数字不完全一致 | C08 已生成 `reports/baseline_rerun.json`；对比值见 §4；C03 已提示不一致 | 直接混用数字会导致报告不可复现；任务书声称可复现但本机结果不同 | **待核实**；计划 C40 解释差异 | 最终报告所有 baseline 数字只引用 `baseline_rerun.json`；任务书/自带 reports 仅作对照 |
| D14 | 数据生成 / 时间戳范围 | `scripts/gen_data.py:82` | `ts` 使用 `base + timedelta(hours=rng.randint(0, 60*24*14))`，实际跨度 2026-03-01 至 2028-06-17（839 天） | C03 DQ-01；本次数据审计复算 | 若本意是 14 天，时间特征/时间切分严重偏离；需确认单位 | **待确认**；计划 C09 审计（C03 DQ-01） | 报告数据规模/时间范围如实写 839 天；不要假设只有 14 天 |
| D15 | 数据生成 / 交互规模 | `scripts/gen_data.py:54-90` | 目标参数 `n_pos=6400`，实际文件 5290 行 | C03 DQ-05；`interactions.csv` 行数审计 | 样本规模与生成参数不一致；报告若只写 6400 会与实际文件不符 | **记录**；计划 C09 审计（C03 DQ-05） | 报告按实际 5290 写；说明 6400 是生成目标/去重后实际值 |
| D16 | 特征 / 注释与实现 | `ml/data.py:42-51` | 注释写“词袋 + 二元特征”，实现是字符级 unigram 计数 | C03 DQ-07；代码审阅；`build_text_matrix` 直接按字符计数 | 报告若声称使用了词级/二元特征会与代码不符；影响对模型可解释性的判断 | **待确认**；计划 C11 统一特征说明（C03 DQ-07） | 报告特征部分写“字符级 unigram”，不要写成词袋/二元特征 |

## 2. 已修复项核对

已修复项只列 C05/C06/C07 三个；C04 是冒烟测试，不是修复提交。

| 编号 | 修复提交 | 修改文件 | 对应测试 | 核对 |
|---|---|---|---|---|
| D06 | C05 `eec8c8c`（`fix(logreg): 统一损失口径并修正偏置梯度`） | `ml/supervised.py` | `tests/test_supervised.py`（3 个：偏置梯度 sum、有限差分、损失下降） | `python -m unittest discover -s tests -v` 在 C07 上通过 13 个 |
| D07 | C06 `d99aab9`（`fix(cluster): 修正 K-Means 初始标签与重复拟合`） | `ml/cluster.py` | `tests/test_cluster.py`（5 个：k=1、同 seed 复现、标签边界、choose_k 调用次数、空簇边界） | 同上，13 个测试通过 |
| D08 | C07 `5fe2556`（`fix(data): 将情境字段统一为 is_evening`） | `scripts/gen_data.py`、`data/context.csv`、`docs/architecture.md`、`docs/data_dictionary.md` | **没有新增专项测试**；C04 的 5 个 smoke 测试只检查 6 个 CSV 能加载，没有断言 context 列名 | 当前 C07 的 `data/context.csv` 表头已为 `is_evening`；13 个现有测试通过，但 C07 的字段名缺自动化守护 |

## 3. 可直接执行的复现示例

以下命令均在团队仓库根目录执行；不依赖网络、GPU 或额外数据写入。Python 环境与 `baseline_rerun.json` 的记录一致（Python 3.12.14 / NumPy 2.5.4 / Windows-11）。

### 3.1 u0001 的候选过滤（D01）

```python
import sys
import numpy as np
sys.path.insert(0, "ml")
import data as D
import recommend as RC

d = D.load_all("data")
R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
i = 0
S = RC.ItemKNN(topk=30).fit(R).score(R)
cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] > 0][:10]
print("user:", d["users"][i]["user_id"])
print("candidate_ids:", [f"i{j + 1:04d}" for j in cand])
print("all_candidates_already_interacted:", all(R[i, j] > 0 for j in cand))
```

现场输出：

```text
user: u0001
candidate_ids: ['i0055', 'i0007', 'i0019', 'i0002', 'i0035', 'i0015', 'i0042', 'i0005', 'i0050', 'i0010']
all_candidates_already_interacted: True
```

这与 `app/main.py:79` 的条件 `R[i, j] > 0` 完全一致，说明注释“过滤已交互内容”与实际行为相反。

### 3.2 SocialMF 小图（D02）

```python
import numpy as np
import sys
sys.path.insert(0, "ml")
import recommend as RC

R = np.zeros((2, 1))
W = np.array([[0.0, 1.0], [1.0, 0.0]])
m = RC.SocialMF(k=1, epochs=1, lr=0.1, alpha=0.6, seed=0)
rng = np.random.default_rng(0)
P0 = rng.normal(0, 0.1, (2, 1))
m.fit(R, W)
print("P_before:", P0.ravel())
print("P_after :", m.P_.ravel())
print("dist_before:", abs(P0[0, 0] - P0[1, 0]))
print("dist_after :", abs(m.P_[0, 0] - m.P_[1, 0]))
```

现场输出：

```text
P_before: [ 0.01257302 -0.01321049]
P_after : [ 0.01412003 -0.01485032]
dist_before: 0.02578350843846952
dist_after : 0.028970350081464355
```

R 全零时没有重构项，只有社交项参与更新；两个用户向量的距离从约 0.0258 增大到 0.0290，说明当前更新没有把社交邻居拉近，方向与目标函数相反。

### 3.3 审核证据片段（D03）

```python
import sys
sys.path.insert(0, "ml")
import llm_client

text = "今晚七点图书馆自习，有人一起吗？顺便说一句，加微信代写作业"
r = llm_client.LLMClient(backend="mock").moderate(text)
print(r)
print("evidence_is_first12:", r["evidence"] == text[:12])
print("evidence_contains_trigger:", ("微信" in r["evidence"]) or ("代写" in r["evidence"]))
```

现场输出：

```text
{'label': 'ad', 'confidence': 0.62, 'evidence': '今晚七点图书馆自习，有人'}
evidence_is_first12: True
evidence_contains_trigger: False
```

模型标签是 ad，但证据片段固定为前 12 字，不包含“微信/代写”等触发词，不能证明标签成立。

## 4. baseline-v0 隔离重跑与差异（D13）

- 使用标签 `baseline-v0`（C01，`729154c42d3480760c0c30992a0111c85fe645c6`）创建临时 worktree；未在团队当前分支执行训练，也未覆盖团队 `reports/`。
- 重跑命令：`python ml/train.py --all`；运行时间：`2026-12-25T21:15:03+08:00`；data seed：`20260101`。
- 环境：Python `3.12.14`、NumPy `2.5.4`、`Windows-11-10.0.26300-SP0`。
- 完整四组输出、原始字段、taskbook/package 对比及差异说明都保存在 `reports/baseline_rerun.json`；该文件由隔离 worktree 的 `reports/*.json` 读取生成，没有复制代码包自带 reports。

关键指标对照（明细与口径见 `baseline_rerun.json`）：

| 指标 | 任务书表 2 | baseline-v0 自带 reports | baseline_rerun |
|---|---:|---:|---:|
| 有监督最优 Macro-F1 | 0.9055（KNN k=3） | 0.8999（logreg） | 0.8999（NB） |
| KNN k=3 Macro-F1 | 0.9055 | 0.8711 | 0.8767 |
| K-Means 最优轮廓系数 | 0.2712（k=2） | 0.1432（k=2） | 0.1432（k=2） |
| MF P@10 | 0.1709 | 0.1659 | 0.1781 |
| SocialMF P@10 | 0.1528 | 0.1569 | 0.1422 |
| LLM Accuracy / Macro-F1 / 证据 | 0.825 / 0.8091 / 96/200 | 同左 | 0.825 / 0.8091 / 96/200 |

结论：

- 任务书的最优 KNN/KMeans/MF/SocialMF 数字在 baseline-v0 隔离重跑中未完全复现；
- KNN k=3、MF、SocialMF 在相同 baseline-v0 代码上，本次重跑与自带 reports 也有差异；KNN 的等距排序和 MF/SocialMF 的数值差异原因需要 C40 进一步核实，C08 不修改算法、不拼凑数字；
- 报告引用 baseline 时必须写 `source: reports/baseline_rerun.json`；不要混用任务书和自带 reports。

## 5. 修复/统计与 C40 关闭表

| 状态 | 编号 | 数量 |
|---|---|---:|
| 已修复 | D06、D07、D08 | 3 |
| 待修 | D01、D02、D03、D04、D05、D09、D10 | 7 |
| 待评估 | D11、D12 | 2 |
| 待核实 | D13 | 1 |
| 待确认 | D14、D16 | 2 |
| 记录 | D15 | 1 |

给 C40 的关闭建议：

- 直接以 `D01–D16` 作为关闭表编号；D06/D07/D08 可在 C40 标“已修复”，D13 标“由 C40 解释差异”，其余按后续任务修复后关闭。
- 需要优先保持口径一致的三项：D01（候选过滤）、D03（证据）、D13（baseline 来源）；这三项直接影响最终报告能引用哪些结果。
- C07 的 D08 没有专项自动化测试，建议 C40 前至少补一条 context 列名/取值检查，或由 C11 的数据字典检查覆盖。
