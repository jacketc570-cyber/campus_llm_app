# 推荐接口性能优化对比与瓶颈分析

本文记录 C34 推荐服务优化前后的基准结果，所有性能数字均来自
`reports/perf_before.json` 与 `reports/perf_after.json`。本文不重新运行基准，
也不改变任何报告或实现。

## 1. 结论摘要

C34 的优化对象是推荐服务的缓存与打分路径：用有界 LRU+TTL 替换无界 dict
缓存，启动时预计算 ItemKNN 的 top-k 掩码相似度，单用户冷请求只计算所需行，
批量冷请求按 `k` 分组复用矩阵乘。

主要收益出现在冷路径：`single_cold` P95 下降 24.3%，`batch_cold` P95
下降 45.9%。缓存结束后从 600 条收敛到上限 256 条。

代价同样存在：`batch_hot` 的 P50/P95/P99 全部上升，其中 P95 上升 13.8%；
`single_hot` 的 P99 也上升 13.4%。这些是性能实验中的具体场景结果，不是
推荐效果提升，也不能表述为“系统整体提速”。

## 2. 方法与复现

### 2.1 方法与数据

- 真实本地 HTTP 服务：`http://127.0.0.1:8777`，uvicorn 单进程。
- 客户端使用标准库 `http.client` 持久连接；并发度 1。
- 每个场景 100 个请求，四个场景共 400 个请求；批量请求按一次 HTTP
  请求统计，不按用户平均。
- 百分位按线性插值计算；时延单位为毫秒。
- 服务端返回响应字节即停止计时；客户端 JSON 解析不计入时延。
- 数据：320 个用户、60 条内容、5290 条交互；LLM 后端 `mock`，
  模型 `offline-mock`。
- 用户池固定：按 `users.csv` 顺序取前 250 个至少有 20 条可推荐未读内容的用户。
- 冷/热分母分开：热场景的预热请求不计入时延；预热后再测量。
- before/after 使用同一用户池、相同 `k`、相同批量大小、相同并发度和相同计时口径。

### 2.2 场景口径

- `single_cold`：GET `/api/recommend`，100 个不同用户，k=10，首次请求；
- `single_hot`：GET `/api/recommend`，20 个已预热 key，循环 100 次，k=10；
- `batch_cold`：POST `/api/recommend/batch`，100 个唯一 5 人批次：
  50 批 k=5、50 批 k=20；
- `batch_hot`：POST `/api/recommend/batch`，1 个已预热 5 人 k=10 批次，重复 100 次。

### 2.3 表 1：方法、环境与代码来源

环境、依赖、测量方法和 before/after 代码来源见表 1。

| 项目 | 值 | JSON 出处 |
|---|---|---|
| 测量方法 | 真实本地 HTTP；`http.client` 持久连接；uvicorn 单进程；并发度 1 | `perf_after.json → method / server` |
| 样本口径 | 每场景 100 个请求，四场景共 400 个；热场景预热不计时 | `perf_after.json → method` |
| 百分位/计时 | 线性插值；响应字节返回即停表，JSON 解析不计 | `perf_after.json → method` |
| Python | 3.12.14（CPython） | `perf_after.json → environment.python` |
| 平台 | Windows-11-10.0.26100-SP0 / AMD64 / 16 逻辑 CPU | `perf_after.json → environment` |
| NumPy | 2.3.5 | `perf_after.json → environment.packages.numpy` |
| FastAPI / Uvicorn / Starlette / httpx | 0.170.2 / 0.58.0 / 1.11.2 / 0.29.0 | `perf_after.json → environment.packages` |
| 数据规模 | 320 用户 / 60 内容 / 5290 交互 | `perf_after.json → server.stats_end` |
| LLM | mock / offline-mock | `perf_after.json → server.stats_end` |
| before 端到端代码 | `perf_before.json.git.commit = 1fb5395`（生产基线） | `perf_before.json → git.commit` |
| after 代码 | `perf_after.json.git.commit = 22a5f9f`（C34） | `perf_after.json → git.commit` |
| before 阶段剖析代码 | `b22e99e`（C33 基线工作树） | `perf_after.json → before_stage_profile.git.commit` |

说明：端到端 before 报告写在提交 `1fb5395`；阶段 before 数据不在
`perf_before.json` 中，而是 C35 在 C33 基线工作树 `b22e99e` 上重新做的进程内
插桩，并嵌入 `perf_after.json → before_stage_profile`。after 端到端和阶段
数据都来自 C34 提交 `22a5f9f`。C35 的提交 `8e50848` 提交了这两份报告。

复现命令（在仓库根目录）：

```bash
# 终端 1：启动本地服务
python -m uvicorn app.main:app --host 127.0.0.1 --port 8777

# 终端 2：端到端 before（在 before 基线代码上）
python scripts/bench_api.py --label before

# 终端 2：端到端 after（在 C34 代码上），并嵌入 before 阶段数据
python scripts/bench_api.py --label after --stage-profile \
  --before-report reports/perf_before.json \
  --before-stages <C33-before-stage-report.json>
```

阶段剖析也可独立运行：

```bash
# 在 C33 基线工作树上生成 before 阶段报告
python scripts/bench_api.py --stage-only --label before_stage \
  --service-root <C33-worktree> --output-dir <temp-dir>

# 在当前代码上生成 after 阶段报告
python scripts/bench_api.py --stage-only --label after_stage
```

## 3. Before/After 总耗时

四个场景的 P50/P95/P99 见表 2。

### 表 2：四个场景的 P50/P95/P99

| 场景 | before P50 | before P95 | before P99 | after P50 | after P95 | after P99 | P95 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_cold` | 1.0879 | 1.4380 | 1.6079 | 0.6394 | 1.0890 | 1.3682 | -24.3% |
| `single_hot` | 0.5405 | 0.8275 | 0.9799 | 0.5237 | 0.7819 | 1.1108 | -5.5% |
| `batch_cold` | 3.4373 | 4.2573 | 4.4396 | 1.7311 | 2.3015 | 2.4013 | -45.9% |
| `batch_hot` | 0.9729 | 1.3965 | 1.6363 | 1.0784 | 1.5893 | 2.0171 | +13.8% |

单位：ms。来源：

- before：`perf_before.json → scenarios[] → p50_ms / p95_ms / p99_ms`
- after：`perf_after.json → scenarios[] → p50_ms / p95_ms / p99_ms`

P95 变化不是 JSON 中的现成字段，而是由两个 JSON 字段按
`(after_p95 - before_p95) / before_p95 × 100%` 计算；表中保留到 1 位小数。

必须同时看到尾延迟和回退：

- `single_hot` 的 P95 虽下降 5.5%，P99 从 0.9799 上升到 1.1108，上升 13.4%。
- `batch_hot` 的 P50、P95、P99 全部上升：P50 0.9729→1.0784（+10.8%）、
  P95 1.3965→1.5893（+13.8%）、P99 1.6363→2.0171（+23.3%）。

因此，这里只能说特定冷路径场景的 P95 下降，不能写成系统整体提速，也不能
把延迟变化解释为推荐准确率或 Recall 提升。

## 4. 缓存：有界 LRU+TTL、命中率与发布失效

### 4.1 缓存行为

- C34 使用标准库 `collections.OrderedDict` 实现 LRU，键仍为 `user_id:k`。
- 缓存值是完整推荐列表，包含 Top-K、`exploration` 和解释文案。
- 默认容量 256，TTL 60.0 秒；命中时 `move_to_end`，插入后超过容量时淘汰
  最久未使用端。
- TTL 为访问时惰性过期：条目过期后在下次访问时删除，并按 miss 重算。
- 发布入池时 `add_published_item()` 调用 `invalidate_cache()` 清空缓存条目；
  `cache_hits/cache_misses/cache_evictions` 为累计值，不在 `invalidate_cache()`
  中回退。
- 容量淘汰和 TTL 过期都计入 `cache_evictions`；本轮 TTL 60 秒未在运行中过期，
  因此 349 次淘汰来自容量上限。

### 4.2 表 3：缓存观测

缓存容量、命中、未命中和淘汰观测见表 3。

| 指标 | before | after |
|---|---:|---:|
| `cache_size`（结束） | 600 | 256 |
| `cache_capacity` | 无上限 dict | 256 |
| `cache_ttl_sec` | 无 TTL | 60.0 |
| `cache_hits` | — | 620 |
| `cache_misses` | — | 605 |
| `cache_evictions` | — | 349 |
| `cache_hit_rate` | — | 0.5061 |

来源：

- before：`perf_before.json → server.stats_end.cache_size`
- after：`perf_after.json → server.stats_end.cache_size / cache_capacity /
  cache_ttl_sec / cache_hits / cache_misses / cache_evictions / cache_hit_rate`
- 本轮 `cache_evictions=349` 与 `605 miss - 256 容量 = 349` 一致，来自容量淘汰。

### 4.3 命中率包含预热，不是生产命中率

按本轮顺序拆分合法查缓存次数：

- `single_cold`：100 miss；
- `single_hot`：预热 20 hit，测量 100 hit；
- `batch_cold`：500 miss；
- `batch_hot`：预热 5 miss，测量 500 hit。

合计 1225 次合法查缓存：620 hit / 605 miss，`620 / 1225 ≈ 0.5061`。
这些计数包含热场景的预热请求，不是生产流量命中率；生产命中率取决于用户、
`k` 分布和缓存容量，本实验没有采样线上流量，不能把 0.5061 当作优化前后
对比指标或生产指标。

### 4.4 发布失效的测试证据

C32 的 `test_publish_approved_invalidates_cache_and_enters_pool` 已经验证：

1. 预热 `u0012:k=2` 后，`cache_size=1`；
2. 发布 normal 内容后，`cache_size=0`；
3. 之后其他用户推荐最后一条可见新发布的 `p0001`。

因此发布后不会继续返回发布前的旧缓存；累计 hits/misses/evictions 仍保留。

## 5. single_cold 阶段 P95 分解

### 5.1 阶段边界

以下阶段数据来自 `single_cold` 的进程内插桩，不是端到端 HTTP 时延：

- 校验：`_validate_request`；
- 打分：基线 `model.score(R)`；C34 为 `_score_row(i)`；
- 排序：实际 `argsort`；
- 候选生成/首条组装：从 `argsort` 结束到首次 `LLM.explain` 开始，
  包含候选过滤和首条组装；
- 解释生成：所有 `LLM.explain` 的累计；
- 序列化：服务返回后 `json.dumps` 加 encode；
- 其他：总 service 时间减去上述阶段。

### 5.2 表 4：single_cold 各阶段 P95

阶段 P95 对比如表 4（进程内数据，不是 HTTP 端到端）。

| 阶段 | before P95 (ms) | after P95 (ms) | 变化 |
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

来源：

- before：`perf_after.json → before_stage_profile.stages.*.p95_ms`，
  `before_stage_profile.service_total.p95_ms`，
  `before_stage_profile.service_plus_serialization.p95_ms`
- after：`perf_after.json → stage_profile.stages.*.p95_ms`，
  `stage_profile.service_total.p95_ms`，
  `stage_profile.service_plus_serialization.p95_ms`

变化同样按 `(after - before) / before × 100%` 计算。

### 5.3 如何读阶段表

- **P95 不可相加**：各阶段分别统计，阶段 P95 之和不会等于总耗时 P95。
- **进程内不等于 HTTP 端到端**：阶段剖析不包含 HTTP、FastAPI、uvicorn 开销，
  不能把 `service_total` 0.5730→0.0785 当成 HTTP P95 的降幅。
- 基线主要瓶颈“打分”阶段 P95 从 0.4418 降到 0.0034；after 最大的服务内阶段
  是“候选生成/首条组装”0.0346。
- mock LLM 下解释生成 P95 只有 0.0201；换成真实 LLM 后端时，解释项可能成为
  主要耗时，不能用当前 mock 比例推断线上模型比例。

## 6. 优化代价、局限与答辩口径

### 6.1 收益与代价

收益：

- 启动时预计算 top-k 掩码相似度，避免每次请求重做掩码；
- 单用户冷请求只计算所需用户行 `R[i] @ S_topk_`；
- 批量按 `k` 分组，同组只做一次 `R[indices] @ S_topk_`；
- 冷路径具体收益：`single_cold` P95 -24.3%，`batch_cold` P95 -45.9%。

代价：

- LRU+TTL 的命中记账、`move_to_end` 和 TTL 检查会增加热路径常数开销；
- `batch_hot` P95 +13.8%、P99 +23.3%，`single_hot` P99 +13.4%；
- 必须如实写“部分热尾延迟变差”，不能只展示下降的指标。

收益边界：

- before 基线已经使用 dict 缓存，热请求本来就在命中缓存；`single_hot`
  P95 -5.5% 不应被夸大成普遍热请求加速；
- 优化主要来自冷路径打分和批量分组，而不是“缓存从无到有”。

### 6.2 实验局限

- 单次实验、单机、localhost、uvicorn 单进程；
- 并发度 1，没有线上 QPS、并发压测或真实用户流量；
- LLM 为 mock / offline-mock，没有真实模型延迟；
- 每个场景 100 个请求，固定 250 人用户池；
- 没有置信区间，不能直接作为生产 SLA；
- 性能数据不代表推荐效果、准确率或 Recall。

### 6.3 答辩时可逐项说明的三点

1. **口径**：这是 localhost、单进程、并发 1、mock LLM 的单次基准，数字只能
   说明本轮实验，不是线上 SLA。
2. **收益与代价**：冷路径和批量冷路径 P95 明显下降；批量热和部分热尾延迟
   上升，原因是 LRU+TTL 记账和热路径常数开销，不能只说优化不讲代价。
3. **指标边界**：P95 是耗时指标，不是推荐效果指标；0.5061 是包含预热的
   累计命中率，不是生产命中率。

### 6.4 回归验证

C32 的 62 个测试全部通过，覆盖已读过滤、本人内容过滤、探索位、发布入池、
批量错误隔离和缓存失效。测试说明原有业务语义没有被 C34 破坏；测试本身
不证明性能更优。

## 7. 数据索引与复现

### 表 5：表号到 JSON 字段的索引

表 1 至表 4 的数据出处与读取口径汇总见表 5。

| 表号 / 用途 | JSON 出处 / 字段 | 计算或读取口径 |
|---|---|---|
| 表 1：方法、环境与代码来源 | `perf_before.json → environment / git`；`perf_after.json → environment / git / method / server`；`perf_after.json → before_stage_profile.git` | 直接读取；before/after 采用相同环境和用户池 |
| 表 2：端到端耗时 | `perf_before.json → scenarios[].p50_ms/p95_ms/p99_ms`；`perf_after.json → scenarios[].p50_ms/p95_ms/p99_ms` | P95 变化按 `(after-before)/before×100%` 计算；n=100/场景 |
| 表 3：缓存观测 | `perf_before.json → server.stats_end.cache_size`；`perf_after.json → server.stats_end` | 直接读取；hits/misses/evictions/hit_rate 包含预热；349 为容量淘汰 |
| 表 4：阶段 P95 | `perf_after.json → before_stage_profile.stages / stage_profile.stages`；两者各自的 `service_total`、`service_plus_serialization` | 直接读取 P95；阶段不可相加；进程内不含 HTTP |
| 表 5：索引与复现 | `reports/perf_before.json`、`reports/perf_after.json`、`reports/perf_before.md`、`reports/perf_after.md`、`scripts/bench_api.py` | 端口、场景和命令由 JSON `server/method` 与脚本参数对应 |

复现前请确认服务刚启动且 `cache_size=0`。before、after 必须使用同一用户池、
同一 `k`、同一批量大小和同一并发度；预热请求不计入时延；冷热场景不能合并
计算 P95。
