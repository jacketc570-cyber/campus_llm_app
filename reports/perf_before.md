# 推荐接口性能基准（before）

- 标签：`before`
- 生成时间（UTC）：2026-12-29T11:06:40+00:00
- 服务地址：http://127.0.0.1:8777
- Git 分支/提交：`perf/day08-cache-batch` / `1fb5395324de7f8bf269a99e88679f8d909d9564`
- Python / 平台：3.12.14 / Windows-11-10.0.26100-SP0
- 并发度：1
- 每组请求数：100；百分位口径：线性插值（与 numpy.percentile 默认口径一致）

## 1. 方法与口径

基准客户端连接真实本地 HTTP 服务，使用标准库 `http.client` 的持久连接；每个请求记录服务端响应完整返回前的端到端毫秒时延，不包含客户端 JSON 解析。冷/热分母分开统计，不允许把热命中和冷未命中混成一个 P95。

- 用户池：按 `users.csv` 顺序选取前 250 个至少有 20 条可推荐未读内容的用户；报告记录 250 个。
- 单用户冷：100 个不同用户，k=10，每个 key 首次请求、不预热。
- 单用户热：20 个已预热 key，循环 100 次，k=10。
- 批量冷：100 个唯一的 5 人批次；其中 50 批 k=5、50 批 k=20，共 500 个此前未使用的 key。
- 批量热：一个已预热的 5 人 k=10 批次，重复 100 次。

热场景的预热请求不计入时延；预热后每个用户都已有对应的 Top-K 缓存。批次请求的时延按“一次 HTTP 批量请求”统计，不是按用户平均。本轮训练集、模型、mock LLM、样本用户和场景构造在 before/after 中保持一致。

## 2. 结果

| 场景 | 缓存 | 接口 | 批大小 | n | P50 (ms) | P95 (ms) | P99 (ms) | 最大值 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| single_cold | cold | GET /api/recommend | 1 | 100 | 1.088 | 1.438 | 1.608 | 2.669 |
| single_hot | hot | GET /api/recommend | 1 | 100 | 0.540 | 0.828 | 0.980 | 0.984 |
| batch_cold | cold | POST /api/recommend/batch | 5 | 100 | 3.437 | 4.257 | 4.440 | 4.441 |
| batch_hot | hot | POST /api/recommend/batch | 5 | 100 | 0.973 | 1.397 | 1.636 | 1.684 |

## 3. 服务端观测

- 起始 `/api/stats.cache_size`：0
- 结束 `/api/stats.cache_size`：600
- LLM 后端/模型：mock / offline-mock

该 JSON 同时保存全部原始样本 `samples_ms`，后续可复算或检查异常值；本报告只描述性能，不代表推荐效果提升。

## 4. 基线瓶颈定位（before）

- 基线推荐缓存是没有上限的 `dict`，缓存命中路径只做 key 查找；冷未命中路径才会重新执行 `ItemKNN.score(R)`、选候选和逐条 `explain`。因此单用户 `single_hot` 应明显快于 `single_cold`，这两个分母不能合并。
- 基线 `recommend_batch` 逐条调用 `recommend`；批量冷请求中每个用户都会重复调用一次 `model.score(R)`。这是 `batch_cold` 的主要优化空间，也是后续预计算相似度和按 k 分组的主要收益来源。
- 基线没有 LRU/TTL，缓存只增不减；本轮 600 个唯一 key 会让`cache_size` 从 0 增长，后续应与缓存上限和 TTL 的 after 结果对照。
