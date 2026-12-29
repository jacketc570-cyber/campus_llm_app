# 系统架构与数据流（当前实现）

> 项目：面向校园社群的大模型推荐与内容审核平台
>
> 当前代码基线：`main` 的 `48c0e33`（C37–C40 合并后）
>
> 文档同步：C41（2026-12-29）
> 范围：描述当前已实现的在线服务、离线实验、缓存与发布链路；请求/响应字段和错误码以 [docs/api.md](api.md) 为准。

本文取代 C02 基线版中“批量接口未实现、发布不入池、缓存无上限”等历史描述。历史版本可在 Git 中查看；当前行为以本文件、代码和 `reports/manifest.json` 为准。

## 1. 总览

系统分三条链路：

```text
离线数据与实验
  data/*.csv → ml/data.py → ml/train.py / scripts/tune.py
    → 有监督、KMeans、推荐、LLM 评估 → reports/*.json|md

在线服务
  浏览器 app/static/index.html
    ⇄ FastAPI app/main.py
       → LLMClient（审核/解释）
       → RecommendService（缓存/排序/探索位）
       → ItemKNN（启动预算 top-k 掩码相似度）
       → 内存 audit、published_items、LRU+TTL cache

复现与验收
  scripts/reproduce.py → data audit / label audit / tune / train / coldstart / figures / unittest
  scripts/bench_api.py → 本地 HTTP P95 与阶段分解
  scripts/smoke_release.py → 发布前真实 HTTP 冒烟
```

默认 LLM 后端是 `mock`，不访问网络、不需要 GPU；真实后端通过
`LLM_BACKEND` / `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` 配置。

## 2. 模块边界

| 模块 | 职责 | 不负责 |
|---|---|---|
| `app/main.py` | FastAPI 路由、启动预热、发布入池、统计与错误转换 | 不训练离线模型、不持久化到 CSV/数据库 |
| `app/static/index.html` | 单页四功能区、表单、文本节点渲染、可访问性 | 不是四个独立路由页面 |
| `ml/data.py` | 六张 CSV 加载、R/W 构建、文本字符矩阵、分组切分辅助 | 不调用 LLM、不写在线状态 |
| `ml/supervised.py` | LogisticRegression / KNN / GaussianNB / CART | 不做文本预处理 |
| `ml/cluster.py` | K-Means、轮廓系数与迭代历史 | 不做推荐 |
| `ml/recommend.py` | Popularity / ItemKNN / MF / SocialMF / ColdStartSocialMF 与离线指标 | 不负责 HTTP 和在线缓存 |
| `ml/recommend_service.py` | 推荐候选、解释、探索位、LRU+TTL 缓存、批量按 k 分组 | 不加载 CSV、不负责路由 |
| `ml/llm_client.py` | mock/真实后端、JSON schema、重试、证据、降级元信息 | 不负责发布入池和排序 |
| `ml/train.py` | 离线训练/评估并写 reports | 不启动 FastAPI |
| `scripts/reproduce.py` | 8 步离线复现、manifest、日志 | 不启动服务、不跑性能基准 |
| `scripts/bench_api.py` | 冷/热 HTTP 基准与 single_cold 阶段剖析 | 不改变实验结果、不代表推荐效果 |
| `scripts/smoke_release.py` | 全新服务上的真实 HTTP 发布前冒烟 | 不启动服务、不持久化数据 |
| `tests/` | 62 个 unittest（算法、接口、LLM、缓存等） | 不依赖真实网络/真实 key 或真实浏览器 |

## 3. 在线请求链路

### 3.1 启动

`app/main.py` 在进程启动时加载 `data/`，构建 320×60 的 R；创建
`ItemKNN(topk=30)` 并拟合；创建 `RecommendService`，预算 item-item top-k
掩码相似度，初始化容量 256、TTL 60 秒的有界缓存；创建 `LLMClient`（默认
`mock/offline-mock`）。`ENGINE` 保存 `rec`、`llm`、`service` 和 `audit`。

发布内容池 `published_items`、推荐缓存 `service.cache` 和审核记录 `audit`
均为进程内存；重启清空。

### 3.2 登录

`POST /api/login` 只检查 `user_id` 是否存在于固定用户表，返回
`{user_id,name}`；没有 token、cookie 或服务器会话。后续请求由调用方直接
传 `user_id`（无鉴权，是原型边界）。

### 3.3 发布、审核、入池与缓存失效

`POST /api/publish` 顺序：

1. 校验 `user_id`（缺失/空 -> 422；未知 -> 404），再校验正文 `strip()` 后长度
   （`<4` -> 400）；
2. 调用 `LLMClient.moderate(text)`；
3. 把 `{"text": text, **审核结果}` 追加到内存 audit；
4. 仅当 `label == "normal"` 时调用
   `RecommendService.add_published_item()`：
   - 生成递增的 `pNNNN`；
   - 记录 `owner_id/title/category/created_ts/text`；
   - 追加到 `published_items`；
   - 调用 `invalidate_cache()` 清空推荐缓存条目（累计 hit/miss/eviction 计数不回退）；
5. 返回 `{audit, published, item}`；被拦截时 `published=false, item=null`，
   不进入内容池，也不因本次发布清空缓存。

发布内容不进入原始 `R` 矩阵，也不写回 `data/*.csv`；`/api/stats.items`
仍是原始 60 条。

### 3.4 推荐

`GET /api/recommend` 的服务顺序：

```text
校验 user_id 和 1<=k<=50（否则 404/422）
  → 查 cache[user_id:k]（容量 256、TTL 60s、LRU）
  → 命中：直接返回缓存列表（不重算打分/解释）
  → 未命中：
       基础打分：R[i] @ S_topk（只计算所需用户行）
       候选：按分数降序，排除 R[i,j]>0 和 owner_id==当前用户
       基础项：score 保留 4 位小数，reason 由 LLMClient.explain 生成
       探索位：最新一条非本人发布，放最后；exploration=true、score=0.0
       写入缓存并处理容量淘汰
```

没有新发布内容时只返回基础推荐。`k=1` 且存在可探索内容时，探索位是唯一
一条；探索位最多一个，基础结果已满 `k` 时替换最后一条。推荐响应不暴露
`owner_id`。

### 3.5 批量推荐

`POST /api/recommend/batch`：

- `users` 必须是列表，最多 50 条；顶层非法/超过 50 返回 422；
- 每条的 `user_id`、`k` 独立校验；错误写入该条
  `{ok:false, items:[], error:{status_code,detail}}`，不阻断其他条目；
- 合法条目先查缓存；未命中条目按 `k` 分组，组内
  `R[indices] @ S_topk` 一次矩阵乘，再按用户构建候选、解释和探索位；
- 结果保持输入顺序，与逐个单查兼容；合法子请求按相同 key 规则计入缓存统计。

### 3.6 审核记录与统计

- `GET /api/audit?limit=15`：按追加顺序返回内存审核记录；前端反转显示。
  记录含 `text`、`label`、`confidence`、`evidence`、`evidence_status`、
  `attempts`、`parse_error`、`degraded`、`mode`、`network_attempts`、
  `fallback_reason`。
- `GET /api/stats`：返回原始用户/内容/交互数、LLM 后端/模型、预热耗时，以及
  `cache_size/cache_capacity/cache_ttl_sec/cache_hits/cache_misses/
  cache_evictions/cache_hit_rate`。缓存统计口径见 [docs/api.md](api.md) §8。

## 4. LLM 后端与审核边界

`LLMClient` 的 `PROFILES` 包含 `mock`、`dashscope`、`deepseek`、`zhipu`、
`local`、`ollama`。默认 `mock`；未知 backend 显式落到 mock 并标记
`fallback_reason=unknown_backend:<name>`，不再误报 Qwen 模型名。

`moderate` 的审核链路为：去除 Markdown 代码围栏/解析 JSON → 校验
`label/confidence/evidence` schema → 失败时追加“只返回 JSON”修复提示并重试
（默认最多 3 次）→ 真实网络异常按 `max_network_attempts` 重试 → 耗尽后回退
mock 并返回 `degraded=true`、`mode`、`network_attempts`、`fallback_reason`。
证据按标签触发词定位原文连续窗口，并记录 `evidence_status`。

真实后端失败时的回退不会自动阻断发布；当前 `published` 仍只按
`audit.label=="normal"` 判断，调用方应检查 `degraded`/`parse_error`。这是已知
原型边界。

## 5. 离线数据与实验链路

- 数据：`users` 320、`items` 60、`interactions` 5290、`social` 971、
  `texts` 900、`context` 5290；生成 seed `20260101`。
- 离线入口：
  - `scripts/audit_data.py`、`scripts/audit_labels.py`：数据/标签审计；
  - `scripts/tune.py --task logreg` / `--task kmeans`：12×3 和 7×3 trial；
  - `ml/train.py --all --epochs 40`：有监督/聚类/推荐/LLM 基线；
  - `scripts/analyze_coldstart.py --mode all`：SocialMF before/after 与冷启动对比；
  - `scripts/make_figures.py`：四张结果图；
  - `scripts/reproduce.py`：以上步骤 + unittest 的一键复现，写
    `reports/manifest.json`、`reports/reproduce.log`。
- 分组切分：同一完整原文只进入 train/val/test 之一；分层按组内多数标签，
  原始行标签不改写。数据仍存在重复文本、标签冲突、时间跨度异常等边界，详见
  数据审计与 [docs/defect_register.md](defect_register.md)。

## 6. 性能与缓存

- C33 基线：真实本地 HTTP、4 场景×100 请求、250 人固定用户池、并发 1；
  before/after 使用同一请求集和同一环境。
- C34：`collections.OrderedDict` LRU + `time.monotonic()` TTL（容量 256、
  TTL 60s），启动预算 top-k 掩码相似度，离线单行/批量分组复用打分。
- 结果：单冷 P95 1.438→1.089ms，批量冷 P95 4.257→2.302ms，单热 P95
  0.828→0.782ms，批量热 P95 1.397→1.589ms；缓存结束 600→256，命中率
  0.5061（含热场景预热，不是生产命中率）。详见
  [docs/performance.md](performance.md) 与 `reports/perf_*.json`。
- 阶段剖析是 `single_cold` 的进程内插桩，与 HTTP 端到端分开；P95 不可按
  阶段相加。

## 7. 边界与非目标

- 没有生产级鉴权、token/cookie/session、HTTPS、限流或 CORS 配置；`user_id`
  由调用方声明。
- 没有数据库/持久化：审核记录、发布池、缓存与累计计数在重启后清空。
- 前端没有真实浏览器自动化测试；当前通过代码审查、手工浏览器验证和 API
  测试确认四功能区与安全渲染。
- 数据层仍保留重复文本、标签冲突和时间跨度异常；D16 的字符 unigram 注释
  仍未统一（见缺陷台账）。
- 性能与分类/推荐/LLM 结果来自固定本地实验环境，不能当作生产 SLA 或真实
  在线模型质量。

## 8. 相关文档与复现

- 运行和四功能区演示：[README.md](../README.md)
- API 契约：[docs/api.md](api.md)
- 性能对比：[docs/performance.md](performance.md)
- 冷启动策略：[docs/coldstart.md](coldstart.md)
- 超参数选择：[docs/hyperparameter.md](hyperparameter.md)
- 缺陷关闭表：[docs/defect_register.md](defect_register.md)
- 报告主体：[report/report.md](../report/report.md)
- 复现清单：[reports/manifest.json](../reports/manifest.json)
