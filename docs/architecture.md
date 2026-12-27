# 系统架构与接口约定（C02）

> 项目：面向校园社群的大模型推荐与内容审核平台  
> 基线分支：`feat/day01-baseline-contract`  
> 基线提交：`729154c`（C01）  
> 编写：B（GitHub：`liaoshihao2026`）  
> 日期：2026-12-25  
> 范围：只冻结当前架构、数据流与接口约定；不实现新功能。

## 1. 文档范围与依据

本文基于团队仓库 `jacketc570-cyber/campus_llm_app` 的 C01 基线提交 `729154c`，只记录**当前代码的真实行为**，供后续任务作为接口与模块边界依据。行号均指该提交下的文件。

当前工程是一个可离线跑通的基线版本：

- 默认大模型后端是 `mock`，不联网、不需要 GPU；
- 可通过环境变量切换到 `local` / `ollama` / `dashscope` / `deepseek` / `zhipu`；
- 训练入口是 `ml/train.py`，结果写入 `reports/`；
- 在线服务是 `app/main.py`（FastAPI），页面是 `app/static/index.html`；
- 当前没有 `POST /api/recommend/batch`，该接口在本文档中标记为“计划中”。

主要依据文件：

| 文件 | 本文用途 |
|---|---|
| `app/main.py` | 路由、请求字段、响应字段、显式错误码、缓存、启动逻辑 |
| `app/static/index.html` | 前端区块、函数与接口调用关系 |
| `ml/data.py` | D1–D4 加载、交互矩阵 R、社交矩阵 W、文本特征 |
| `ml/llm_client.py` | LLM 后端选择、mock 降级、审核与解释字段 |
| `ml/recommend.py` | ItemKNN / MF / SocialMF 输入输出关系 |
| `ml/train.py` | 离线实验入口、报告输出 |
| `scripts/gen_data.py` | 数据生成与表结构 |
| `README.md` | 运行背景；具体字段以代码为准 |

本文不复制 README 中可能过期的描述；与任务书或注释不一致的地方，在“当前状态与待修项”中单独标出。

## 2. 模块图

### 2.1 现状与计划

```mermaid
flowchart LR
  subgraph OFF["离线：数据生成与实验（现状）"]
    G["scripts/gen_data.py"] --> CSV["data/*.csv<br/>users / items / interactions<br/>texts / social / context"]
    CSV --> LOAD["ml/data.py<br/>load_all / build_matrix<br/>build_text_matrix / social_edges"]
    LOAD --> TR["ml/train.py --all"]
    TR --> SUP["ml/supervised.py"]
    TR --> CLU["ml/cluster.py"]
    TR --> REC["ml/recommend.py"]
    TR --> LLM["ml/llm_client.py"]
    TR --> RPT["reports/*.json / *.md"]
  end

  subgraph ON["在线：FastAPI 服务（现状）"]
    APP["app/main.py<br/>FastAPI：登录 / 发布 / 推荐 / 审核 / 统计"]
    UI["app/static/index.html<br/>单页四个功能区"]
    MEM["ENGINE：cache / audit<br/>内存态"]
    APP --> UI
    APP --> MEM
    APP --> REC
    APP --> LLM
    APP --> LOAD
  end

  subgraph BACK["LLM 后端（由 LLMClient 选择）"]
    MOCK["mock：默认，离线规则"]
    REAL["local / ollama / dashscope<br/>deepseek / zhipu"]
  end

  ENV["环境变量<br/>LLM_BACKEND / LLM_BASE_URL<br/>LLM_MODEL / LLM_API_KEY"] --> LLM
  LLM --> MOCK
  LLM --> REAL
  REAL -->|"异常时自动回退"| MOCK

  PLAN["POST /api/recommend/batch<br/>计划中，当前未实现"]:::planned
  APP -.-> PLAN

  classDef planned fill:#fff8e1,stroke:#b7791f,stroke-dasharray:5 3,color:#333;
```

说明：

- 实线为当前代码中的导入、调用或数据流；虚线为计划中/后续任务，不代表已经实现。
- `ml/data.py` 本身不导入任何算法模块；`train.py` 和 `app/main.py` 读取数据后把矩阵/文本传给算法。
- 算法模块中，在线服务只导入 `ml/recommend.py` 的 ItemKNN 和 `ml/llm_client.py`；MF/SocialMF 目前只在离线训练中使用。
- `data/context.csv` 会被 `ml/data.py` 的 `load_all` 读入，但当前训练和在线服务都没有使用它（见第 6 节）。
- `reports/` 是离线实验产物，`app/main.py` 运行时不读取它。
- 计划中的批量推荐接口没有在 `app/main.py` 注册；其请求/响应字段目前**待确认**，不在本文冻结。

### 2.2 模块边界

| 模块 | 职责 | 不负责 |
|---|---|---|
| `scripts/gen_data.py` | 合成 users/items/interactions/texts/social/context 六类 CSV | 不训练模型、不启动服务 |
| `ml/data.py` | 读取数据、构建 R/W、切分、字符词袋、Jaccard 相似度 | 不调用 LLM、不写报告 |
| `ml/supervised.py` | 逻辑回归、KNN、高斯朴素贝叶斯、CART 树 | 不做文本预处理、不写报告 |
| `ml/cluster.py` | K-Means、轮廓系数、候选 k 遍历 | 不做推荐 |
| `ml/recommend.py` | Popularity、ItemKNN、MF、SocialMF 与 P@K/R@K/冷启动指标 | 不负责线上缓存和 HTTP |
| `ml/llm_client.py` | 审核、解释、证据抽取、后端选择与 mock 降级 | 不负责内容入库和推荐排序 |
| `ml/train.py` | 串联数据、算法、LLM 并输出 `reports/` | 不启动 FastAPI |
| `app/main.py` | 加载静态数据、启动预热、提供 API、保存内存审核/缓存 | 不运行离线训练 |
| `app/static/index.html` | 单页展示身份/发布/推荐流/审核记录四个功能区 | 不是四个独立路由页面 |

## 3. 数据流

### 3.1 离线：数据生成与训练

1. `python scripts/gen_data.py`（默认 `--seed 20260101`）生成 `data/` 下六个 CSV：`users.csv`、`items.csv`、`interactions.csv`、`texts.csv`、`social.csv`、`context.csv`。
2. `python ml/train.py --all` 读入数据，按命令行开关依次执行：
   - 有监督文本分类：`run_supervised`，`ml/data.py` 的 75/25 切分（`seed=7`）；
   - 用户分群：`run_cluster`，读取 R 并按行 L2 归一化后遍历候选 k；
   - 推荐对比：`run_recommend`，按用户 8:2 留出（`seed=42`），训练 Popularity / ItemKNN / MF / SocialMF；
   - LLM 审核：`run_llm`，取 `texts` 前 200 条调用 `LLMClient.moderate`。
3. 每个实验同时写入 `reports/<name>.json` 和 `reports/<name>.md`。当前报告集合是 `supervised`、`cluster`、`recommend`、`llm` 四组。
4. 该链路只在离线执行；`app/main.py` 不读取 `reports/`，而是直接加载 `data/*.csv`。

### 3.2 在线：登录 → 发布 → 审核 → 推荐 → 统计

以下描述当前代码的真实链路（`app/main.py`、`app/static/index.html`）：

1. 浏览器请求 `GET /`，后端返回 `app/static/index.html`；页面加载后执行 `stats()` 和 `logs()`，并每 15 秒刷新一次 `stats()`。
2. 用户点击“进入社群”：前端 `POST /api/login`，请求体为 `{"user_id": "u0001"}`；后端校验该 ID 是否存在于 `data/users.csv`，成功返回 `user_id` 和显示名 `name`。登录成功后前端立即调用 `rec()`。
3. 发布：前端 `POST /api/publish`，请求体为 `{"text": "..."}`；后端先去掉首尾空白，长度不足 4 时返回 400；否则调用 `LLMClient.moderate(text)`，把 `{"text": text, **审核结果}` 追加到 `ENGINE["audit"]`，并返回 `audit` 与 `published`。只有 `label=="normal"` 时 `published` 才为 `true`。
4. 审核：发布结果写入内存审核列表后，前端调用 `logs()` 调用 `GET /api/audit?limit=15` 刷新表格。当前**审核通过后的文本不会自动进入 items、R 或推荐池**；这是已知待修项（见第 7 节）。
5. 推荐：前端 `GET /api/recommend?user_id=u0001&k=10`；后端先查 `ENGINE["cache"]`，未命中则用启动时预热的 `ItemKNN(topk=30)` 对 R 打分，按候选列表取 Top-K，再为每条调用 `LLMClient.explain` 生成理由，写入缓存并返回。
6. 统计：前端定时调用 `GET /api/stats`，展示用户数、内容数、交互数、LLM 后端/模型、预热耗时和缓存大小。
7. 审核记录：`GET /api/audit?limit=15` 返回内存中的最近记录；后端默认 `limit=20`。
8. 静态资源：`app.mount("/static", StaticFiles(...))` 已挂载；当前 `index.html` 的 CSS/JS 均内联，没有实际引用 `/static/*` 文件。

当前“发布 → 审核 → 推荐”的闭环是**断开的**：`publish` 只记录审核结果，不更新 R、items 或推荐池；后续修复前，推荐流仍只基于初始 CSV 和 R 计算。

### 3.3 推荐请求与 LLM 解释调用

`GET /api/recommend` 的当前顺序：

```text
GET /api/recommend
  → 检查 user_id 是否存在（否则 404）
  → 检查 ENGINE["cache"]（键：f"{user_id}:{k}"）
  → ENGINE["rec"].score(R)              # 启动时预热 ItemKNN
  → 候选排序与过滤（app/main.py:79，当前有缺陷）
  → 对每个候选调用 ENGINE["llm"].explain(user_id, title, reason)
  → 写入 ENGINE["cache"] 并返回 JSON 数组
```

- `reason` 的输入在 `app/main.py:84` 是固定模板 `与你关注方向相近的《{category}》内容`；
- `LLMClient.explain` 再把这个理由改写成一句不超过 40 字的中文；mock 后端返回类似“因为你关注...，所以为你推荐。”；
- 真实后端网络超时/异常时，`LLMClient.chat` 最多重试 `max_network_attempts` 次，耗尽后回退 `_mock` 并在审核元信息中标记
  `degraded`、`mode` 和 `network_attempts`；未知 backend 明确落到离线 mock，不会误连 local；
- 当前每次请求最多 `k` 条解释调用，且结果按 `user_id:k` 缓存；缓存没有 TTL，也不会在发布/审核后失效。

## 4. 接口表

### 4.1 当前全部业务接口（现状）

接口以 `app/main.py` 为准；所有接口没有登录态或 token 校验，`/api/login` 只检查用户 ID 是否存在。

| 方法 | 路径 | 请求参数/位置 | 成功响应（200） | 显式错误 | 用途与实现位置 |
|---|---|---|---|---|---|
| GET | `/` | 无 | HTML 页面 | 无显式错误处理 | 返回 `app/static/index.html`（`app/main.py:43-46`） |
| POST | `/api/login` | JSON body：`user_id`（string，必填） | `{user_id, name}` | 404 `user not found` | 校验用户是否存在（`app/main.py:49-54`） |
| POST | `/api/publish` | JSON body：`text`（string，必填） | `{audit, published}` | 400 `text too short` | 发布内容并先经过 LLM 审核（`app/main.py:57-65`） |
| GET | `/api/recommend` | query：`user_id`（必填）、`k`（int，默认 10） | JSON 数组，元素为推荐条目 | 404 `user not found` | 返回 Top-K 推荐及解释（`app/main.py:68-89`） |
| GET | `/api/audit` | query：`limit`（int，默认 20） | JSON 数组，元素为审核记录 | 无显式错误；类型错误由 FastAPI 返回 422 | 返回最近审核记录（`app/main.py:92-94`） |
| GET | `/api/stats` | 无 | `{users, items, interactions, llm_backend, llm_model, warm_sec, cache_size}` | 无显式错误 | 运行时统计（`app/main.py:97-101`） |
| GET | `/static/*` | 路径参数 | 静态文件内容 | 文件不存在时静态挂载返回 404 | 通过 `StaticFiles` 挂载（`app/main.py:32`） |

### 4.2 计划中接口（未实现）

| 方法 | 路径 | 状态 | 字段 |
|---|---|---|---|
| POST | `/api/recommend/batch` | **计划中，当前代码无对应路由** | 请求/响应字段尚未在代码中定义，待后续任务确认；不得按已实现接口调用 |

### 4.3 前端区块与接口对应关系

`index.html` 是**单页应用**，有四个 `<section>` 功能区，而不是四个独立路由页面。前端函数与接口对应如下：

| 页面区块 | 前端函数 | 调用接口 | 触发 / 备注 |
|---|---|---|---|
| 身份 | `login()` | `POST /api/login` | 登录成功后调用 `rec()` |
| 发布内容 | `publish()` | `POST /api/publish` | 发布成功后调用 `logs()` |
| 推荐流 | `rec()` | `GET /api/recommend?user_id=...&k=...` | 登录成功或点击“刷新推荐”时触发 |
| 审核记录 | `logs()` | `GET /api/audit?limit=15` | 页面加载、发布成功后触发 |
| 页头统计 | `stats()` | `GET /api/stats` | 页面加载时一次，之后每 15 秒一次 |

### 4.4 错误响应约定

- 代码显式抛出的错误使用 FastAPI `HTTPException`，响应体为 `{"detail": "...的英文消息..."}`；
- 当前显式消息：`user not found`（登录、推荐）、`text too short`（发布）；
- 请求体缺失、JSON 解析失败、查询参数类型错误等由 FastAPI 返回框架级 `422`，`detail` 为校验错误列表；
- 代码没有额外定义 401/403 或业务错误码枚举；当前也没有鉴权头。

### 4.5 框架自带文档

FastAPI 默认还会暴露 `/docs`、`/openapi.json` 等框架接口；它们不属于本项目手工定义的业务接口，不在上表冻结范围内。

## 5. 接口字段约定

> 字段名严格取自当前代码；未在代码中出现的字段一律不写。请求体均声明为 `dict`，没有 Pydantic 请求模型，因此字段约束主要来自函数内的 `.get()` 与显式检查。

### 5.1 登录 `POST /api/login`

请求：

```json
{"user_id": "u0001"}
```

响应：

```json
{"user_id": "u0001", "name": "用户0001"}
```

- `user_id`：字符串；缺失或为空字符串时，因不在用户集合中，返回 `404 {"detail": "user not found"}`；
- `name`：代码按 `f"用户{uid[1:]}"` 生成，例如 `u0001` → `用户0001`；这是展示名，不是数据库显示名；
- 没有 token、cookie 或会话状态返回；后续请求仍由调用方直接传 `user_id`。

### 5.2 发布 `POST /api/publish`

请求：

```json
{"text": "今晚七点图书馆自习，有人一起吗"}
```

响应结构：

```json
{
  "audit": {"label": "normal", "confidence": 0.62, "evidence": ""},
  "published": true
}
```

- `text`：字符串；先 `strip()`，长度 `< 4` 返回 `400 {"detail": "text too short"}`；
- `audit`：`LLMClient.moderate` 的返回对象，业务上包含：
  - `label`：`normal` / `ad` / `abuse` / `privacy`；
  - `confidence`：数值（mock 固定为 `0.62`；真实后端解析 JSON）；
  - `evidence`：字符串；C23 起由标签触发词抽取的原文连续窗口覆盖（normal 为空字符串）；
  - `evidence_status`：`normal` / `matched` / `no_match`；
  - `attempts`、`parse_error`：JSON 尝试次数和最后一次解析/schema 错误（C24）；
  - `mode`、`network_attempts`、`degraded`、`fallback_reason`：离线/在线模式、网络尝试次数和降级标记（C25）；
- `published`：布尔值，仅当 `audit["label"] == "normal"` 时为 `true`；当前只是响应字段，不会把内容写入 items/R；
- 当前没有对 `text` 长度上限、空 HTML 或审核异常做额外校验。

### 5.3 推荐 `GET /api/recommend`

查询参数：

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `user_id` | string | 是 | — | 必须存在于 users.csv |
| `k` | int | 否 | 10 | 返回条数；当前代码不校验范围 |

成功响应数组元素：

```json
{
  "item_id": "i0001",
  "title": "内容1",
  "category": "课程资料",
  "score": 0.1234,
  "reason": "因为你关注...，所以为你推荐。"
}
```

- 字段名与类型：`item_id`、`title`、`category` 为字符串；`score` 为数值并保留 4 位小数；`reason` 为字符串；
- 推荐条目来源：`ItemKNN.score(R)` 的排序结果；当前候选过滤条件在 `app/main.py:79` 是 `R[i, j] > 0`，与注释“过滤已经交互过的内容”相反，属于已知缺陷；
- 缓存命中时返回缓存中的同一 JSON 数组，不重新调用 LLM；
- 当 `user_id` 缺失或 `k` 非整数时，由 FastAPI 返回 422；用户不存在时 404。

### 5.4 审核记录 `GET /api/audit`

查询参数：

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `limit` | int | 否 | 20 | 返回最近 `limit` 条；前端传 15 |

成功响应（数组，按追加顺序；前端会反转显示）：

```json
[
  {
    "text": "今晚七点图书馆自习，有人一起吗",
    "label": "normal",
    "confidence": 0.62,
    "evidence": ""
  }
]
```

- 每条记录由 `{"text": text, **审核结果}` 组成，因此至少有 `text`、`label`、`confidence`、`evidence`；
- 没有 `id`、时间戳、用户 ID 字段；
- 记录只保存在 `ENGINE["audit"]` 内存列表中，进程重启即丢失；当前没有分页、过滤或持久化；
- 当前没有对 `limit` 做范围校验；`limit=0` 时 Python 切片 `[-0:]` 会返回全部记录（实现细节，后续可修）。

### 5.5 统计 `GET /api/stats`

成功响应：

```json
{
  "users": 320,
  "items": 60,
  "interactions": 5290,
  "llm_backend": "mock",
  "llm_model": "offline-mock",
  "warm_sec": 0.01,
  "cache_size": 0
}
```

- `users` / `items` / `interactions`：整数，分别来自 users、items、interactions 的长度；
- `llm_backend`、`llm_model`：`LLMClient` 的当前属性和模型；
- `warm_sec`：`@app.on_event("startup")` 中预热 ItemKNN 的耗时（秒）；正常情况下在服务可访问前已设置；
- `cache_size`：当前 `ENGINE["cache"]` 的键数量；
- 默认 mock 现在有独立 profile，`llm_model` 显示 `offline-mock`；真实后端仍按 `PROFILES`/环境变量配置。

## 6. 数据与模型关系

### 6.1 数据文件

当前 `data/` 的规模与来源（由 `scripts/gen_data.py` 生成）：

| 文件 | 行数 | 字段（当前文件） | 角色 |
|---|---:|---|---|
| `users.csv` | 320 | `user_id, age, dept, device, group_id, signup_day` | 用户属性 |
| `items.csv` | 60 | `item_id, title, category, owner_id, created_ts` | 内容属性 |
| `interactions.csv` | 5290 | `user_id, item_id, ts, hour, device, action, dwell_sec, is_noise` | D1 交互日志（含误点标记 `is_noise`） |
| `texts.csv` | 900 | `text_id, text, label, label_source` | D2 群消息语料（4 类标签，含第二标注组） |
| `social.csv` | 971 | `src, dst, weight` | D3 社交关系（无向边权重，0<weight≤1） |
| `context.csv` | 5290 | `user_id, item_id, hour, device, is_evening` | D4 情境特征，与 interactions 逐行对齐 |

`gen_data.py` 默认随机种子 `20260101`；用户交互按偏好/社交影响合成，并注入约 5% 的 `is_noise`；文本包含约 8% 第二标注组标签噪声。

### 6.2 矩阵与模型

- **用户-内容隐式反馈矩阵 R**：由 `interactions.csv` 通过 `ml/data.py:build_matrix` 构建，形状 `320 × 60`，有交互为 1、否则为 0；`ItemKNN`、`MF`、`SocialMF` 和线上推荐都使用 R。
- **社交矩阵 W**：由 `social.csv` 通过 `ml/data.py:social_edges` 构建，形状 `320 × 320`，每条边权重同时写入 `W[a,b]` 和 `W[b,a]`；离线 `SocialMF.fit(R, W)` 使用 W，当前 `app/main.py` 也构建了 W，但线上推荐路径没有使用它。
- **文本特征**：`ml/data.py:build_text_matrix` 将 `texts.csv` 的 `text` 转为字符级 unigram 计数矩阵 `X`（形状 `900 × 词表大小`），标签 `y` 按 `label` 的排序值编码；`run_supervised` 只使用这个矩阵，不使用 R。
- **用户/内容属性**：`users.csv`/`items.csv` 提供数量统计、`name` 展示所需的数据和推荐输出中的标题/类别；当前在线推荐只用 items 的 `item_id/title/category`。
- **context**：`load_all` 会读入 `context`，但当前 `train.py` 和 `app/main.py` 都没有使用它；其 `is_evening` 字段由 `hour >= 18` 生成；字段改名的历史见第 7 节。

### 6.3 数据文件 vs 实验报告

| 类型 | 文件 | 生成/使用关系 |
|---|---|---|
| 生成数据 | `data/*.csv` | 由 `scripts/gen_data.py` 生成；是离线训练与在线服务的输入 |
| 离线实验报告 | `reports/supervised.{json,md}` | `ml/train.py:run_supervised` 输出 |
| 离线实验报告 | `reports/cluster.{json,md}` | `run_cluster` 输出 |
| 离线实验报告 | `reports/recommend.{json,md}` | `run_recommend` 输出 |
| 离线实验报告 | `reports/llm.{json,md}` | `run_llm` 输出 |
| 文档 | `docs/实验任务书.md` | 项目背景来源；具体接口/字段仍以当前代码为准 |

`reports/` 不是在线服务的输入；`app/main.py` 直接读取 `data/*.csv`，不读取任何报告。

## 7. 当前状态与待修项

以下问题在 C01 代码中已经存在；C02 只记录，不修改代码。修复提交号在后续任务中锁定；本表不虚构提交哈希，所有“后续任务”均以团队任务板为准。

| 编号 | 位置 | 当前行为 | 影响 | 计划修复提交 |
|---|---|---|---|---|
| 1 | `app/main.py:78-79` | 注释要求过滤已交互内容，实际条件为 `R[i, j] > 0`，选中的是已交互内容 | 推荐可能重复推荐用户已看过的内容，且实际返回可能少于 k 条 | 后续接口/推荐任务（待确认） |
| 2 | `ml/recommend.py:93-96`（C01 行号） | SocialMF 社交项最初使用 `P_i += lr*alpha*diff`，方向错误；C19 已改为下降方向并增加小图目标测试 | 已修复，SocialMF 的社交项可随更新下降 | 已修复：C19 |
| 3 | `ml/llm_client.py:40-48, 89-102`（C01 行号） | 最初证据固定 `text[:12]`、JSON 解析失败静默回退；C23/C24 已改为触发词窗口与 schema 校验重试 | 已修复；证据保持原文子串，解析失败带 attempts/parse_error/degraded | 已修复：C23、C24 |
| 4 | `ml/llm_client.py:20-26, 54-56`（C01 行号） | 最初 `PROFILES` 缺 `mock`，离线 mock 显示 Qwen 名；C25 已补 `mock` profile 并显式标识未知 backend | 默认 model 显示 `offline-mock`，未知 backend 不误连 local | 已修复：C25 |
| 5 | `app/main.py:33, 73-75, 88` | 推荐缓存是无 TTL 的内存字典；发布/审核后不清空；键只有 `user_id:k` | 新内容或状态变化后仍返回旧推荐；缓存会随用户/ k 增多持续增长 | 后续缓存/性能任务（待确认） |
| 6 | `app/main.py:57-65` | 发布只返回 `published` 并写内存审核记录，不把内容加入 `items` 或 R | “发布内容（先审核，再进推荐池）”目前没有真正进入推荐池 | 后续发布/推荐链路任务（待确认） |

### 7.1 其他观察（待后续任务/ C03 确认）

- **前端形态**：任务书多处使用“四个页面”的表述，但当前 `app/static/index.html` 是单页四个 `<section>`（身份/发布/推荐流/审核记录），没有四个独立路由；本文按当前代码记录为“单页四个功能区”。
- **context 字段语义**：`data/context.csv` 原字段名 `is_weekend` 实际按 `int(hour >= 18)` 生成，表示“晚间”而不是“周末”；C07 已将其统一改名为 `is_evening`，并重新生成 `context.csv`。当前训练/服务未使用该字段。
- **文本特征注释**：`ml/data.py:42-51` 的 `build_text_matrix` 注释写“词袋 + 二元特征”，实现是字符级 unigram 计数；后续特征说明或实现需统一口径。
- **LLM 后端选择**：`PROFILES` 包含 mock/dashscope/deepseek/zhipu/local/ollama；真实后端网络异常重试耗尽后回退 mock，返回
  `degraded`/`mode`/`network_attempts`/`fallback_reason` 等可审计元信息。
- **LLM 证据抽取**：C23 已移除未使用的 `EVIDENCE_PAT`，改由 `TRIGGER_WORDS` 和 `extract_evidence_with_status` 生成原文窗口。

## 8. 边界与非目标

C02 只新增本文件 `docs/architecture.md`，并冻结当前基线的模块图、数据流与接口约定。以下事项**不是**本任务内容：

- 不修改 `app/`、`ml/`、`scripts/`、`data/`、`README.md`、`requirements.txt`、`reports/` 或其他文档；
- 不实现 `POST /api/recommend/batch`，不新增路由、字段、状态码或持久化；
- 不修复第 7 节列出的任何缺陷，不改变现有接口路径、请求字段、响应字段或错误消息；
- 不运行训练、不重新生成数据、不提交 `reports/`；
- 不创建新分支、不向 `main` 提交、不合并 PR，也不提交 C04/C06/C08；
- 计划中的批量接口和后续修复项必须继续保持“计划中/待确认”，不得在前端或接口表中按已实现处理。

后续若修改接口路径、请求/响应字段或错误码，应同步更新本文档并说明变更提交；当前 C02 版本作为 Day 1 基线契约。
