# API 文档

本文件面向接口调用者，说明校园社群推荐与内容审核平台当前的 HTTP 接口。
服务默认地址为 `http://127.0.0.1:8000`，除页面入口 `/` 返回 HTML 外，其余
接口返回 JSON。

FastAPI 自动生成的交互式文档位于 `/docs`；本文档给出稳定的接口契约和字段
说明。

## 1. 通用约定

- **没有 token、cookie 或会话状态**：`/api/login` 只做用户存在性检查，
  不签发凭证。每个需要用户身份的请求都由调用方传入 `user_id`。
- 请求体使用 `Content-Type: application/json`；UTF-8 编码。
- 错误响应统一为 FastAPI 的 `{"detail": ...}`：
  - 业务错误：`detail` 是字符串，例如 `"user not found"`；
  - FastAPI 参数类型校验失败：`detail` 可能是数组，例如
    `GET /api/recommend?user_id=u0012&k=abc`。
- GET 查询参数中的 `k` 是整数字段；非整数由 FastAPI 返回 422。
- 所有示例都不使用 token、cookie 或 API key。
- 推荐和审核的业务语义已经实现，不是未来计划。

### 1.1 入口总览

| 方法 | 路径 | 请求 | 响应 |
|---|---|---|---|
| GET | `/` | 无 | 单页 HTML：身份、发布内容、推荐流、审核记录 |
| POST | `/api/login` | JSON `{"user_id": "u0008"}` | `{"user_id", "name"}` |
| GET | `/api/recommend` | query `user_id`、`k`（默认 10，1–50） | 推荐项数组 |
| POST | `/api/recommend/batch` | JSON `{"users": [...]}`，最多 50 个 | `{"results": [...]}` |
| POST | `/api/publish` | JSON `user_id`、`text`、可选 `title`/`category` | `{"audit", "published", "item"}` |
| GET | `/api/audit` | query `limit`（默认 20） | 审核记录数组 |
| GET | `/api/stats` | 无 | 用户数、内容数、缓存和服务信息 |

### 1.2 通用对象

#### 推荐项

| 字段 | 类型 | 说明 |
|---|---|---|
| `item_id` | string | 原始内容为 `iNNNN`；新发布内容为 `pNNNN` |
| `title` | string | 内容标题 |
| `category` | string | 内容分类 |
| `score` | number | 基础推荐分数（保留 4 位小数）；探索位固定 `0.0` |
| `reason` | string | 推荐理由；探索位固定 `"新发布内容，探索推荐"` |
| `exploration` | boolean | 是否为探索位；基础推荐为 `false`，探索位为 `true` |

推荐响应不包含 `owner_id`；`owner_id` 只在服务内部用于过滤本人内容。

#### 审核记录 / `audit` 对象

| 字段 | 类型 | 说明 |
|---|---|---|
| `text` | string | `/api/audit` 的记录含原文；`/api/publish` 响应中的 `audit` 不重复带 `text` |
| `label` | string | `normal` / `ad` / `abuse` / `privacy` |
| `confidence` | number | 0–1；mock 固定为 `0.62`，真实后端解析模型输出 |
| `evidence` | string | 从原文重抽的连续证据窗口；`normal` 为空；非 normal 无命中时为空 |
| `evidence_status` | string | `normal` / `matched` / `no_match` |
| `attempts` | integer | JSON 解析和 schema 校验的尝试次数（最多默认 3 次） |
| `parse_error` | string / null | 最后一次解析或 schema 错误；首次成功为 `null`；重试成功后仍保留上一次错误 |
| `degraded` | boolean | 是否发生联网/后端降级；默认 mock 正常为 `false` |
| `mode` | string | 当次审核模式：`mock` 或 `online` |
| `network_attempts` | integer | 网络请求尝试次数；mock 为 0 |
| `fallback_reason` | string / null | 降级原因；不降级为 `null` |

`fallback_reason` 的常见取值包括 `json_parse_failed`、
`network_error:<异常类型>`、`unknown_backend:<请求的后端名>`。真实后端或
解析失败产生 fallback 时，`degraded` 为 `true`；JSON 重试耗尽后的 fallback
还会返回 `label="normal"`、`confidence=0.0`、`evidence=""`、
`evidence_status="normal"`。

#### 发布项 `item`

| 字段 | 类型 | 说明 |
|---|---|---|
| `item_id` | string | 新发布内容编号，从 `p0001` 开始递增 |
| `owner_id` | string | 发布者 `user_id` |
| `title` | string | 请求未提供或为空时取 `text.strip()[:20]` |
| `category` | string | 请求未提供或为空时为 `"校园动态"` |
| `created_ts` | integer | 入池时的 `int(time.time())` 秒级时间戳 |
| `text` | string | 发布正文（strip 后）；内部同时保存原文 |

新发布内容只存在进程内存，不进入原始 `R` 矩阵，也不写在 `data/*.csv` 中。

## 2. GET `/`

返回单页 HTML，包含四个功能区：

- 身份
- 发布内容
- 推荐流
- 审核记录

示例：

```text
GET http://127.0.0.1:8000/
200 text/html
```

页面本身不是四个独立路由；静态前端由 `/static` 挂载。FastAPI 自动文档在
`/docs`，不占用上述四个功能区。

## 3. POST `/api/login`

### 请求

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `user_id` | string | 是 | 已知用户编号，例如 `u0008` |

示例：

```bash
curl -s -X POST http://127.0.0.1:8000/api/login \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u0008"}'
```

### 成功响应

```json
{"user_id": "u0008", "name": "用户0008"}
```

### 错误

- `user_id` 缺失、空串、非字符串或不在用户表中：`404 {"detail": "user not found"}`。
- 这不是 token 登录；成功响应没有 token/session。

## 4. GET `/api/recommend`

### 请求

| 参数 | 位置 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|---|
| `user_id` | query | string | 是 | — | 用户编号，例如 `u0012` |
| `k` | query | integer | 否 | 10 | 返回上限，必须满足 1 ≤ k ≤ 50 |

示例：

```bash
curl -s "http://127.0.0.1:8000/api/recommend?user_id=u0012&k=3"
```

### 推荐语义

- 基础推荐按 C29 的分数从高到低排序，过滤：
  - `R[i,j] == 0`（不推荐已读）；
  - `owner_id == 当前 user_id` 的原始内容（不推荐自己的原始内容）。
- 基础推荐每项 `exploration=false`。
- 新发布内容不参与基础打分，只在有非本人新内容时占用最后一个探索位：
  - `exploration=true`；
  - `score=0.0`；
  - `reason="新发布内容，探索推荐"`。
- 探索位取最新一条非本人发布内容；如果最新一条是本人内容，会继续向前找。
- 基础结果已满 `k` 条时替换最后一条；不足 `k` 时直接追加；最终长度不超过
  `k`。`k=1` 且存在探索内容时，探索位就是唯一一条。
- 没有可探索的新内容时返回基础结果。
- 响应字段只有 `item_id/title/category/score/reason/exploration`，不返回
  `owner_id`。

### 成功响应

```json
[
  {
    "item_id": "i0007",
    "title": "内容7",
    "category": "社团活动",
    "score": 20.1958,
    "reason": "因为你关注与你关注方向相近的《社团活动》内容，所以为你推荐。",
    "exploration": false
  },
  {
    "item_id": "i0035",
    "title": "内容35",
    "category": "讲座信息",
    "score": 13.7528,
    "reason": "因为你关注与你关注方向相近的《讲座信息》内容，所以为你推荐。",
    "exploration": false
  },
  {
    "item_id": "i0017",
    "title": "内容17",
    "category": "社团活动",
    "score": 13.7257,
    "reason": "因为你关注与你关注方向相近的《社团活动》内容，所以为你推荐。",
    "exploration": false
  }
]
```

### 错误

| 情况 | 状态码 | `detail` |
|---|---:|---|
| 用户不存在 | 404 | 字符串 `"user not found"` |
| `user_id` 为空串 | 422 | 字符串 `"user_id must be a non-empty string"` |
| `k` 不在 1–50 | 422 | 字符串 `"k must be between 1 and 50"` |
| `k` 不是整数 | 422 | FastAPI 校验数组 |
| 缺少必填 query 参数 | 422 | FastAPI 校验数组 |

## 5. POST `/api/recommend/batch`

### 请求

```json
{
  "users": [
    {"user_id": "u0012", "k": 1},
    {"user_id": "u9999", "k": 1}
  ]
}
```

- `users` 必须是数组，最多 50 个条目；长度为 0 时返回空结果列表。
- 每个条目是对象，包含 `user_id`；`k` 可省略，默认 10。
- 顶层校验失败返回 422 字符串；单条目错误只写入该条结果，不影响其他条目。

### 成功响应

```json
{
  "results": [
    {
      "user_id": "u0012",
      "ok": true,
      "items": [
        {
          "item_id": "i0007",
          "title": "内容7",
          "category": "社团活动",
          "score": 20.1958,
          "reason": "因为你关注与你关注方向相近的《社团活动》内容，所以为你推荐。",
          "exploration": false
        }
      ],
      "error": null
    },
    {
      "user_id": "u9999",
      "ok": false,
      "items": [],
      "error": {
        "status_code": 404,
        "detail": "user not found"
      }
    }
  ]
}
```

结果顺序与请求输入顺序一致。有效的用户结果与相同参数的
`GET /api/recommend` 完全一致；每个有效子请求都会按单查同样的 key 规则
查/写缓存。无效用户或参数不会计入缓存 hits/misses。

### 错误

| 情况 | 额外结果 / 状态 |
|---|---|
| `users` 缺失或不是列表 | 顶层 422 `{"detail": "users must be a list"}` |
| `users` 超过 50 个 | 顶层 422 `{"detail": "at most 50 users per batch"}` |
| 条目不是对象 | 该条 `ok=false`，`error.status_code=422`，`detail="user entry must be an object"` |
| `user_id` 缺失/空/非字符串 | 该条 `ok=false`，`error.status_code=422`，`detail="user_id must be a non-empty string"` |
| 用户不存在 | 该条 `ok=false`，`error.status_code=404`，`detail="user not found"` |
| `k` 非整数或越界 | 该条 `ok=false`，`error.status_code=422`，对应字符串 detail |

50 个用户允许，51 个返回顶层 422。

## 6. POST `/api/publish`

### 请求

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `user_id` | string | 是 | 发布者；必须非空且存在 |
| `text` | string | 是 | 正文；先 `strip()`，长度必须 ≥ 4 |
| `title` | string | 否 | 为空时服务取 `text.strip()[:20]` |
| `category` | string | 否 | 为空时服务取 `"校园动态"` |

校验顺序是先 `user_id`，再 `text`。`title`/`category` 不改变审核结果。

```json
{
  "user_id": "u0008",
  "text": "期末周图书馆延长开放，欢迎同学们来自习。",
  "title": "期末自习安排",
  "category": "校园动态"
}
```

### 成功响应：审核通过

```json
{
  "audit": {
    "label": "normal",
    "confidence": 0.62,
    "evidence": "",
    "evidence_status": "normal",
    "attempts": 1,
    "parse_error": null,
    "degraded": false,
    "mode": "mock",
    "network_attempts": 0,
    "fallback_reason": null
  },
  "published": true,
  "item": {
    "item_id": "p0001",
    "owner_id": "u0008",
    "title": "期末自习安排",
    "category": "校园动态",
    "created_ts": 1798545159,
    "text": "期末周图书馆延长开放，欢迎同学们来自习。"
  }
}
```

语义：

- 只有 `audit.label == "normal"` 才 `published=true`，并调用
  `RecommendService.add_published_item()` 生成 `pNNNN`、加入内存池、调用
  `invalidate_cache()` 清空推荐缓存。
- `invalidate_cache()` 只清缓存条目，不重置累计 hits/misses/evictions。
- 发布响应中的 `audit` 不包含 `text`；`/api/audit` 的记录会带 `text`。
- `published` 的判定只看 `audit.label`；请同时检查 `degraded`、
  `parse_error` 和 `fallback_reason` 作为审核质量信息。

### 成功响应：被拦截

```http
POST /api/publish
Content-Type: application/json

{"user_id":"u0008","text":"微信代写，私聊"}
```

```json
{
  "audit": {
    "label": "ad",
    "confidence": 0.62,
    "evidence": "微信代写，私聊",
    "evidence_status": "matched",
    "attempts": 1,
    "parse_error": null,
    "degraded": false,
    "mode": "mock",
    "network_attempts": 0,
    "fallback_reason": null
  },
  "published": false,
  "item": null
}
```

- 非 normal 时 `published=false`、`item=null`；不调用
  `add_published_item()`，内容池不变，也不会因这次发布清空推荐缓存。
- 被拦截记录仍会追加到审核记录，方便审计。
- 校验失败的请求（缺少/非法 user_id、未知用户、短文本）不会进入审核，
  也不会进入内容池或产生审核记录。

### 错误

| 情况 | 状态码 | `detail` |
|---|---:|---|
| `user_id` 缺失/空串/非字符串 | 422 | 字符串 `"user_id is required"` |
| `user_id` 不存在 | 404 | 字符串 `"user not found"` |
| `text` strip 后长度 < 4 | 400 | 字符串 `"text too short"` |

## 7. GET `/api/audit`

### 请求

| 参数 | 位置 | 类型 | 默认 | 说明 |
|---|---|---|---|---|
| `limit` | query | integer | 20 | 返回最近 `limit` 条审核记录；前端当前传 15 |

API 按追加顺序返回最近 `limit` 条记录（旧到新）；前端展示时会反转，使最新
记录显示在前面。

```bash
curl -s "http://127.0.0.1:8000/api/audit?limit=1"
```

### 成功响应

每个记录包含 `text` 和审核字段：

```json
[
  {
    "text": "微信代写，私聊",
    "label": "ad",
    "confidence": 0.62,
    "evidence": "微信代写，私聊",
    "evidence_status": "matched",
    "attempts": 1,
    "parse_error": null,
    "degraded": false,
    "mode": "mock",
    "network_attempts": 0,
    "fallback_reason": null
  }
]
```

- 通过审核和被拦截的发布都会追加记录；参数校验失败不会追加。
- 记录只在进程内存中，重启清空。
- 审核记录与推荐池是不同的数据结构：被拦截记录不会因为“可见”而进入推荐。

## 8. GET `/api/stats`

返回服务、数据和缓存观测字段，字段全部为 JSON 数字/字符串/null：

```json
{
  "users": 320,
  "items": 60,
  "interactions": 5290,
  "llm_backend": "mock",
  "llm_model": "offline-mock",
  "warm_sec": 0.0,
  "cache_size": 0,
  "cache_capacity": 256,
  "cache_ttl_sec": 60.0,
  "cache_hits": 0,
  "cache_misses": 0,
  "cache_evictions": 0,
  "cache_hit_rate": 0.0
}
```

| 字段 | 含义 |
|---|---|
| `users` / `items` / `interactions` | 原始数据的用户数、内容数、交互数；`items` 始终是原始 60 条，不因新发布增加 |
| `llm_backend` / `llm_model` | 当前 LLM 客户端后端和模型名 |
| `warm_sec` | 启动时预热耗时（秒） |
| `cache_size` | 当前缓存保留条目数；过期条目采用访问时惰性清理，可能暂时包含尚未被访问的过期条目 |
| `cache_capacity` | 缓存容量，当前为 256 |
| `cache_ttl_sec` | TTL 秒数，当前为 60.0 |
| `cache_hits` | 合法推荐/批量子请求命中缓存的累计次数 |
| `cache_misses` | 合法请求首次或过期后未命中的累计次数；校验失败不计入 |
| `cache_evictions` | 容量淘汰 + TTL 过期删除的累计条数；`invalidate_cache()` 清空不算淘汰 |
| `cache_hit_rate` | `cache_hits / (cache_hits + cache_misses)`，保留 4 位小数；无请求为 `0.0` |

### 缓存语义

- 缓存 key：`user_id:k`；value：完整推荐列表（含 `exploration` 和解释）。
- LRU 容量 256；插入超过容量时淘汰最久未使用条目；命中时
  `move_to_end`。
- TTL 60 秒；过期条目在下次查询时删除并按 miss 重算。
- 发布入池成功后 `add_published_item()` 调用 `invalidate_cache()` 清空条目，
  但 hits/misses/evictions 累计计数不回退。
- 缓存命中直接返回缓存列表，不重新打分或解释；批量命中用户不参与打分。

## 9. 错误码速查

| 状态码 | 使用场景 |
|---:|---|
| 200 | 成功；`/api/publish` 被拦截仍返回 200，通过 `published`/`item` 区分 |
| 400 | 发布正文 strip 后少于 4 个字符 |
| 404 | 未知用户；`/api/login`、`/api/recommend`、`/api/publish`、批量单条 |
| 422 | 参数类型/范围错误；发布缺 user_id；批量顶层 users 非法或超过 50；批量单条 user_id/k 错误 |
| 500 | 未预期的服务异常；不要用 500 代替上述可预期错误 |

自定义错误的 `detail` 是字符串；FastAPI 参数类型校验失败的 `detail` 是数组。
