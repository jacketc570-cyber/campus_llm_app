"""C29 推荐服务：候选、排序、解释与缓存的统一入口。

服务不依赖 FastAPI，便于单测；app/main.py 负责把 RecommendError 转换为
HTTPException，并保持单用户的响应字段兼容。

C34 在服务内部增加有界 LRU+TTL 缓存、ItemKNN top-k 相似度预计算，以及
按 k 分组的批量冷路径打分；推荐规则和响应字段保持不变。
"""
import time
from collections import OrderedDict

import numpy as np


class RecommendError(Exception):
    """推荐服务可预期的请求错误，带统一 HTTP 状态码和字符串 detail。"""

    def __init__(self, status_code, detail):
        self.status_code = int(status_code)
        self.detail = str(detail)
        super().__init__(self.detail)


class RecommendService:
    def __init__(
        self, data, R, model, llm,
        k_min=1, k_max=50, max_batch=50,
        cache_capacity=256, cache_ttl_sec=60.0,
    ):
        self.data = data
        self.R = R
        self.model = model
        self.llm = llm
        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.max_batch = int(max_batch)
        self.user_ids = {u["user_id"] for u in data["users"]}
        self.items_by_id = {it["item_id"]: it for it in data["items"]}
        self.cache = OrderedDict()
        self.cache_capacity = int(cache_capacity)
        self.cache_ttl_sec = float(cache_ttl_sec)
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_evictions = 0
        self.published_items = []
        self._next_published_id = 1
        self._prepare_similarity()

    @property
    def cache_size(self):
        return len(self.cache)

    @property
    def cache_hit_rate(self):
        total = self.cache_hits + self.cache_misses
        return round(self.cache_hits / total, 4) if total else 0.0

    def invalidate_cache(self):
        # 发布入池后清空条目；累计命中/未命中/淘汰计数不回退。
        self.cache.clear()

    def _prepare_similarity(self):
        """初始化时预算 ItemKNN 的 top-k 掩码相似度。

        非 ItemKNN 模型保留兼容退路：只在初始化时调用一次 model.score(R)。
        """
        if not hasattr(self.model, "S_") or not hasattr(self.model, "topk"):
            self.S_topk_ = None
            self._fallback_scores = self.model.score(self.R)
            return
        S = self.model.S_.copy()
        topk = int(self.model.topk)
        if topk < S.shape[0]:
            for j in range(S.shape[0]):
                keep = np.argsort(S[j])[::-1][:topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        self.S_topk_ = S
        self._fallback_scores = None

    def _cache_get(self, cache_key):
        entry = self.cache.get(cache_key)
        if entry is None:
            self.cache_misses += 1
            return None
        inserted_at, cached = entry
        if time.monotonic() - inserted_at <= self.cache_ttl_sec:
            self.cache.move_to_end(cache_key)
            self.cache_hits += 1
            return cached
        del self.cache[cache_key]
        self.cache_evictions += 1
        self.cache_misses += 1
        return None

    def _cache_put(self, cache_key, items):
        self.cache[cache_key] = (time.monotonic(), items)
        self.cache.move_to_end(cache_key)
        while len(self.cache) > self.cache_capacity:
            self.cache.popitem(last=False)
            self.cache_evictions += 1

    def add_published_item(self, owner_id, text, title=None,
                           category=None, created_ts=None):
        """把审核通过的新内容放入本服务的内存池，并清空推荐缓存。"""
        text = text.strip()
        item = {
            "item_id": f"p{self._next_published_id:04d}",
            "owner_id": owner_id,
            "title": (title or "").strip() or text[:20],
            "category": (category or "").strip() or "校园动态",
            "created_ts": int(
                created_ts if created_ts is not None else time.time()
            ),
            "text": text,
        }
        self._next_published_id += 1
        self.published_items.append(item)
        self.invalidate_cache()
        return item

    def _validate_request(self, user_id, k):
        if not isinstance(user_id, str) or not user_id:
            raise RecommendError(422, "user_id must be a non-empty string")
        if user_id not in self.user_ids:
            raise RecommendError(404, "user not found")
        if isinstance(k, bool) or not isinstance(k, int):
            raise RecommendError(422, "k must be an integer")
        if not self.k_min <= k <= self.k_max:
            raise RecommendError(
                422, f"k must be between {self.k_min} and {self.k_max}"
            )

    def _score_row(self, user_index):
        if self.S_topk_ is not None:
            return self.R[user_index] @ self.S_topk_
        return self._fallback_scores[user_index]

    def _score_rows(self, user_indices):
        if self.S_topk_ is not None:
            return self.R[user_indices] @ self.S_topk_
        return self._fallback_scores[user_indices]

    def _build_items(self, user_id, k, row_scores):
        """用一行分数完成候选过滤、解释与探索位；不读写缓存。"""
        i = int(user_id[1:]) - 1
        candidates = [
            j for j in row_scores.argsort()[::-1]
            if self.R[i, j] == 0
            and self.items_by_id[f"i{j + 1:04d}"]["owner_id"] != user_id
        ][:k]
        out = []
        for j in candidates:
            item = self.items_by_id[f"i{j + 1:04d}"]
            reason = f"与你关注方向相近的《{item['category']}》内容"
            out.append({
                "item_id": item["item_id"],
                "title": item["title"],
                "category": item["category"],
                "score": round(float(row_scores[j]), 4),
                "reason": self.llm.explain(user_id, item["title"], reason),
                "exploration": False,
            })
        explore = next(
            (
                item for item in reversed(self.published_items)
                if item["owner_id"] != user_id
            ),
            None,
        )
        if explore is not None:
            if len(out) == k:
                out.pop()
            out.append({
                "item_id": explore["item_id"],
                "title": explore["title"],
                "category": explore["category"],
                "score": 0.0,
                "reason": "新发布内容，探索推荐",
                "exploration": True,
            })
        return out

    def recommend(self, user_id, k=10):
        """返回单用户的推荐列表；字段与改造前 /api/recommend 兼容。"""
        self._validate_request(user_id, k)
        cache_key = f"{user_id}:{k}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        i = int(user_id[1:]) - 1
        row_scores = self._score_row(i)
        out = self._build_items(user_id, k, row_scores)
        self._cache_put(cache_key, out)
        return out

    def recommend_batch(self, entries):
        """批量推荐；单用户错误只写入该条，合法未命中按 k 分组计算。"""
        if not isinstance(entries, list):
            raise RecommendError(422, "users must be a list")
        if len(entries) > self.max_batch:
            raise RecommendError(
                422, f"at most {self.max_batch} users per batch"
            )

        results = [None] * len(entries)
        pending = []
        for pos, entry in enumerate(entries):
            if not isinstance(entry, dict):
                results[pos] = {
                    "user_id": None,
                    "ok": False,
                    "items": [],
                    "error": {
                        "status_code": 422,
                        "detail": "user entry must be an object",
                    },
                }
                continue
            user_id = entry.get("user_id")
            k = entry.get("k", 10)
            try:
                self._validate_request(user_id, k)
            except RecommendError as exc:
                results[pos] = {
                    "user_id": user_id if isinstance(user_id, str) else None,
                    "ok": False,
                    "items": [],
                    "error": {
                        "status_code": exc.status_code,
                        "detail": exc.detail,
                    },
                }
                continue

            cache_key = f"{user_id}:{k}"
            cached = self._cache_get(cache_key)
            if cached is not None:
                results[pos] = {
                    "user_id": user_id,
                    "ok": True,
                    "items": cached,
                    "error": None,
                }
            else:
                pending.append((pos, user_id, k))

        groups = {}
        for pos, user_id, k in pending:
            groups.setdefault(k, []).append((pos, user_id))
        for k, group in groups.items():
            indices = [int(user_id[1:]) - 1 for _, user_id in group]
            score_rows = self._score_rows(indices)
            for (pos, user_id), row_scores in zip(group, score_rows):
                items = self._build_items(user_id, k, row_scores)
                self._cache_put(f"{user_id}:{k}", items)
                results[pos] = {
                    "user_id": user_id,
                    "ok": True,
                    "items": items,
                    "error": None,
                }
        return results
