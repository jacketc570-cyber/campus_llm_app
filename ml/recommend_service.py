"""C29 推荐服务：候选、排序、解释与缓存的统一入口。

服务不依赖 FastAPI，便于单测；app/main.py 负责把 RecommendError 转换为
HTTPException，并保持单用户的响应字段兼容。
"""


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
        self.cache = {}

    @property
    def cache_size(self):
        return len(self.cache)

    def invalidate_cache(self):
        self.cache.clear()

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

    def recommend(self, user_id, k=10):
        """返回单用户的推荐列表；字段与改造前 /api/recommend 兼容。"""
        self._validate_request(user_id, k)
        cache_key = f"{user_id}:{k}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        i = int(user_id[1:]) - 1
        scores = self.model.score(self.R)
        candidates = [
            j for j in scores[i].argsort()[::-1] if self.R[i, j] == 0
        ][:k]
        out = []
        for j in candidates:
            item = self.items_by_id[f"i{j + 1:04d}"]
            reason = f"与你关注方向相近的《{item['category']}》内容"
            out.append({
                "item_id": item["item_id"],
                "title": item["title"],
                "category": item["category"],
                "score": round(float(scores[i, j]), 4),
                "reason": self.llm.explain(user_id, item["title"], reason),
            })
        self.cache[cache_key] = out
        return out

    def recommend_batch(self, entries):
        """批量推荐；单个用户错误只写入该条结果，不影响其他用户。"""
        if not isinstance(entries, list):
            raise RecommendError(422, "users must be a list")
        if len(entries) > self.max_batch:
            raise RecommendError(
                422, f"at most {self.max_batch} users per batch"
            )
        results = []
        for entry in entries:
            if not isinstance(entry, dict):
                results.append({
                    "user_id": None,
                    "ok": False,
                    "items": [],
                    "error": {
                        "status_code": 422,
                        "detail": "user entry must be an object",
                    },
                })
                continue
            user_id = entry.get("user_id")
            k = entry.get("k", 10)
            try:
                items = self.recommend(user_id, k)
            except RecommendError as exc:
                results.append({
                    "user_id": user_id if isinstance(user_id, str) else None,
                    "ok": False,
                    "items": [],
                    "error": {
                        "status_code": exc.status_code,
                        "detail": exc.detail,
                    },
                })
            else:
                results.append({
                    "user_id": user_id,
                    "ok": True,
                    "items": items,
                    "error": None,
                })
        return results
