"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import recommend_service as RS  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "service": None, "audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["service"] = RS.RecommendService(DATA, R, ENGINE["rec"], ENGINE["llm"])
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 只有 normal 才进入推荐池。"""
    uid = body.get("user_id")
    if not isinstance(uid, str) or not uid.strip():
        raise HTTPException(422, "user_id is required")
    uid = uid.strip()
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    item = None
    if res["label"] == "normal":
        item = ENGINE["service"].add_published_item(
            uid, text, body.get("title"), body.get("category")
        )
    return {"audit": res,
            "published": res["label"] == "normal",
            "item": item}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    try:
        return JSONResponse(ENGINE["service"].recommend(user_id, k))
    except RS.RecommendError as exc:
        raise HTTPException(exc.status_code, exc.detail)


@app.post("/api/recommend/batch")
def recommend_batch(body: dict):
    """一次处理多个用户；单用户错误写入该条结果，不影响其他用户。"""
    users = body.get("users")
    if not isinstance(users, list):
        raise HTTPException(422, "users must be a list")
    try:
        results = ENGINE["service"].recommend_batch(users)
    except RS.RecommendError as exc:
        raise HTTPException(exc.status_code, exc.detail)
    return {"results": results}


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    svc = ENGINE["service"]
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"),
            "cache_size": svc.cache_size if svc else 0,
            "cache_capacity": svc.cache_capacity if svc else 256,
            "cache_ttl_sec": svc.cache_ttl_sec if svc else 60.0,
            "cache_hits": svc.cache_hits if svc else 0,
            "cache_misses": svc.cache_misses if svc else 0,
            "cache_evictions": svc.cache_evictions if svc else 0,
            "cache_hit_rate": svc.cache_hit_rate if svc else 0.0}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
