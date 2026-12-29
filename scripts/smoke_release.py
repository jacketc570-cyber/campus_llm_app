#!/usr/bin/env python
"""C41 发布前真实 HTTP 冒烟测试。

在一个刚启动、缓存为空、内容池为空的本地服务上运行：
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8779
    python scripts/smoke_release.py --base-url http://127.0.0.1:8779

脚本只使用标准库，覆盖首页、登录、推荐、批量错误隔离、normal 发布入池、
其他用户的探索位、ad 拦截、审核记录、统计和缺 user_id 的发布错误。
要求服务进程是新启动的；运行后进程内会有测试发布内容，不写回数据文件。
"""

import argparse
import http.client
import json
from urllib.parse import urlsplit


def make_client(base_url):
    parts = urlsplit(base_url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError("base URL must be http://host[:port]")
    host = parts.hostname
    port = parts.port or 80

    def request(method, path, payload=None, parse_json=True):
        conn = http.client.HTTPConnection(host, port, timeout=15)
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        parsed = json.loads(raw.decode("utf-8")) if parse_json and raw else None
        return response.status, parsed, raw

    return request


def main():
    parser = argparse.ArgumentParser(description="C41 release HTTP smoke test")
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000",
        help="freshly started local service, default http://127.0.0.1:8000",
    )
    args = parser.parse_args()
    request = make_client(args.base_url)

    status, _, raw_html = request("GET", "/", parse_json=False)
    html = raw_html.decode("utf-8")
    headings = ["身份", "发布内容", "推荐流", "审核记录"]
    assert status == 200 and all(heading in html for heading in headings), (
        status, headings
    )

    status, login, _ = request("POST", "/api/login", {"user_id": "u0008"})
    assert status == 200 and login["name"] == "用户0008", login

    status, baseline, _ = request(
        "GET", "/api/recommend?user_id=u0012&k=2"
    )
    assert status == 200 and len(baseline) == 2, baseline
    assert all(not row["item_id"].startswith("p") for row in baseline)

    status, batch, _ = request(
        "POST",
        "/api/recommend/batch",
        {"users": [
            {"user_id": "u0012", "k": 1},
            {"user_id": "u9999", "k": 1},
        ]},
    )
    assert status == 200 and batch["results"][0]["ok"] is True
    assert batch["results"][1]["ok"] is False
    assert batch["results"][1]["error"]["status_code"] == 404

    normal_text = "期末周图书馆延长开放，欢迎同学们来自习。"
    status, published, _ = request("POST", "/api/publish", {
        "user_id": "u0008",
        "text": normal_text,
    })
    assert status == 200 and published["published"] is True
    assert published["audit"]["label"] == "normal"
    item = published["item"]
    assert item["item_id"] == "p0001" and item["owner_id"] == "u0008"

    status, after, _ = request(
        "GET", "/api/recommend?user_id=u0012&k=2"
    )
    assert status == 200 and len(after) == 2
    assert after[-1]["item_id"] == "p0001"
    assert after[-1]["exploration"] is True
    assert after[-1]["score"] == 0.0

    status, blocked, _ = request("POST", "/api/publish", {
        "user_id": "u0008",
        "text": "微信代写，私聊",
    })
    assert status == 200 and blocked["published"] is False
    assert blocked["item"] is None and blocked["audit"]["label"] == "ad"

    status, audits, _ = request("GET", "/api/audit?limit=2")
    assert status == 200 and [row["label"] for row in audits] == ["normal", "ad"]

    status, stats, _ = request("GET", "/api/stats")
    assert status == 200 and stats["users"] == 320 and stats["items"] == 60
    assert stats["cache_capacity"] == 256 and stats["cache_ttl_sec"] == 60.0

    status, invalid, _ = request("POST", "/api/publish", {"text": normal_text})
    assert status == 422 and invalid["detail"] == "user_id is required"

    print(json.dumps({
        "root": {"status": 200, "sections": headings},
        "login": login,
        "recommend_before": {
            "n": len(baseline),
            "ids": [row["item_id"] for row in baseline],
        },
        "batch": {
            "valid_ok": batch["results"][0]["ok"],
            "invalid_ok": batch["results"][1]["ok"],
            "invalid_error": batch["results"][1]["error"],
        },
        "publish_normal": {
            "published": published["published"],
            "item_id": item["item_id"],
            "owner_id": item["owner_id"],
            "title": item["title"],
        },
        "recommend_after": {
            "n": len(after),
            "last": {
                "item_id": after[-1]["item_id"],
                "exploration": after[-1]["exploration"],
                "score": after[-1]["score"],
                "reason": after[-1]["reason"],
            },
        },
        "publish_blocked": {
            "published": blocked["published"],
            "label": blocked["audit"]["label"],
            "item": blocked["item"],
        },
        "audit_labels": [row["label"] for row in audits],
        "stats": stats,
        "invalid_publish": invalid,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
