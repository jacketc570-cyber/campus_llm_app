# -*- coding: utf-8 -*-
"""C32：用 TestClient 固定 app/main.py 的四个功能区与 C28-C31 接口行为。"""
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app.main as app_main  # noqa: E402


NORMAL_TEXT = "期末周图书馆延长开放，欢迎同学们来自习。"
REC_FIELDS = {
    "item_id",
    "title",
    "category",
    "score",
    "reason",
    "exploration",
}
PUBLISH_ITEM_FIELDS = {
    "item_id",
    "owner_id",
    "title",
    "category",
    "created_ts",
}


class ApiTest(unittest.TestCase):
    def setUp(self):
        app_main.ENGINE["audit"].clear()
        self._old_llm = app_main.ENGINE["llm"]
        app_main.ENGINE["llm"] = app_main.llm_client.LLMClient(backend="mock")
        self._cm = TestClient(app_main.app)
        self.client = self._cm.__enter__()
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        self._cm.__exit__(None, None, None)
        app_main.ENGINE["llm"] = self._old_llm
        app_main.ENGINE["audit"].clear()

    def _read_items(self, user_id):
        return {
            record["item_id"]
            for record in app_main.DATA["inter"]
            if record["user_id"] == user_id
        }

    def _recommend(self, user_id, k):
        response = self.client.get(
            "/api/recommend", params={"user_id": user_id, "k": k}
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _publish(self, **payload):
        return self.client.post("/api/publish", json=payload)

    def test_index_serves_four_sections(self):
        """1. 页面入口包含身份、发布内容、推荐流、审核记录四个功能区。"""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        for section in ("身份", "发布内容", "推荐流", "审核记录"):
            self.assertIn(section, response.text)

    def test_login_valid_and_unknown(self):
        """2. 登录：已知用户返回显示名，未知用户返回 404。"""
        response = self.client.post("/api/login", json={"user_id": "u0008"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(), {"user_id": "u0008", "name": "用户0008"}
        )

        response = self.client.post("/api/login", json={"user_id": "u9999"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "user not found")

    def test_recommend_excludes_read_items(self):
        """3. 推荐不泄漏已读内容，normal 用户全读时为空。"""
        rows = self._recommend("u0012", 3)
        self.assertEqual(len(rows), 3)
        read_items = self._read_items("u0012")
        for row in rows:
            self.assertEqual(set(row), REC_FIELDS)
            self.assertFalse(row["exploration"])
            self.assertNotIn(row["item_id"], read_items)

        self.assertEqual(self._recommend("u0001", 10), [])

    def test_own_original_item_filtered(self):
        """4. 自己的原始内容不会推荐给自己，u0029 的 i0032 必须被排除。"""
        rows = self._recommend("u0029", 50)
        ids = {row["item_id"] for row in rows}
        read_items = self._read_items("u0029")
        expected = {
            item["item_id"]
            for item in app_main.DATA["items"]
            if item["item_id"] not in read_items
            and item["owner_id"] != "u0029"
        }
        self.assertEqual(len(rows), 23)
        self.assertEqual(ids, expected)
        self.assertNotIn("i0032", ids)

    def test_recommend_errors(self):
        """5. 推荐错误码和字符串 detail。"""
        response = self.client.get(
            "/api/recommend", params={"user_id": "u9999", "k": 10}
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "user not found")

        for k in (0, 51):
            response = self.client.get(
                "/api/recommend", params={"user_id": "u0012", "k": k}
            )
            self.assertEqual(response.status_code, 422)
            self.assertEqual(
                response.json()["detail"], "k must be between 1 and 50"
            )

        response = self.client.get(
            "/api/recommend", params={"user_id": "u0012", "k": "abc"}
        )
        self.assertEqual(response.status_code, 422)

    def test_batch_matches_single_and_isolates_errors(self):
        """6. 批量结果与单查一致，错误条目不影响其他用户。"""
        single_u0012 = self._recommend("u0012", 2)
        single_u0008 = self._recommend("u0008", 1)
        entries = [
            {"user_id": "u0012", "k": 2},
            {"user_id": "u9999", "k": 2},
            {"user_id": "u0008", "k": 1},
            {"user_id": "u0012", "k": 0},
            {"user_id": "u0008", "k": 1},
        ]
        response = self.client.post(
            "/api/recommend/batch", json={"users": entries}
        )
        self.assertEqual(response.status_code, 200)
        results = response.json()["results"]
        self.assertEqual(len(results), 5)

        self.assertTrue(results[0]["ok"])
        self.assertEqual(results[0]["items"], single_u0012)
        self.assertIsNone(results[0]["error"])
        self.assertTrue(results[2]["ok"])
        self.assertEqual(results[2]["items"], single_u0008)
        self.assertTrue(results[4]["ok"])
        self.assertEqual(results[4]["items"], single_u0008)

        self.assertFalse(results[1]["ok"])
        self.assertEqual(results[1]["items"], [])
        self.assertEqual(results[1]["error"]["status_code"], 404)
        self.assertEqual(results[1]["error"]["detail"], "user not found")
        self.assertFalse(results[3]["ok"])
        self.assertEqual(results[3]["items"], [])
        self.assertEqual(results[3]["error"]["status_code"], 422)
        self.assertEqual(
            results[3]["error"]["detail"], "k must be between 1 and 50"
        )

    def test_batch_top_level_validation(self):
        """7. 批量顶层参数和 50/51 边界。"""
        for body in ({}, {"users": "u0012"}, {"users": None}):
            response = self.client.post("/api/recommend/batch", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["detail"], "users must be a list")

        many = [{"user_id": "u0012", "k": 1} for _ in range(51)]
        response = self.client.post(
            "/api/recommend/batch", json={"users": many}
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"], "at most 50 users per batch"
        )

        fifty = [{"user_id": "u0012", "k": 1} for _ in range(50)]
        response = self.client.post(
            "/api/recommend/batch", json={"users": fifty}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["results"]), 50)

    def test_publish_approved_invalidates_cache_and_enters_pool(self):
        """8. 通过审核后入池、清缓存，新内容成为其他用户的探索位。"""
        self.assertEqual(len(self._recommend("u0012", 2)), 2)
        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["cache_size"], 1)

        response = self._publish(
            user_id="u0008",
            text=NORMAL_TEXT,
            title="期末自习安排",
            category="校园动态",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["audit"]["label"], "normal")
        self.assertTrue(payload["published"])
        item = payload["item"]
        self.assertEqual(item["item_id"], "p0001")
        self.assertEqual(item["owner_id"], "u0008")
        self.assertEqual(item["title"], "期末自习安排")
        self.assertEqual(item["category"], "校园动态")
        self.assertTrue(PUBLISH_ITEM_FIELDS.issubset(item))
        self.assertIsInstance(item["created_ts"], int)

        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["cache_size"], 0)

        rows = self._recommend("u0012", 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["item_id"], "p0001")
        self.assertTrue(rows[-1]["exploration"])
        self.assertEqual(rows[-1]["score"], 0.0)
        self.assertEqual(rows[-1]["reason"], "新发布内容，探索推荐")
        self.assertFalse(rows[0]["exploration"])

        one = self._recommend("u0012", 1)
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0]["item_id"], "p0001")

        own = self._recommend("u0008", 2)
        self.assertEqual(len(own), 2)
        self.assertNotIn("p0001", {row["item_id"] for row in own})
        self.assertTrue(all(not row["exploration"] for row in own))

        single_u0012 = self._recommend("u0012", 2)
        single_u0008 = self._recommend("u0008", 2)
        response = self.client.post(
            "/api/recommend/batch",
            json={"users": [
                {"user_id": "u0012", "k": 2},
                {"user_id": "u0008", "k": 2},
            ]},
        )
        self.assertEqual(response.status_code, 200)
        results = response.json()["results"]
        self.assertEqual(results[0]["items"], single_u0012)
        self.assertEqual(results[1]["items"], single_u0008)

    def test_publish_blocked_not_in_pool(self):
        """9. 被审核拦截的内容不入池，推荐和统计不变。"""
        baseline = self._recommend("u0012", 2)
        response = self._publish(user_id="u0008", text="微信代写，私聊")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["published"])
        self.assertIsNone(payload["item"])
        self.assertEqual(payload["audit"]["label"], "ad")
        self.assertIn("微信", payload["audit"]["evidence"])

        rows = self._recommend("u0012", 2)
        self.assertEqual(rows, baseline)
        self.assertFalse(any(row["item_id"].startswith("p") for row in rows))
        self.assertTrue(all(not row["exploration"] for row in rows))
        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["items"], 60)

        audits = self.client.get("/api/audit", params={"limit": 15}).json()
        self.assertTrue(any(record["text"] == "微信代写，私聊" for record in audits))

    def test_publish_validation_errors(self):
        """10. 发布参数错误不能进入审核或内容池。"""
        for payload in ({}, {"user_id": "", "text": NORMAL_TEXT},
                        {"user_id": 123, "text": NORMAL_TEXT}):
            response = self._publish(**payload)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["detail"], "user_id is required")

        response = self._publish(user_id="u9999", text=NORMAL_TEXT)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "user not found")

        response = self._publish(user_id="u0008", text="abc")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "text too short")

        self.assertEqual(self.client.get("/api/audit").json(), [])
        self.assertEqual(app_main.ENGINE["service"].published_items, [])

    def test_exploration_uses_newest_non_own(self):
        """11. 探索位跳过本人最新内容，选择最新的非本人发布。"""
        first = self._publish(
            user_id="u0008", text=NORMAL_TEXT, title="第一条"
        )
        self.assertEqual(first.status_code, 200)
        second = self._publish(
            user_id="u0001", text="大家期末加油，合理安排复习时间。"
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["item"]["item_id"], "p0002")

        u0001_rows = self._recommend("u0001", 2)
        self.assertEqual([row["item_id"] for row in u0001_rows], ["p0001"])

        for user_id in ("u0008", "u0012"):
            rows = self._recommend(user_id, 2)
            self.assertEqual(rows[-1]["item_id"], "p0002")
            self.assertTrue(rows[-1]["exploration"])
            self.assertNotIn("p0001", {row["item_id"] for row in rows})

        self.assertNotIn(
            "p0001", {row["item_id"] for row in self._recommend("u0008", 2)}
        )

    def test_publish_defaults(self):
        """12. title/category 为空时由服务生成默认值。"""
        text = "欢迎同学们来图书馆自习并参加期末复习交流活动。"
        self.assertGreater(len(text), 20)
        response = self._publish(user_id="u0008", text=text)
        self.assertEqual(response.status_code, 200)
        item = response.json()["item"]
        self.assertEqual(item["item_id"], "p0001")
        self.assertEqual(item["title"], text.strip()[:20])
        self.assertEqual(item["category"], "校园动态")
        self.assertIsInstance(item["created_ts"], int)


if __name__ == "__main__":
    unittest.main()
