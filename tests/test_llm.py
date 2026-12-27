# -*- coding: utf-8 -*-
"""C26：LLM 证据抽取、JSON 重试与离线降级测试。

全部通过 patch/内存数据测试，不访问网络、不使用真实 API key。
"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import llm_client as L  # noqa: E402


VALID_JSON = json.dumps({
    "label": "ad",
    "confidence": 0.8,
    "evidence": "模型随便编的证据",
})


class TestEvidenceStatus(unittest.TestCase):
    def test_trigger_at_start_middle_and_end(self):
        """l1：三类触发词放在句首/句中/句尾，证据都是原文子串且包含触发词。"""
        cases = [
            ("ad", "微信", "微信有人发广告", "请大家注意微信广告", "这里有人发微信"),
            ("abuse", "脑子", "脑子有病吧", "你真是脑子有病", "这人真是脑子"),
            ("privacy", "身份证", "身份证号给我", "请把身份证号发我", "请提供身份证"),
        ]
        for label, trigger, start_text, middle_text, end_text in cases:
            for text in (start_text, middle_text, end_text):
                with self.subTest(label=label, text=text):
                    evidence, status = L.extract_evidence_with_status(text, label)
                    self.assertEqual(status, "matched")
                    self.assertIn(trigger, evidence)
                    self.assertIn(evidence, text)

    def test_no_match_and_normal(self):
        """l2：非 normal 无触发词返回 no_match；normal 返回空证据和 normal。"""
        evidence, status = L.extract_evidence_with_status("普通聊天内容", "ad")
        self.assertEqual(evidence, "")
        self.assertEqual(status, "no_match")

        evidence, status = L.extract_evidence_with_status("这里即使有微信也不算", "normal")
        self.assertEqual(evidence, "")
        self.assertEqual(status, "normal")


class TestJsonAndSchemaRetry(unittest.TestCase):
    def test_json_retry_success(self):
        """l3：第一次坏 JSON、第二次合法 JSON：attempts=2，保留 parse_error。"""
        client = L.LLMClient(backend="mock", max_attempts=3)
        with patch.object(client, "chat", side_effect=["not json", VALID_JSON]) as chat:
            result = client.moderate("有人发刷单返利广告")
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(result["attempts"], 2)
        self.assertIsNotNone(result["parse_error"])
        self.assertFalse(result["degraded"])
        self.assertEqual(result["label"], "ad")
        self.assertIn("刷单", result["evidence"])

    def test_schema_invalid_retries(self):
        """l4：非法 label、confidence 越界、evidence 非字符串、bool 都触发重试。"""
        invalid_objects = [
            {"label": "spam", "confidence": 0.5, "evidence": "x"},
            {"label": "ad", "confidence": 1.5, "evidence": "x"},
            {"label": "ad", "confidence": 0.5, "evidence": 123},
            {"label": "ad", "confidence": True, "evidence": "x"},
        ]
        for invalid in invalid_objects:
            with self.subTest(invalid=invalid):
                client = L.LLMClient(backend="mock", max_attempts=3)
                with patch.object(
                    client, "chat",
                    side_effect=[json.dumps(invalid), VALID_JSON],
                ) as chat:
                    result = client.moderate("有人发刷单返利广告")
                self.assertEqual(chat.call_count, 2)
                self.assertEqual(result["attempts"], 2)
                self.assertIsNotNone(result["parse_error"])
                self.assertFalse(result["degraded"])
                self.assertEqual(result["label"], "ad")

    def test_schema_exhaustion_is_degraded(self):
        """l4：各类 schema 错误重试耗尽后都必须是 normal fallback。"""
        invalid_objects = [
            {"label": "spam", "confidence": 0.5, "evidence": "x"},
            {"label": "ad", "confidence": 1.5, "evidence": "x"},
            {"label": "ad", "confidence": 0.5, "evidence": 123},
        ]
        for invalid in invalid_objects:
            with self.subTest(invalid=invalid):
                client = L.LLMClient(backend="mock", max_attempts=2)
                bad = json.dumps(invalid)
                with patch.object(client, "chat", side_effect=[bad, bad]) as chat:
                    result = client.moderate("原文内容")
                self.assertEqual(chat.call_count, 2)
                self.assertEqual(result["attempts"], 2)
                self.assertEqual(result["label"], "normal")
                self.assertEqual(result["confidence"], 0.0)
                self.assertEqual(result["evidence"], "")
                self.assertEqual(result["evidence_status"], "normal")
                self.assertTrue(result["degraded"])
                self.assertIsNotNone(result["parse_error"])

    def test_code_fence_is_accepted(self):
        """l5：合法的 JSON 包在 ```json 代码围栏中仍只调用一次 chat。"""
        client = L.LLMClient(backend="mock", max_attempts=3)
        fenced = "```json\n" + VALID_JSON + "\n```"
        with patch.object(client, "chat", side_effect=[fenced]) as chat:
            result = client.moderate("有人发刷单返利广告")
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(result["attempts"], 1)
        self.assertFalse(result["degraded"])
        self.assertEqual(result["label"], "ad")


class TestNetworkAndBackend(unittest.TestCase):
    def test_network_retry_and_fallback_metadata(self):
        """l6/l9-降级：网络重试 2 次后回退 mock，并保留精确网络次数。"""
        client = L.LLMClient(
            backend="deepseek", max_network_attempts=2,
            api_key="SECRET",
        )
        with patch(
            "llm_client._post_json", side_effect=TimeoutError("timeout")
        ) as post:
            result = client.moderate("有人发刷单返利广告")
        self.assertEqual(post.call_count, 2)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["network_attempts"], 2)
        self.assertEqual(result["mode"], "mock")
        self.assertTrue(result["degraded"])
        self.assertTrue(result["fallback_reason"].startswith("network_error"))
        self.assertNotIn("SECRET", json.dumps(result, ensure_ascii=False))

    def test_default_mock_profile(self):
        """l7：默认配置是 mock/offline-mock，不走网络且不产生降级。"""
        env_keys = ("LLM_BACKEND", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
        with patch.dict(os.environ, {}, clear=False):
            for key in env_keys:
                os.environ.pop(key, None)
            client = L.LLMClient()
            with patch(
                "llm_client._post_json",
                side_effect=AssertionError("default mock called network"),
            ) as post:
                result = client.moderate("普通聊天内容")
        self.assertEqual(client.backend, "mock")
        self.assertEqual(client.model, "offline-mock")
        self.assertEqual(client.max_network_attempts, 3)
        post.assert_not_called()
        self.assertEqual(result["mode"], "mock")
        self.assertFalse(result["degraded"])
        self.assertEqual(result["network_attempts"], 0)
        self.assertEqual(result["attempts"], 1)

    def test_unknown_backend_falls_back_to_mock(self):
        """l8：未知 backend 显式落到 mock，不联网并带 unknown_backend 原因。"""
        client = L.LLMClient(backend="nope")
        with patch(
            "llm_client._post_json",
            side_effect=AssertionError("unknown backend called network"),
        ) as post:
            result = client.moderate("普通聊天内容")
        self.assertEqual(client.backend, "mock")
        self.assertEqual(client.model, "offline-mock")
        post.assert_not_called()
        self.assertTrue(result["degraded"])
        self.assertIn("unknown_backend", result["fallback_reason"])
        self.assertEqual(result["mode"], "mock")
        self.assertEqual(result["network_attempts"], 0)

    def test_real_backend_success_metadata(self):
        """l9：真实后端返回正常 JSON 时 mode=online、degraded=False、network_attempts=1。"""
        client = L.LLMClient(
            backend="deepseek", max_network_attempts=2,
            api_key="SECRET",
        )
        payload = {"choices": [{"message": {"content": VALID_JSON}}]}
        with patch("llm_client._post_json", return_value=payload) as post:
            result = client.moderate("有人发刷单返利广告")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["network_attempts"], 1)
        self.assertEqual(result["mode"], "online")
        self.assertFalse(result["degraded"])
        self.assertIsNone(result["parse_error"])
        self.assertIsNone(result["fallback_reason"])
        self.assertNotIn("SECRET", json.dumps(result, ensure_ascii=False))

    def test_api_key_is_not_in_result(self):
        """l10：api_key='SECRET' 不应出现在成功或降级结果的 JSON 中。"""
        for failing in (False, True):
            with self.subTest(failing=failing):
                client = L.LLMClient(
                    backend="deepseek", max_network_attempts=2,
                    api_key="SECRET",
                )
                if failing:
                    patch_kwargs = {"side_effect": TimeoutError("timeout")}
                else:
                    patch_kwargs = {
                        "return_value": {
                            "choices": [{"message": {"content": VALID_JSON}}]
                        }
                    }
                with patch("llm_client._post_json", **patch_kwargs):
                    result = client.moderate("有人发刷单返利广告")
                self.assertNotIn("SECRET", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
