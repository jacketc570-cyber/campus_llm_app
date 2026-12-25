# -*- coding: utf-8 -*-
"""C04 基线冒烟测试。

约定：
- 只使用标准库 unittest 与项目已有依赖 numpy；
- 只用 mock LLM 后端，不访问网络、不读取真实 API key；
- 只读 data/，不写文件，不依赖当前工作目录，不依赖测试执行顺序。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402


class TestSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load_all(str(ROOT / "data"))
        cls.n_users = len(cls.data["users"])
        cls.n_items = len(cls.data["items"])
        cls.R = D.build_matrix(cls.data["inter"], cls.n_users, cls.n_items)

        # 由 social.csv 构建用户社交矩阵 W，两条方向都写入，保证无向性
        cls.W = np.zeros((cls.n_users, cls.n_users), dtype=np.float32)
        for a, b, weight in D.social_edges(cls.data["social"], cls.n_users):
            cls.W[a, b] = cls.W[b, a] = weight

    def test_load_all_returns_six_tables_with_expected_counts(self):
        """六个 CSV 都能加载，键齐全，且基线行数符合数据字典。"""
        expected = {
            "users": 320,
            "items": 60,
            "social": 971,
            "inter": 5290,
            "texts": 900,
            "context": 5290,
        }
        self.assertEqual(
            set(self.data.keys()),
            set(expected.keys()),
            f"load_all 的键应为 {sorted(expected)}，实际为 {sorted(self.data)}",
        )
        for key, expected_count in expected.items():
            with self.subTest(table=key):
                self.assertEqual(
                    len(self.data[key]),
                    expected_count,
                    f"{key} 应有 {expected_count} 行，实际 {len(self.data[key])} 行",
                )

    def test_build_matrix_shape_and_binary_values(self):
        """R 应为 320×60 的用户-内容 0/1 隐式反馈矩阵。"""
        self.assertEqual(
            self.R.shape,
            (320, 60),
            f"R 形状应为 (320, 60)，实际为 {self.R.shape}",
        )
        values = set(np.unique(self.R).tolist())
        self.assertTrue(
            values <= {0.0, 1.0},
            f"R 中的元素只能是 0 或 1，实际出现了 {sorted(values)}",
        )

    def test_social_matrix_is_symmetric(self):
        """由 social_edges 构建的 W 应为 320×320，且与转置相等。"""
        self.assertEqual(
            self.W.shape,
            (320, 320),
            f"W 形状应为 (320, 320)，实际为 {self.W.shape}",
        )
        mismatch = int(np.count_nonzero(self.W != self.W.T))
        self.assertTrue(
            mismatch == 0,
            f"W 应为无向对称矩阵，但有 {mismatch} 个元素与转置不相等",
        )

    def test_itemknn_fit_and_score(self):
        """ItemKNN(topk=30) 应能 fit 并输出 320×60 的有限分数。"""
        model = RC.ItemKNN(topk=30)
        model.fit(self.R)
        scores = model.score(self.R)
        self.assertEqual(
            scores.shape,
            (320, 60),
            f"ItemKNN.score 形状应为 (320, 60)，实际为 {scores.shape}",
        )
        self.assertTrue(
            np.isfinite(scores).all(),
            "ItemKNN.score 中出现了 NaN 或 Inf",
        )

    def test_mock_moderation_returns_required_fields(self):
        """mock 审核应返回 label/confidence/evidence，且字段取值合法。"""
        client = llm_client.LLMClient(backend="mock")
        result = client.moderate("今晚七点图书馆自习，有人一起吗")

        self.assertIsInstance(result, dict, f"审核结果应为 dict，实际为 {type(result)}")
        for field in ("label", "confidence", "evidence"):
            self.assertIn(field, result, f"审核结果缺少字段 {field!r}")

        self.assertIn(
            result["label"],
            {"normal", "ad", "abuse", "privacy"},
            f"label 应为四类之一，实际为 {result['label']!r}",
        )
        self.assertIsInstance(
            result["confidence"],
            (int, float),
            f"confidence 应为数值，实际为 {type(result['confidence'])}",
        )
        self.assertGreaterEqual(result["confidence"], 0, "confidence 应大于等于 0")
        self.assertLessEqual(result["confidence"], 1, "confidence 应小于等于 1")
        self.assertIsInstance(
            result["evidence"],
            str,
            f"evidence 应为字符串，实际为 {type(result['evidence'])}",
        )


if __name__ == "__main__":
    unittest.main()
