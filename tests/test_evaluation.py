# -*- coding: utf-8 -*-
"""C12 评估协议回归测试。

只测试 C11 的公共接口；不访问网络、不读取 data/、不依赖当前工作目录。
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import evaluation as E  # noqa: E402


class TestEvaluation(unittest.TestCase):
    def test_macro_f1_hand_computed_two_classes(self):
        """e1: 两类手算 Macro-F1 = (2/3 + 4/5) / 2。"""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        actual = E.macro_f1(y_true, y_pred, labels=(0, 1))
        expected = (2.0 / 3.0 + 4.0 / 5.0) / 2.0
        self.assertAlmostEqual(
            actual, expected, places=6,
            msg="e1 手算 Macro-F1 应为 0.733333（0 类 2/3，1 类 4/5）",
        )

    def test_macro_f1_counts_missing_classes(self):
        """e2: 固定四类时，缺失类别的 F1=0，仍计入 Macro-F1 平均。"""
        y_true = [0, 1]
        y_pred = [0, 1]
        self.assertAlmostEqual(
            E.macro_f1(y_true, y_pred), 0.5, places=6,
            msg="默认四类下标时，只有两类出现，Macro-F1 应为 0.5",
        )
        self.assertAlmostEqual(
            E.macro_f1(y_true, y_pred, labels=(0, 1, 2, 3)), 0.5, places=6,
            msg="显式固定四类时，缺失的 2/3 类 F1 也应计入平均",
        )

    def test_macro_f1_boundaries(self):
        """e3: 全对=1，全错=0，空输入=0。"""
        self.assertEqual(E.macro_f1([0, 1, 2, 3], [0, 1, 2, 3]), 1.0)
        self.assertEqual(E.macro_f1([0, 1, 2, 3], [3, 2, 1, 0]), 0.0)
        self.assertEqual(E.macro_f1([], []), 0.0)
        self.assertEqual(E.macro_f1([], [], labels=(0, 1, 2, 3)), 0.0)
        self.assertEqual(
            E.classification_metrics([], []),
            {"accuracy": 0.0, "macro_f1": 0.0},
        )

    def test_length_mismatch_raises_value_error(self):
        """e3: y_true 与 y_pred 长度不同必须抛 ValueError。"""
        with self.assertRaises(ValueError):
            E.macro_f1([0, 1], [0])
        with self.assertRaises(ValueError):
            E.classification_metrics([0, 1], [0])

    def test_classification_metrics_accuracy_and_macro_f1(self):
        """e4: accuracy=2/3；labels=(0,1) 时 Macro-F1=0.6667。"""
        result = E.classification_metrics(
            [0, 1, 1], [0, 1, 0], labels=(0, 1)
        )
        self.assertAlmostEqual(result["accuracy"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(result["macro_f1"], 2.0 / 3.0, places=6)

    def test_precision_and_recall_exclude_training_items(self):
        """e5: 训练集已交互的 item0 必须排除，否则结果会从 1 变成 0。"""
        R_train = np.array([[1, 0]], dtype=np.float32)
        R_test = np.array([[0, 1]], dtype=np.float32)
        S = np.array([[0.9, 0.8]], dtype=np.float32)

        self.assertAlmostEqual(
            E.precision_at_k(R_train, R_test, S, k=1), 1.0, places=6
        )
        self.assertAlmostEqual(
            E.recall_at_k(R_train, R_test, S, k=1), 1.0, places=6
        )

    def test_cold_start_raw_and_scorable_denominators(self):
        """e6: raw 分母 2 人、scorable 分母 1 人；u0001 不可评分。"""
        R_train = np.array(
            [[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=np.float32
        )
        R_test = np.array(
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        S = np.array(
            [[1.0, 0.9, 0.1, 0.0],
             [1.0, 0.9, 0.1, 0.0],
             [1.0, 0.9, 0.1, 0.2]],
            dtype=np.float32,
        )

        result = E.cold_start_metrics(R_train, R_test, S, k=1)
        self.assertEqual(result["raw_users"], 2)
        self.assertAlmostEqual(result["raw_p_at_k"], 0.5, places=6)
        self.assertEqual(result["scorable_users"], 1)
        self.assertAlmostEqual(result["scorable_p_at_k"], 1.0, places=6)
        self.assertEqual(result["unscorable_user_ids"], ["u0001"])

    def test_recommendation_metrics_contains_raw_and_scorable_fields(self):
        """e7: 统一入口同时返回 P@1=2/3、R@1=1.0 与冷启动双口径。"""
        R_train = np.array(
            [[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=np.float32
        )
        R_test = np.array(
            [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        S = np.array(
            [[1.0, 0.9, 0.1, 0.0],
             [1.0, 0.9, 0.1, 0.0],
             [1.0, 0.9, 0.1, 0.2]],
            dtype=np.float32,
        )

        result = E.recommendation_metrics(R_train, R_test, S, k=1)
        for field in (
            "p_at_k", "r_at_k",
            "cold_raw_p_at_k", "cold_raw_users",
            "cold_scorable_p_at_k", "cold_scorable_users",
            "cold_unscorable_user_ids",
        ):
            self.assertIn(field, result, f"推荐统一入口缺少字段 {field!r}")
        self.assertAlmostEqual(result["p_at_k"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(result["r_at_k"], 1.0, places=6)
        self.assertEqual(result["cold_raw_users"], 2)
        self.assertAlmostEqual(result["cold_raw_p_at_k"], 0.5, places=6)
        self.assertEqual(result["cold_scorable_users"], 1)
        self.assertAlmostEqual(result["cold_scorable_p_at_k"], 1.0, places=6)
        self.assertEqual(result["cold_unscorable_user_ids"], ["u0001"])

    def test_macro_f1_string_labels_use_fixed_four_classes(self):
        """分类标签为字符串时，默认仍按 abuse/ad/normal/privacy 四类平均。"""
        self.assertAlmostEqual(
            E.macro_f1(["abuse", "ad"], ["abuse", "ad"]), 0.5, places=6
        )
        all_labels = ["abuse", "ad", "normal", "privacy"]
        self.assertAlmostEqual(
            E.macro_f1(all_labels, all_labels), 1.0, places=6
        )

    def test_metric_functions_reject_nonpositive_k(self):
        """k<=0 时 P@K、R@K 与冷启动指标应拒绝执行。"""
        R_train = np.array([[1, 0]], dtype=np.float32)
        R_test = np.array([[0, 1]], dtype=np.float32)
        S = np.array([[0.9, 0.8]], dtype=np.float32)

        for func in (E.precision_at_k, E.recall_at_k, E.cold_start_metrics):
            with self.assertRaises(ValueError, msg=f"{func.__name__} 应校验 k"):
                func(R_train, R_test, S, k=0)


if __name__ == "__main__":
    unittest.main()
