# -*- coding: utf-8 -*-
"""C19：SocialMF 社交正则方向与可复现性测试。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import recommend as RC  # noqa: E402


def social_loss(P, W, alpha):
    diff = P[:, None, :] - P[None, :, :]
    return float(alpha * np.sum(W[:, :, None] * diff ** 2))


class FakeColdStart:
    """C22：用分数矩阵的首元素携带 beta，避免让真实模型证明并列规则。"""

    def __init__(self, cold_weight=0.0, **kwargs):
        self.beta = float(cold_weight)
        self.kwargs = kwargs

    def fit(self, R, W):
        return self

    def score(self, R):
        return np.full(R.shape, self.beta, dtype=float)


class TestSocialMFRegularization(unittest.TestCase):
    def test_social_regularizer_decreases_on_small_graph(self):
        R = np.zeros((3, 2))
        W = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.5],
                [0.0, 0.5, 0.0],
            ]
        )
        before = RC.SocialMF(
            k=2, epochs=0, lr=0.05, lam=0.0, alpha=0.5, seed=11
        ).fit(R, W)
        after = RC.SocialMF(
            k=2, epochs=3, lr=0.05, lam=0.0, alpha=0.5, seed=11
        ).fit(R, W)
        self.assertLess(
            social_loss(after.P_, W, alpha=0.5),
            social_loss(before.P_, W, alpha=0.5),
        )

    def test_same_seed_is_reproducible(self):
        R = np.array(
            [
                [1, 0, 1],
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
            ],
            dtype=float,
        )
        W = np.array(
            [
                [0.0, 0.8, 0.0, 0.3],
                [0.8, 0.0, 0.5, 0.0],
                [0.0, 0.5, 0.0, 0.2],
                [0.3, 0.0, 0.2, 0.0],
            ]
        )
        a = RC.SocialMF(k=3, epochs=5, seed=7).fit(R, W)
        b = RC.SocialMF(k=3, epochs=5, seed=7).fit(R, W)
        np.testing.assert_allclose(a.P_, b.P_)
        np.testing.assert_allclose(a.Q_, b.Q_)
        np.testing.assert_allclose(a.score(R), b.score(R))

    def test_zero_neighbor_user_has_finite_predictions(self):
        R = np.array([[1, 0], [0, 1]], dtype=float)
        W = np.zeros((2, 2))
        model = RC.SocialMF(k=2, epochs=2, seed=3).fit(R, W)
        self.assertTrue(np.isfinite(model.P_).all())
        self.assertTrue(np.isfinite(model.score(R)).all())


class TestColdStartSocialMF(unittest.TestCase):
    R = np.array(
        [
            [1, 1, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )
    W = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    def _model(self, W):
        return RC.ColdStartSocialMF(
            k=2, epochs=2, seed=3, cold_weight=0.5
        ).fit(self.R, W)

    def test_precision_and_recall_exclude_training_items(self):
        """r1：训练集已交互 item0 排除后，P@1 与 R@1 都为 1。"""
        R_train = np.array([[1, 0]], dtype=float)
        R_test = np.array([[0, 1]], dtype=float)
        S = np.array([[0.9, 0.8]], dtype=float)
        self.assertAlmostEqual(RC.precision_at_k(R_train, R_test, S, k=1), 1.0)
        self.assertAlmostEqual(RC.recall_at_k(R_train, R_test, S, k=1), 1.0)

    def test_hot_user_keeps_socialmf_score(self):
        """r2：训练交互数 >= cold_min 的用户必须保持 SocialMF 原分数。"""
        model = self._model(self.W)
        scores = model.score(self.R)
        social = model.socialmf_.score(self.R)
        self.assertTrue(np.allclose(scores[0], social[0]))

    def test_cold_user_with_neighbor_uses_weighted_mix(self):
        """r3：冷用户有 Neighbor 时按 0.5 混合 SocialMF 邻居分数与回退。"""
        model = self._model(self.W)
        scores = model.score(self.R)
        social = model.socialmf_.score(self.R)
        itemknn = model.itemknn_.score(self.R)
        popularity = model.popularity_.score(self.R)
        fallback = itemknn[1] if np.any(itemknn[1] != 0) else popularity[1]
        neighbor = (self.W[1] @ social) / self.W[1].sum()
        expected = 0.5 * neighbor + 0.5 * fallback
        np.testing.assert_allclose(scores[1], expected)

    def test_no_neighbor_falls_back_to_itemknn_or_popularity(self):
        """r4：无邻居时先 ItemKNN，ItemKNN 全零时用 Popularity；0 交互也有限。"""
        W_zero = np.zeros_like(self.W)
        model = self._model(W_zero)
        scores = model.score(self.R)
        itemknn = model.itemknn_.score(self.R)
        popularity = model.popularity_.score(self.R)

        self.assertTrue(np.any(itemknn[1] != 0), "测试前置：用户 1 的 ItemKNN 行应有效")
        np.testing.assert_allclose(scores[1], itemknn[1])
        np.testing.assert_allclose(scores[2], popularity[2])
        self.assertTrue(np.isfinite(scores).all())

    def test_same_seed_is_reproducible(self):
        """r6：相同 seed/参数的 ColdStartSocialMF 输出一致。"""
        a = self._model(self.W).score(self.R)
        b = self._model(self.W).score(self.R)
        np.testing.assert_allclose(a, b)


class TestColdWeightSelection(unittest.TestCase):
    R = np.zeros((1, 1), dtype=float)
    W = np.zeros((1, 1), dtype=float)
    METRIC_KEYS = {
        "k",
        "p_at_k",
        "r_at_k",
        "cold_raw_p_at_k",
        "cold_raw_users",
        "cold_scorable_p_at_k",
        "cold_scorable_users",
        "cold_unscorable_user_ids",
    }

    def _fake_metrics(self, R_train, R_test, S, k=10, min_inter=3):
        beta = round(float(S[0, 0]), 2)
        if beta == 0.0:
            scorable, raw = 0.1, 0.1
        elif beta in (0.5, 1.0):
            scorable, raw = 0.3, 0.2
        else:
            scorable, raw = 0.0, 0.0
        return {
            "k": int(k),
            "p_at_k": 0.0,
            "r_at_k": 0.0,
            "cold_raw_p_at_k": raw,
            "cold_raw_users": 2,
            "cold_scorable_p_at_k": scorable,
            "cold_scorable_users": 2,
            "cold_unscorable_user_ids": [],
        }

    def test_select_cold_weight_tie_break_with_mock(self):
        """r5：scorable 并列、raw 并列时取较小 beta；rows 保留完整 metrics。"""
        with patch.object(RC, "ColdStartSocialMF", FakeColdStart), \
                patch.object(
                    RC.evaluation, "recommendation_metrics",
                    side_effect=self._fake_metrics,
                ):
            best_beta, rows = RC.select_cold_weight(
                self.R, self.R, self.W, candidates=(0.0, 0.5, 1.0)
            )
        self.assertEqual(best_beta, 0.5)
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["cold_weight"] for row in rows], [0.0, 0.5, 1.0])
        for row in rows:
            self.assertIn("metrics", row)
            self.assertTrue(self.METRIC_KEYS.issubset(row["metrics"].keys()))
        self.assertEqual(rows[1]["metrics"]["cold_scorable_p_at_k"], 0.3)
        self.assertEqual(rows[1]["metrics"]["cold_raw_p_at_k"], 0.2)

    def test_select_cold_weight_prefers_raw_then_low_beta(self):
        """r5：scorable 全并列时先比 raw，raw 仍并列再取较小 beta。"""
        def fake_metrics(R_train, R_test, S, k=10, min_inter=3):
            beta = round(float(S[0, 0]), 2)
            raw = {0.0: 0.1, 0.25: 0.2, 0.5: 0.4, 0.75: 0.4, 1.0: 0.2}[beta]
            return {
                "k": int(k),
                "p_at_k": 0.0,
                "r_at_k": 0.0,
                "cold_raw_p_at_k": raw,
                "cold_raw_users": 2,
                "cold_scorable_p_at_k": 0.3,
                "cold_scorable_users": 2,
                "cold_unscorable_user_ids": [],
            }

        with patch.object(RC, "ColdStartSocialMF", FakeColdStart), \
                patch.object(
                    RC.evaluation, "recommendation_metrics",
                    side_effect=fake_metrics,
                ):
            best_beta, rows = RC.select_cold_weight(
                self.R, self.R, self.W,
                candidates=(0.0, 0.25, 0.5, 0.75, 1.0),
            )
        self.assertEqual(best_beta, 0.5)
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertTrue(self.METRIC_KEYS.issubset(row["metrics"].keys()))


if __name__ == "__main__":
    unittest.main()
