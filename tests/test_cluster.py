# -*- coding: utf-8 -*-
"""C06 K-Means 初始标签与 choose_k 重复拟合的回归测试。"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import cluster  # noqa: E402


class TestCluster(unittest.TestCase):
    def test_k1_centroid_and_inertia_match_mean(self):
        """k=1 时质心应为样本均值，inertia 应按最终均值计算。"""
        X = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [5.0, 5.0]],
            dtype=np.float64,
        )
        labels, centers, inertia = cluster.kmeans(X, 1, seed=0)

        self.assertTrue(np.all(labels == 0), "k=1 时所有标签都应为 0")
        expected_center = X.mean(axis=0)
        np.testing.assert_allclose(
            centers[0], expected_center, rtol=0, atol=1e-12,
            err_msg="k=1 时质心应等于 X 的均值",
        )
        expected_inertia = ((X - expected_center) ** 2).sum()
        np.testing.assert_allclose(
            inertia, expected_inertia, rtol=0, atol=1e-12,
            err_msg="k=1 时 inertia 应按最终均值计算",
        )

    def test_same_seed_is_reproducible(self):
        """同一 X、k、seed 重复调用应得到相同的 labels/C/inertia。"""
        X = np.array(
            [[0.0, 0.0], [0.2, 0.4], [1.0, 1.0], [5.0, 5.0],
             [5.2, 4.8], [8.0, 9.0]],
            dtype=np.float64,
        )
        r1 = cluster.kmeans(X, 3, seed=17)
        r2 = cluster.kmeans(X, 3, seed=17)

        np.testing.assert_array_equal(
            r1[0], r2[0], err_msg="同一 seed 的 labels 应一致"
        )
        np.testing.assert_allclose(
            r1[1], r2[1], err_msg="同一 seed 的质心应一致"
        )
        np.testing.assert_allclose(
            r1[2], r2[2], err_msg="同一 seed 的 inertia 应一致"
        )

    def test_labels_in_range_and_values_finite(self):
        """labels 应在 [0, k)，质心与 inertia 不能是 NaN/Inf。"""
        X = np.array(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
             [5.0, 5.0], [5.0, 6.0]],
            dtype=np.float64,
        )
        for k in (2, 3):
            with self.subTest(k=k):
                labels, centers, inertia = cluster.kmeans(X, k, seed=5)
                self.assertTrue(
                    np.all((labels >= 0) & (labels < k)),
                    f"labels 应在 [0, {k})，实际为 {labels}",
                )
                self.assertEqual(centers.shape, (k, X.shape[1]))
                self.assertTrue(np.isfinite(centers).all(), "质心出现 NaN/Inf")
                self.assertTrue(np.isfinite(inertia), "inertia 出现 NaN/Inf")

    def test_choose_k_fits_once_per_k(self):
        """choose_k 对每个候选 k 只调用一次 kmeans，且返回三元组。"""
        X = np.array(
            [[0.0, 0.0], [0.5, 0.5], [1.5, 0.5], [5.0, 5.0], [5.5, 5.5]],
            dtype=np.float64,
        )
        with mock.patch.object(cluster, "kmeans", wraps=cluster.kmeans) as patched:
            results = cluster.choose_k(X, ks=(2, 3))

        self.assertEqual(
            patched.call_count, 2,
            f"每个 k 应只拟合一次，实际 kmeans 调用 {patched.call_count} 次",
        )
        self.assertEqual(len(results), 2, "应返回两个候选结果")
        self.assertEqual([k for k, _, _ in results], [2, 3])
        for k, silhouette, inertia in results:
            self.assertIsInstance(k, int)
            self.assertTrue(np.isfinite(silhouette), f"k={k} 的 silhouette 不是有限值")
            self.assertTrue(np.isfinite(inertia), f"k={k} 的 inertia 不是有限值")

    def test_duplicate_points_do_not_crash_or_produce_nan(self):
        """重复点可能造成空簇时，k<=样本数也不能抛异常或产生 NaN。"""
        X = np.array(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
            dtype=np.float64,
        )
        labels, centers, inertia = cluster.kmeans(X, 3, seed=0)

        self.assertTrue(np.all((labels >= 0) & (labels < 3)))
        self.assertTrue(np.isfinite(centers).all(), "空簇边界下质心出现 NaN/Inf")
        self.assertTrue(np.isfinite(inertia), "空簇边界下 inertia 出现 NaN/Inf")


if __name__ == "__main__":
    unittest.main()
