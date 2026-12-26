# -*- coding: utf-8 -*-
"""C12 分组切分回归测试。

测试 D.group_text_split 与 E.group_stratified_split 的无泄漏、覆盖、可复现与
分组不足错误；不读取 data/，不修改业务代码。
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import evaluation as E  # noqa: E402


def make_texts(class_groups):
    """class_groups: {label: [(text, row_count), ...]} -> texts rows."""
    rows = []
    for label, groups in class_groups.items():
        for text, count in groups:
            rows.extend(
                {"text": text, "label": label, "label_source": "groupA"}
                for _ in range(count)
            )
    return rows


class TestDataSplit(unittest.TestCase):
    def test_group_text_split_no_leakage_and_exact_coverage(self):
        """d1: 同一 text 只能在一侧；训练/测试索引互斥且覆盖所有行。"""
        texts = make_texts({
            "normal": [
                ("text-a", 2), ("text-b", 2), ("text-c", 2), ("text-d", 2),
            ]
        })
        train_idx, test_idx = D.group_text_split(texts, test_ratio=0.25, seed=7)

        self.assertEqual(set(train_idx) & set(test_idx), set())
        self.assertEqual(set(train_idx) | set(test_idx), set(range(len(texts))))
        train_texts = {texts[i]["text"] for i in train_idx}
        test_texts = {texts[i]["text"] for i in test_idx}
        self.assertEqual(train_texts & test_texts, set())
        for text in train_texts | test_texts:
            sides = {
                "train" if texts[i]["text"] == text and i in set(train_idx) else
                "test" if texts[i]["text"] == text and i in set(test_idx) else
                "none"
                for i in range(len(texts))
            }
            sides.discard("none")
            self.assertEqual(
                sides, {"train"} if text in train_texts else {"test"},
                f"同一原文 {text!r} 不应跨 train/test",
            )

    def test_group_text_split_uses_group_count_and_is_reproducible(self):
        """d1: test_ratio 按唯一文本组数计算；同一 seed 结果一致。"""
        texts = make_texts({
            "normal": [
                ("text-a", 2), ("text-b", 2), ("text-c", 2), ("text-d", 2),
            ]
        })
        train1, test1 = D.group_text_split(texts, test_ratio=0.25, seed=7)
        train2, test2 = D.group_text_split(texts, test_ratio=0.25, seed=7)

        self.assertEqual(
            len({texts[i]["text"] for i in test1}), 1,
            "4 个唯一文本组按 25% 应得到 1 个测试组",
        )
        self.assertEqual(
            len({texts[i]["text"] for i in train1}), 3,
            "4 个唯一文本组按 25% 应得到 3 个训练组",
        )
        self.assertEqual(train1, train2)
        self.assertEqual(test1, test2)

    def _stratified_texts(self):
        return make_texts({
            "normal": [
                ("normal-a", 2), ("normal-b", 2),
                ("normal-c", 2), ("normal-d", 2),
            ],
            "ad": [
                ("ad-a", 2), ("ad-b", 2), ("ad-c", 2), ("ad-d", 2),
            ],
        })

    def test_group_stratified_split_no_leakage_and_coverage(self):
        """d2: 同一 text 不跨 train/val/test；三侧互斥且覆盖所有行。"""
        texts = self._stratified_texts()
        train_idx, val_idx, test_idx = E.group_stratified_split(
            texts, ratios=(0.6, 0.2, 0.2), seed=42
        )
        splits = [set(train_idx), set(val_idx), set(test_idx)]
        self.assertEqual(set().union(*splits), set(range(len(texts))))
        self.assertEqual(sum(len(s) for s in splits), len(texts))
        self.assertEqual(splits[0] & splits[1], set())
        self.assertEqual(splits[0] & splits[2], set())
        self.assertEqual(splits[1] & splits[2], set())

        text_sets = [set(), set(), set()]
        for i in range(len(texts)):
            for split_id, split in enumerate(splits):
                if i in split:
                    text_sets[split_id].add(texts[i]["text"])
        self.assertEqual(text_sets[0] & text_sets[1], set())
        self.assertEqual(text_sets[0] & text_sets[2], set())
        self.assertEqual(text_sets[1] & text_sets[2], set())

    def test_group_stratified_split_represents_each_class(self):
        """d2: 每个类别在 train/val/test 三侧都至少有一个代表组。"""
        texts = self._stratified_texts()
        train_idx, val_idx, test_idx = E.group_stratified_split(
            texts, ratios=(0.6, 0.2, 0.2), seed=42
        )
        for name, indices in (
            ("train", train_idx), ("val", val_idx), ("test", test_idx)
        ):
            labels = {texts[i]["label"] for i in indices}
            for expected_label in ("normal", "ad"):
                self.assertIn(
                    expected_label, labels,
                    f"{name} 缺少类别 {expected_label} 的代表组",
                )

    def test_group_stratified_split_is_reproducible(self):
        """d2: 相同 seed 的分层分组切分结果一致。"""
        texts = self._stratified_texts()
        first = E.group_stratified_split(
            texts, ratios=(0.6, 0.2, 0.2), seed=42
        )
        second = E.group_stratified_split(
            texts, ratios=(0.6, 0.2, 0.2), seed=42
        )
        self.assertEqual(first, second)

    def test_group_stratified_split_requires_three_groups_per_class(self):
        """d2: 某类只有 2 个唯一文本组时必须抛 ValueError。"""
        texts = make_texts({
            "normal": [("normal-a", 2), ("normal-b", 2)],
            "ad": [("ad-a", 2), ("ad-b", 2), ("ad-c", 2)],
        })
        with self.assertRaises(ValueError):
            E.group_stratified_split(
                texts, ratios=(0.6, 0.2, 0.2), seed=42
            )


if __name__ == "__main__":
    unittest.main()
