# -*- coding: utf-8 -*-
"""C10 标注冲突审计：按完整原文去重，同时输出 all 与 groupA-clean 口径。

用法（团队仓库根目录）:
    python scripts/audit_labels.py

产物:
    reports/label_audit.csv（UTF-8 with BOM；一行一个唯一文本）
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402

CSV_FIELDS = [
    "text",
    "row_count",
    "labels",
    "label_counts",
    "source_counts",
    "conflict",
    "majority_label",
    "groupA_rows",
    "groupA_conflict",
]


def summarize(records, label):
    rows = sum(r["row_count"] for r in records)
    conflicts = [r for r in records if r["conflict"]]
    conflict_rows = sum(r["row_count"] for r in conflicts)
    print(
        f"{label}: rows={rows} unique_texts={len(records)} "
        f"conflict_texts={len(conflicts)} conflict_rows={conflict_rows}"
    )
    return {
        "rows": rows,
        "unique_texts": len(records),
        "conflict_texts": len(conflicts),
        "conflict_rows": conflict_rows,
    }


def main():
    texts = D.load_all(str(ROOT / "data"))["texts"]

    all_records = D.dedupe_texts(texts)
    group_a_texts = [
        row for row in texts if row.get("label_source") == "groupA"
    ]
    group_a_records = D.dedupe_texts(group_a_texts)

    summarize(all_records, "all")
    summarize(group_a_records, "groupA")

    sorted_records = sorted(
        all_records,
        key=lambda r: (-r["conflict"], -r["row_count"], r["text"]),
    )
    out_path = ROOT / "reports" / "label_audit.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in sorted_records:
            writer.writerow({field: record[field] for field in CSV_FIELDS})
    print("written:", out_path)

    train_idx, test_idx = D.group_text_split(texts, test_ratio=0.25, seed=7)
    train_texts = {texts[i]["text"] for i in train_idx}
    test_texts = {texts[i]["text"] for i in test_idx}
    union = set(train_idx) | set(test_idx)
    all_rows = set(range(len(texts)))
    no_overlap = not (train_texts & test_texts)
    exact_cover = union == all_rows and not (set(train_idx) & set(test_idx))
    print(
        f"group_split: train_rows={len(train_idx)} test_rows={len(test_idx)} "
        f"train_texts={len(train_texts)} test_texts={len(test_texts)}"
    )
    print("leakage_check:", "PASS" if no_overlap else "FAIL")
    print("coverage_check:", "PASS" if exact_cover else "FAIL")
    return 0 if no_overlap and exact_cover else 1


if __name__ == "__main__":
    raise SystemExit(main())
