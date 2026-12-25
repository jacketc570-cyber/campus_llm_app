"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import Counter, defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def dedupe_texts(texts):
    """按完整原文去重，返回每条唯一文本的统计记录（按 text 升序）。

    多数标签规则：标签出现次数最多者；若次数并列，按标签字符串字典序最小者。
    该规则不依赖数据读取顺序，保证同一输入可复现。
    返回值中的 labels / label_counts / source_counts 是稳定的字符串格式，
    可直接用于 reports/label_audit.csv。
    """
    groups = defaultdict(list)
    for row in texts:
        groups[row["text"]].append(row)

    records = []
    for text in sorted(groups):
        rows = groups[text]
        label_counts = Counter(r["label"] for r in rows)
        labels = sorted(label_counts)
        # 并列时取字典序最小的标签（例如 abuse 与 ad 并列时取 abuse）
        majority_label = sorted(
            label_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )[0][0]
        source_counts = Counter(r.get("label_source", "") for r in rows)
        group_a_labels = {
            r["label"] for r in rows if r.get("label_source") == "groupA"
        }
        records.append({
            "text": text,
            "label": majority_label,
            "majority_label": majority_label,
            "row_count": len(rows),
            "conflict": int(len(labels) > 1),
            "labels": "|".join(labels),
            "label_counts": ";".join(
                f"{label}:{label_counts[label]}" for label in labels
            ),
            "source_counts": ";".join(
                f"{source}:{source_counts.get(source, 0)}"
                for source in ("groupA", "groupB")
            ),
            "groupA_rows": sum(
                1 for r in rows if r.get("label_source") == "groupA"
            ),
            "groupA_conflict": int(len(group_a_labels) > 1),
        })
    return records


def group_text_split(texts, test_ratio=0.25, seed=7):
    """按完整原文分组切分，返回 (train_idx, test_idx)。

    - 同一 text 的所有行只会进入 train 或 test 一侧；
    - 先对唯一文本排序，再按唯一文本组数计算 test_ratio，保证不受读取顺序影响；
    - 索引指向传入 texts 列表的原始行号，train_idx 与 test_idx 互斥且覆盖全部行。
    """
    if not 0 <= test_ratio <= 1:
        raise ValueError("test_ratio must be between 0 and 1")

    groups = defaultdict(list)
    for idx, row in enumerate(texts):
        groups[row["text"]].append(idx)

    group_texts = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(group_texts))
    cut = int(len(group_texts) * (1 - test_ratio))
    train_groups = {group_texts[i] for i in order[:cut]}
    test_groups = {group_texts[i] for i in order[cut:]}

    train_idx, test_idx = [], []
    for idx, row in enumerate(texts):
        if row["text"] in train_groups:
            train_idx.append(idx)
        else:
            test_idx.append(idx)
    return train_idx, test_idx


def build_text_matrix(texts):
    """词袋 + 二元特征, 返回 X, y, vocab。"""
    vocab = {w: i for i, w in enumerate(
        sorted({c for t in texts for c in t["text"]}))}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        for c in t["text"]:
            X[i, vocab[c]] += 1.0
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)