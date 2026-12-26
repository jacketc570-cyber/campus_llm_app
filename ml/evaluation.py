"""C11 统一评估协议。

本模块是后续实验的统一指标入口:
- 分类: 固定四类顺序的 Macro-F1;
- 推荐: P@K / R@K 排除训练集已交互物品;
- 冷启动: 原始冷用户 (raw) 与有测试交互的可评分冷用户 (scorable);
- 监督数据: 按原文分组的 train/val/test 切分，避免同一文本跨集合泄漏。
"""
from collections import Counter, defaultdict

import numpy as np


# 固定类别顺序，所有 Macro-F1 都按这个顺序计算，避免 set 遍历顺序影响。
CLASS_ORDER = ("abuse", "ad", "normal", "privacy")
CLASS_IDS = tuple(range(len(CLASS_ORDER)))


def _as_int_array(values):
    return np.asarray(values).ravel()


def _resolve_labels(y_true, y_pred, labels):
    if labels is not None:
        return labels
    combined = np.concatenate([y_true, y_pred])
    if combined.size == 0:
        return CLASS_IDS
    return CLASS_ORDER if combined.dtype.kind in {"U", "S", "O"} else CLASS_IDS


def macro_f1(y_true, y_pred, labels=None):
    """按固定类别顺序计算 Macro-F1。

    对每个类别计算 F1；没有预测/没有真实样本时该类 F1=0，仍计入平均。
    """
    y_true = _as_int_array(y_true)
    y_pred = _as_int_array(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    labels = _resolve_labels(y_true, y_pred, labels)
    if len(labels) == 0:
        return 0.0
    f1s = []
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2.0 * tp / denom)
    return float(np.mean(f1s))


def classification_metrics(y_true, y_pred, labels=None):
    """返回 accuracy 与固定类别顺序的 macro_f1。"""
    y_true = _as_int_array(y_true)
    y_pred = _as_int_array(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    accuracy = float(np.mean(y_true == y_pred))
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1(y_true, y_pred, labels=labels),
    }


def precision_at_k(R_train, R_test, S, k=10):
    """P@K：候选必须排除训练集已交互物品。"""
    if k <= 0:
        raise ValueError("k must be positive")
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    """R@K：分母为测试集全部交互数，候选同样排除训练集。"""
    if k <= 0:
        raise ValueError("k must be positive")
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def _cold_p_at_k(R_train, R_test, S, users, k):
    if len(users) == 0:
        return 0.0
    hit = 0.0
    for i in users:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(users) * k))


def cold_start_metrics(R_train, R_test, S, k=10, min_inter=3):
    """同时计算 raw 与 scorable 两种冷启动口径。

    raw: 训练交互数 < min_inter 的所有冷用户，分母包含没有测试交互的人;
    scorable: 冷用户中测试交互数 > 0 的人，剔除不可评分用户。
    """
    if k <= 0:
        raise ValueError("k must be positive")
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    scorable = np.array([i for i in cold if R_test[i].sum() > 0], dtype=int)
    unscorable = [int(i) for i in cold if R_test[i].sum() == 0]
    return {
        "k": int(k),
        "min_inter": int(min_inter),
        "raw_users": int(len(cold)),
        "raw_p_at_k": _cold_p_at_k(R_train, R_test, S, cold, k),
        "unscorable_users": unscorable,
        "unscorable_user_ids": [f"u{i + 1:04d}" for i in unscorable],
        "scorable_users": int(len(scorable)),
        "scorable_p_at_k": _cold_p_at_k(R_train, R_test, S, scorable, k),
    }


def recommendation_metrics(R_train, R_test, S, k=10, min_inter=3):
    """推荐实验的统一指标入口。"""
    cold = cold_start_metrics(R_train, R_test, S, k=k, min_inter=min_inter)
    return {
        "k": int(k),
        "p_at_k": precision_at_k(R_train, R_test, S, k=k),
        "r_at_k": recall_at_k(R_train, R_test, S, k=k),
        "cold_raw_p_at_k": cold["raw_p_at_k"],
        "cold_raw_users": cold["raw_users"],
        "cold_scorable_p_at_k": cold["scorable_p_at_k"],
        "cold_scorable_users": cold["scorable_users"],
        "cold_unscorable_user_ids": cold["unscorable_user_ids"],
    }


def clean_groupA_texts(texts):
    """返回 label_source=groupA 的干净标注行。"""
    return [row for row in texts if row.get("label_source") == "groupA"]


def group_stratified_split(texts, ratios=(0.6, 0.2, 0.2), seed=42):
    """按原文分组、按多数标签分层的 train/val/test 切分。

    返回 (train_idx, val_idx, test_idx)，索引指向原始 texts 列表。
    同一个完整 text 的所有行只会进入一个集合；每个类别内按组大小做近似行数分层。
    每个类别至少需要 3 个唯一文本组；不足时抛出 ValueError。
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios):
        raise ValueError("ratios must be three non-negative numbers")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")

    groups = defaultdict(list)
    for idx, row in enumerate(texts):
        groups[row["text"]].append(idx)

    by_label = defaultdict(list)
    for text, indices in groups.items():
        counts = Counter(texts[i]["label"] for i in indices)
        label = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_label[label].append((len(indices), text))

    rng = np.random.default_rng(seed)
    train_groups, val_groups, test_groups = set(), set(), set()
    for label in sorted(by_label):
        # 先打乱并列大小的组，再按组大小降序，用最大缺口的贪心分配近似行比例。
        class_groups = list(by_label[label])
        rng.shuffle(class_groups)
        class_groups.sort(key=lambda item: -item[0])
        n = len(class_groups)
        total_rows = sum(size for size, _ in class_groups)
        if n < 3:
            raise ValueError(
                f"class {label!r} has only {n} unique text groups; need at least 3"
            )
        targets = [total_rows * ratio for ratio in ratios]
        assigned = [0, 0, 0]
        groups_by_split = [[], [], []]
        for size, text in class_groups:
            split = max(range(3), key=lambda j: targets[j] - assigned[j])
            groups_by_split[split].append((size, text))
            assigned[split] += size

        # 保证每个类别在三个集合中至少各有一个组。
        for split in (1, 2):
            if not groups_by_split[split]:
                donor = max(
                    (0, 1, 2),
                    key=lambda j: len(groups_by_split[j])
                    if j != split else -1,
                )
                moved = groups_by_split[donor].pop()
                groups_by_split[split].append(moved)
        if not groups_by_split[0]:
            donor = max((1, 2), key=lambda j: len(groups_by_split[j]))
            groups_by_split[0].append(groups_by_split[donor].pop())
        train_groups.update(text for _, text in groups_by_split[0])
        val_groups.update(text for _, text in groups_by_split[1])
        test_groups.update(text for _, text in groups_by_split[2])

    train_idx, val_idx, test_idx = [], [], []
    for idx, row in enumerate(texts):
        if row["text"] in train_groups:
            train_idx.append(idx)
        elif row["text"] in val_groups:
            val_idx.append(idx)
        else:
            test_idx.append(idx)
    return train_idx, val_idx, test_idx
