"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def kmeans(X, k, seed=42, iters=100):
    """标准 K-Means: 随机选点初始化 + 最近质心分配 + 质心更新。"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.full(len(X), -1, dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia


def kmeans_history(X, k, seed=42, iters=100):
    """与 kmeans 相同的迭代，同时记录每轮 inertia 和 silhouette。

    返回 (labels, C, inertia, history, converged)。history 的每一项形如
    {"iteration": t, "inertia": ..., "silhouette": ...}，记录在质心更新之后。
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.full(len(X), -1, dtype=int)
    history = []
    converged = False
    for iteration in range(1, iters + 1):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            converged = True
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
        inertia = ((X - C[labels]) ** 2).sum()
        history.append({
            "iteration": iteration,
            "inertia": float(inertia),
            "silhouette": float(silhouette(X, labels)),
        })
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, float(inertia), history, converged


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    results = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed)
        results.append((k, silhouette(X, labels), inertia))
    return results
