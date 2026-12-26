"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np

import evaluation


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交目标 +alpha*sum_ij W_ij||P_i-P_j||^2 对 P_i 的梯度
                # 方向是 +alpha*sum_j W_ij(P_i-P_j)，所以参数更新取负号。
                diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                if np.any(W[i] > 0):
                    self.P_[i] -= self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class ColdStartSocialMF:
    """SocialMF + 冷用户社交邻居/ItemKNN/Popularity 回退。

    热用户（训练交互数 >= cold_min）完全使用 SocialMF 分数；
    冷用户有社交邻居时按 W 行加权邻居的 SocialMF 分数并与回退分数混合，
    没有社交邻居时直接使用回退分数。
    """

    def __init__(
        self, k=16, epochs=40, lr=0.01, lam=0.05, alpha=0.6,
        seed=42, cold_min=3, cold_weight=0.5, itemknn_topk=30,
    ):
        if not 0.0 <= cold_weight <= 1.0:
            raise ValueError("cold_weight must be between 0 and 1")
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.cold_min, self.cold_weight = cold_min, cold_weight
        self.itemknn_topk = itemknn_topk

    def fit(self, R, W):
        self.W_ = np.asarray(W, dtype=float)
        self.socialmf_ = SocialMF(
            k=self.k, epochs=self.epochs, lr=self.lr,
            lam=self.lam, alpha=self.alpha, seed=self.seed,
        ).fit(R, self.W_)
        self.itemknn_ = ItemKNN(topk=self.itemknn_topk).fit(R)
        self.popularity_ = Popularity().fit(R)
        return self

    def score(self, R):
        # 先计算三个基础模型的分数；热用户行保持 SocialMF 原值。
        W = self.W_
        social_scores = self.socialmf_.score(R)
        itemknn_scores = self.itemknn_.score(R)
        popularity_scores = self.popularity_.score(R)
        out = social_scores.copy()
        n_users = R.shape[0]
        for i in range(n_users):
            if (R[i] > 0).sum() >= self.cold_min:
                continue

            # ItemKNN 全零行不是有效回退，改用 Popularity；0 交互用户也会落到这里。
            if np.any(itemknn_scores[i] != 0):
                fallback = itemknn_scores[i]
            else:
                fallback = popularity_scores[i]

            weights = np.asarray(W[i], dtype=float).copy()
            # 不把用户自己算进邻居（即使传入 W 的对角线非 0）。
            weights[i] = 0.0
            total_weight = float(weights.sum())
            if total_weight > 0:
                neighbor_score = (weights @ social_scores) / total_weight
                out[i] = (
                    self.cold_weight * neighbor_score
                    + (1.0 - self.cold_weight) * fallback
                )
            else:
                out[i] = fallback
        return out


def select_cold_weight(
    R_fit, R_val, W, candidates=(0.0, 0.25, 0.5, 0.75, 1.0), **kwargs
):
    """只用 R_fit/R_val 选择 cold_weight，不能接收测试集 Rte。

    主指标是 scorable 冷启动 P@10；并列时看 raw 冷启动 P@10，再并列取较小的
    beta。每个候选的完整 recommendation_metrics 都保留在 rows 中。
    """
    rows = []
    for beta in candidates:
        model = ColdStartSocialMF(cold_weight=beta, **kwargs).fit(R_fit, W)
        scores = model.score(R_fit)
        metrics = evaluation.recommendation_metrics(
            R_fit, R_val, scores, k=10
        )
        rows.append({"cold_weight": beta, "metrics": metrics})

    best = max(
        rows,
        key=lambda row: (
            row["metrics"]["cold_scorable_p_at_k"],
            row["metrics"]["cold_raw_p_at_k"],
            -row["cold_weight"],
        ),
    )
    return best["cold_weight"], rows


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))
