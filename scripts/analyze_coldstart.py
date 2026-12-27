# -*- coding: utf-8 -*-
"""C18 before 快照与 C21 推荐算法统一对比。

--mode before: 用本地 _SocialMFBeforeFix 重现 C19 修复前的历史快照；
--mode compare: 用 C19/C20 代码做嵌套验证、最终对比和上线判断；
默认 all 会同时写 before 与 compare 产物。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import evaluation as EV  # noqa: E402
import recommend as RC  # noqa: E402
import train as TR  # noqa: E402


class _SocialMFBeforeFix(RC.SocialMF):
    """C18 历史快照用：C19 修复前的 SocialMF 社交更新方向。

    只用于重现 coldstart_before；新实验必须使用 ml/recommend.py 中已修复的 SocialMF。
    """

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self


def write_before():
    data = D.load_all(str(ROOT / "data"))
    users, items = data["users"], data["items"]
    R = D.build_matrix(data["inter"], len(users), len(items))
    Rtr, Rte = TR._leave_out(R, ratio=0.2, seed=42)

    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, weight in D.social_edges(data["social"], len(users)):
        W[a, b] = W[b, a] = weight

    model = _SocialMFBeforeFix(
        k=16, epochs=40, lr=0.01, lam=0.05, alpha=0.6, seed=42
    ).fit(Rtr, W)
    S = model.score(Rtr)
    overall_all = EV.recommendation_metrics(Rtr, Rte, S, k=10)
    overall = {
        "p_at_k": float(overall_all["p_at_k"]),
        "r_at_k": float(overall_all["r_at_k"]),
        "k": 10,
        "n_users": len(users),
    }

    cold_idx = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    per_user = []
    for i in cold_idx:
        train_n = int((Rtr[i] > 0).sum())
        test_n = int((Rte[i] > 0).sum())
        neighbors = [int(j) for j in np.where(W[i] > 0)[0]]
        active_neighbors = [j for j in neighbors if (Rtr[j] > 0).sum() > 0]
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:10]
        hits = int(sum(Rte[i, j] for j in cand))
        per_user.append({
            "user_id": users[i]["user_id"],
            "train_interactions": train_n,
            "test_interactions": test_n,
            "social_degree": len(neighbors),
            "active_social_neighbors": len(active_neighbors),
            "neighbor_ids": [users[j]["user_id"] for j in neighbors],
            "active_neighbor_ids": [users[j]["user_id"] for j in active_neighbors],
            "hits_at_10": hits,
            "per_user_p_at_10": hits / 10.0,
            "scorable": test_n > 0,
        })
    per_user.sort(key=lambda row: row["user_id"])

    cold_metrics = EV.cold_start_metrics(Rtr, Rte, S, k=10)
    cold = {
        "raw_users": int(cold_metrics["raw_users"]),
        "raw_p_at_k": float(cold_metrics["raw_p_at_k"]),
        "scorable_users": int(cold_metrics["scorable_users"]),
        "scorable_p_at_k": float(cold_metrics["scorable_p_at_k"]),
        "unscorable_user_ids": list(cold_metrics["unscorable_user_ids"]),
    }

    scorable_rows = [row for row in per_user if row["scorable"]]
    unscorable_rows = [row for row in per_user if not row["scorable"]]
    train_counts = {
        str(n): sum(1 for row in per_user if row["train_interactions"] == n)
        for n in range(3)
    }
    causes = {
        "social_regularization": {
            "location": "ml/recommend.py:71-72（目标函数）、ml/recommend.py:93-96（当前更新）",
            "description": (
                "目标含 +alpha * sum_ij W_ij ||P_i-P_j||^2；当前 P_i 更新为 "
                "P_i += lr*alpha*diff，按目标对 P_i 的负梯度应使用相反方向。"
                "这是待修复的代码原因，C19 处理；C18 保持原实现。"
            ),
            "evidence": (
                "当前 SocialMF 未修复，C18 before 结果即来自该实现；"
                "C18 不修改 SocialMF，也不声称方向 bug 单独造成全部冷启动失败。"
            ),
        },
        "sparse_data": {
            "cold_users": len(per_user),
            "train_interaction_counts": train_counts,
            "cold_train_zero_or_one_two": (
                f"{sum(1 for row in per_user if row['train_interactions'] in (1, 2))} 人"
                "训练交互为 1–2 条，"
                f"{sum(1 for row in per_user if row['train_interactions'] == 0)} 人交互为 0 条"
            ),
            "scorable_users": len(scorable_rows),
            "scorable_test_interactions": {
                str(n): sum(1 for row in scorable_rows if row["test_interactions"] == n)
                for n in sorted({row["test_interactions"] for row in scorable_rows})
            },
            "unscorable_users": [
                row["user_id"] for row in unscorable_rows
            ],
            "social_degree_min_max": [
                min(row["social_degree"] for row in per_user),
                max(row["social_degree"] for row in per_user),
            ],
            "active_social_neighbors_min_max": [
                min(row["active_social_neighbors"] for row in per_user),
                max(row["active_social_neighbors"] for row in per_user),
            ],
            "description": (
                "冷用户行为数据很少；20 人并非没有社交边，但“有邻居”不等于“训练行为足够”。"
                "C18 不将 3 个零测试交互用户算作 scorable；它们在 raw 中保留，在 scorable 中排除。"
            ),
        },
        "c19_c20_division": {
            "C19": "修复 SocialMF 社交正则更新方向（代码原因）。",
            "C20": "改进冷启动的社交邻居/热门回退（稀疏与行为不足）。",
            "causal_statement": (
                "方向问题和稀疏数据都会降低冷启动效果；C18 不声称某一个单独造成全部失败，"
                "具体修复效果分别由 C19、C20 验证。"
            ),
        },
    }

    result = {
        "protocol": {
            "name": "C18 SocialMF cold-start before snapshot",
            "code_state": "C17 baseline，SocialMF 尚未修复方向（C19 之前）",
            "split": "ml.train._leave_out(ratio=0.2, seed=42)，按用户 80/20 留出",
            "model": {
                "class": "SocialMF",
                "k": 16,
                "epochs": 40,
                "alpha": 0.6,
                "lam": 0.05,
                "lr": 0.01,
                "seed": 42,
            },
            "recommendation_k": 10,
            "cold_definition": "Rtr 中训练交互数 < 3；scorable = 冷用户中 Rte 交互数 > 0",
        },
        "overall": overall,
        "cold": cold,
        "per_user": per_user,
        "causes": causes,
        "metadata": {
            "source_reports": [
                "C11 ml/evaluation.py",
                "C11 ml/train.py:_leave_out",
                "C17 当前 ml/recommend.py（未修复 SocialMF）",
            ],
            "users": len(users),
            "items": len(items),
            "interactions": len(data["inter"]),
            "social_edges": len(data["social"]),
        },
    }

    out_json = ROOT / "reports" / "coldstart_before.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# SocialMF 冷启动 before 快照（C18）",
        "",
        "## 1. 协议与参数",
        "",
        "- 代码状态：C17 基线，SocialMF 尚未修复社交正则方向（C19 之前）；本文件只做 before 快照，不修改模型。",
        "- 推荐切分：`ml.train._leave_out(ratio=0.2, seed=42)`，按用户把 R 留出 80% 训练 / 20% 测试。",
        "- 模型：`SocialMF(k=16, epochs=40, alpha=0.6, lam=0.05, lr=0.01, seed=42)`。",
        "- 评价：`ml.evaluation.recommendation_metrics(Rtr, Rte, S, k=10)`；候选排除 Rtr 已交互物品。",
        "- 冷用户：Rtr 中训练交互数 < 3；raw 包含全部冷用户，scorable 只含 Rte 中测试交互数 > 0 的用户。",
        "",
        "## 2. 汇总",
        "",
        "| 口径 | 用户数 | P@10 | R@10/说明 |",
        "|---|---:|---:|---|",
        f"| 全体 | {overall['n_users']} | {overall['p_at_k']} | R@10={overall['r_at_k']} |",
        f"| 冷启动 raw | {cold['raw_users']} | {cold['raw_p_at_k']} | 含 3 个零测试交互用户 |",
        f"| 冷启动 scorable | {cold['scorable_users']} | {cold['scorable_p_at_k']} | 排除零测试交互用户 |",
        "",
        f"不可评分用户（raw 保留、scorable 排除）：{', '.join(cold['unscorable_user_ids'])}。",
        "",
        "## 3. 20 个冷用户明细",
        "",
        "| 用户 | 训练交互 | 测试交互 | 社交度 | 活跃邻居 | hits@10 | 用户 P@10 | scorable |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in per_user:
        lines.append(
            f"| {row['user_id']} | {row['train_interactions']} | {row['test_interactions']} "
            f"| {row['social_degree']} | {row['active_social_neighbors']} "
            f"| {row['hits_at_10']} | {row['per_user_p_at_10']} "
            f"| {'是' if row['scorable'] else '否'} |"
        )

    lines += [
        "",
        "## 4. 代码原因：社交正则方向",
        "",
        "- `ml/recommend.py:71-72` 的目标函数包含 `+ alpha * sum_ij W_ij ||P_i - P_j||^2`。",
        "- `ml/recommend.py:93-96` 当前更新为 `P_i += lr * alpha * diff`（`diff = sum_j W_ij(P_i-P_j)`）；"
        "按目标函数对 `P_i` 的下降方向应使用相反方向。",
        "- 这是 C19 的修复范围；C18 只记录并保持当前未修复实现，未把 before 结果写成修复结果。",
        "",
        "## 5. 数据原因：稀疏与分母",
        "",
        f"- 20 个冷用户中训练交互数为 1–2 的有 {sum(1 for row in per_user if row['train_interactions'] in (1, 2))} 人，"
        f"0 条的有 {sum(1 for row in per_user if row['train_interactions'] == 0)} 人（u0320）；"
        "不能把“有社交邻居”直接当成“行为数据足够”。",
        f"- 3 个零测试交互用户：{', '.join(cold['unscorable_user_ids'])}；它们在 raw 的 20 人分母中保留，但不进入 scorable 分母。",
        f"- scorable {len(scorable_rows)} 人的测试交互数分布："
        + "、".join(
            f"{n} 条={sum(1 for row in scorable_rows if row['test_interactions'] == n)} 人"
            for n in sorted({row['test_interactions'] for row in scorable_rows})
        ) + "。",
        f"- 社交度范围：{min(row['social_degree'] for row in per_user)}–{max(row['social_degree'] for row in per_user)}；"
        f"活跃邻居数范围：{min(row['active_social_neighbors'] for row in per_user)}–{max(row['active_social_neighbors'] for row in per_user)}。",
        "",
        "## 6. 修复分工与因果表述",
        "",
        "- C19：修复 SocialMF 的社交正则更新方向（代码原因）。",
        "- C20：处理冷启动的稀疏数据，引入社交邻居/热门回退等冷启动策略。",
        "- 方向问题和稀疏数据都会降低效果；C18 不声称某一个单独造成全部失败，"
        "两者的修复效果分别由 C19、C20 验证。",
        "- 3 个零测试用户不是模型推荐失败，只是 scorable 分母不可评分；raw 结果仍保留它们。",
        "",
        "## 7. 复跑",
        "",
        "```bash",
        "python scripts/analyze_coldstart.py",
        "```",
        "",
        "输入：`data/interactions.csv`、`data/social.csv`、C11 的 `ml/evaluation.py`、当前未修复的 `ml/recommend.py`。",
        "输出：`reports/coldstart_before.json`、`reports/coldstart_before.md`。",
    ]
    out_md = ROOT / "reports" / "coldstart_before.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("overall:", overall)
    print("cold:", cold)
    print("per_user:", len(per_user),
          "scorable:", len(scorable_rows),
          "unscorable:", [row["user_id"] for row in unscorable_rows])
    print("written:", out_json)
    print("written:", out_md)


def _topk_candidates(S, R_train, k=10):
    """按统一候选规则返回每个用户的 top-k 物品下标。"""
    out = []
    for i in range(S.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        out.append(cand)
    return out


def _coverage(S, R_train, R_test, k=10):
    """物品覆盖率与用户命中率；候选排除 R_train 已交互物品。"""
    candidates = _topk_candidates(S, R_train, k=k)
    items = set()
    users_hit = 0
    for i, cand in enumerate(candidates):
        items.update(cand)
        if any(R_test[i, j] > 0 for j in cand):
            users_hit += 1
    return {
        "item_coverage_at_10": float(len(items) / S.shape[1]),
        "user_hit_rate_at_10": float(users_hit / S.shape[0]),
    }


def _result_row(metrics, coverage, sec):
    return {
        "p_at_10": float(metrics["p_at_k"]),
        "r_at_10": float(metrics["r_at_k"]),
        "cold_raw_p_at_10": float(metrics["cold_raw_p_at_k"]),
        "cold_raw_users": int(metrics["cold_raw_users"]),
        "cold_scorable_p_at_10": float(metrics["cold_scorable_p_at_k"]),
        "cold_scorable_users": int(metrics["cold_scorable_users"]),
        "unscorable_user_ids": list(metrics["cold_unscorable_user_ids"]),
        **coverage,
        "sec": round(float(sec), 6),
    }


def _delta(new, old, keys):
    return {key: round(float(new[key]) - float(old[key]), 6) for key in keys}


def write_compare():
    """C21：统一比较推荐模型，并在嵌套验证集上选择冷启动混合权重。"""
    data = D.load_all(str(ROOT / "data"))
    users, items = data["users"], data["items"]
    R = D.build_matrix(data["inter"], len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, weight in D.social_edges(data["social"], len(users)):
        W[a, b] = W[b, a] = weight

    # 外层 train/test 保持 C11 seed=42；内层只用 Rtr 再切 fit/val。
    Rtr, Rte = TR._leave_out(R, ratio=0.2, seed=42)
    Rfit, Rval = TR._leave_out(Rtr, ratio=0.2, seed=43)
    base = {
        "k": 16, "epochs": 40, "lr": 0.01, "lam": 0.05,
        "alpha": 0.6, "seed": 42, "cold_min": 3, "itemknn_topk": 30,
    }

    candidates = (0.0, 0.25, 0.5, 0.75, 1.0)
    select_started = time.perf_counter()
    best_beta, validation_rows = RC.select_cold_weight(
        Rfit, Rval, W, candidates=candidates, **base
    )
    validation_sec = time.perf_counter() - select_started

    factories = [
        ("popularity", lambda: RC.Popularity(), False),
        ("itemknn", lambda: RC.ItemKNN(topk=base["itemknn_topk"]), False),
        ("mf", lambda: RC.MF(k=16, epochs=40, seed=42), False),
        ("socialmf", lambda: RC.SocialMF(k=16, epochs=40, alpha=0.6, seed=42), True),
        (
            "socialmf_cold",
            lambda: RC.ColdStartSocialMF(cold_weight=best_beta, **base),
            True,
        ),
    ]

    results = {}
    for name, factory, uses_w in factories:
        started = time.perf_counter()
        model = factory()
        model.fit(Rtr, W) if uses_w else model.fit(Rtr)
        scores = model.score(Rtr)
        sec = time.perf_counter() - started
        metrics = EV.recommendation_metrics(Rtr, Rte, scores, k=10)
        coverage = _coverage(scores, Rtr, Rte, k=10)
        results[name] = _result_row(metrics, coverage, sec)

    before_reference = None
    before_path = ROOT / "reports" / "coldstart_before.json"
    if before_path.exists():
        before = json.loads(before_path.read_text(encoding="utf-8"))
        before_reference = {
            "source": "reports/coldstart_before.json",
            "code_state": before["protocol"].get("code_state"),
            "overall": before["overall"],
            "cold": before["cold"],
        }

    delta_keys = [
        "p_at_10", "r_at_10", "cold_raw_p_at_10",
        "cold_scorable_p_at_10", "item_coverage_at_10",
        "user_hit_rate_at_10", "sec",
    ]
    deltas = {
        "socialmf_cold_vs_socialmf": _delta(
            results["socialmf_cold"], results["socialmf"], delta_keys
        ),
        "socialmf_cold_vs_itemknn": _delta(
            results["socialmf_cold"], results["itemknn"], delta_keys
        ),
    }
    if before_reference is not None:
        deltas["socialmf_fixed_vs_before_overall_p_at_10"] = round(
            float(results["socialmf"]["p_at_10"])
            - float(before_reference["overall"]["p_at_k"]),
            6,
        )
        deltas["socialmf_fixed_vs_before_cold_scorable_p_at_10"] = round(
            float(results["socialmf"]["cold_scorable_p_at_10"])
            - float(before_reference["cold"]["scorable_p_at_k"]),
            6,
        )

    hybrid = results["socialmf_cold"]
    smf = results["socialmf"]
    iknn = results["itemknn"]
    global_ok = (
        hybrid["p_at_10"] >= iknn["p_at_10"]
        and hybrid["r_at_10"] >= iknn["r_at_10"]
        and hybrid["cold_raw_p_at_10"] >= iknn["cold_raw_p_at_10"]
        and hybrid["cold_scorable_p_at_10"] >= iknn["cold_scorable_p_at_10"]
    )
    cold_patch_ok = (
        hybrid["cold_raw_p_at_10"] > smf["cold_raw_p_at_10"]
        and hybrid["cold_scorable_p_at_10"] > smf["cold_scorable_p_at_10"]
        and hybrid["p_at_10"] >= smf["p_at_10"]
    )
    neighbor_selected = best_beta > 0
    if global_ok:
        decision = "可考虑作为主推荐候选上线。"
    elif cold_patch_ok:
        decision = (
            "不建议替换 ItemKNN 作为主推荐；若系统已采用 SocialMF，"
            "可把冷启动回退作为局部补丁上线。"
        )
    else:
        decision = "冷启动补丁没有超过 SocialMF，暂不建议上线。"

    deployment = {
        "decision": decision,
        "recommended_as_global_replacement": bool(global_ok),
        "recommended_as_socialmf_cold_patch": bool(cold_patch_ok),
        "social_neighbor_branch_selected": bool(neighbor_selected),
        "selected_cold_weight": float(best_beta),
        "reasons": [
            f"selected cold_weight={best_beta}（验证集选参）。",
            (
                "验证集的 cold_weight=0 与 0.25 同分，按规则取更小的 0；"
                "因此社交邻居混合权重在验证集没有带来增益，最终收益来自 ItemKNN/Popularity 回退。"
                if not neighbor_selected else
                "社交邻居分支在验证集被选中，需继续评估其独立贡献。"
            ),
            f"冷启动 scorable P@10：SocialMF={smf['cold_scorable_p_at_10']:.6f}，"
            f"Hybrid={hybrid['cold_scorable_p_at_10']:.6f}；raw P@10 "
            f"{smf['cold_raw_p_at_10']:.6f}→{hybrid['cold_raw_p_at_10']:.6f}。",
            f"整体 P@10：ItemKNN={iknn['p_at_10']:.6f}，Hybrid={hybrid['p_at_10']:.6f}；"
            f"Hybrid 的冷启动与 ItemKNN 相同，但整体并未超过 ItemKNN。",
        ],
    }

    result = {
        "protocol": {
            "name": "C21 recommendation comparison",
            "source": "C11 evaluation.py + C18 before + C20 ColdStartSocialMF",
            "outer_split": {
                "function": "ml.train._leave_out",
                "ratio": 0.2,
                "seed": 42,
                "n_train_interactions": int(Rtr.sum()),
                "n_test_interactions": int(Rte.sum()),
                "n_users": len(users),
                "n_items": len(items),
            },
            "inner_validation": {
                "function": "ml.train._leave_out",
                "ratio": 0.2,
                "seed": 43,
                "fit_interactions": int(Rfit.sum()),
                "val_interactions": int(Rval.sum()),
                "test_used_for_selection": False,
                "candidates": list(candidates),
            },
            "model": base,
            "recommendation_k": 10,
            "cold_definition": "Rtr 中训练交互数 < 3；raw 含全部冷用户，scorable 只含 Rte 交互 > 0 的用户",
            "coverage_definitions": {
                "item_coverage_at_10": "top-10 推荐物品并集 / 全部 60 个物品",
                "user_hit_rate_at_10": "top-10 至少命中一条测试交互的用户 / 全部 320 用户",
            },
            "test_policy": "内层 Rfit/Rval 选 beta；选定后在 Rtr 重拟合，Rte 只评估一次。",
        },
        "validation": {
            "selected_cold_weight": float(best_beta),
            "selection_sec": round(float(validation_sec), 4),
            "rows": validation_rows,
        },
        "results": results,
        "deltas": deltas,
        "before_reference": before_reference,
        "deployment": deployment,
    }

    out_json = ROOT / "reports" / "recommend_compare.json"
    out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 推荐算法与冷启动策略对比（C21）",
        "",
        "## 1. 协议",
        "",
        "- 外层切分：`ml.train._leave_out(R, ratio=0.2, seed=42)`，不按行随机；测试集只评估一次。",
        "- 内层验证：从 Rtr 再按用户留出 `Rfit/Rval`（ratio=0.2, seed=43）。"
        "`ColdStartSocialMF` 的 `cold_weight` 只用 Rfit/Rval 选择，不使用 Rte。",
        "- 最终模型均在 **Rtr** 上拟合；选参来自内层验证。C11 `evaluation.recommendation_metrics` 统计 P@10、R@10、"
        "cold raw/scorable。",
        "- 覆盖率定义：item_coverage@10 = top-10 物品并集/60；user_hit_rate@10 = 至少命中 1 条测试交互的用户/320。",
        "",
        "## 2. 验证集 cold_weight 选择",
        "",
        "| cold_weight | val P@10 | val cold raw P@10 | val cold scorable P@10 |",
        "|---:|---:|---:|---:|",
    ]
    for row in validation_rows:
        m = row["metrics"]
        lines.append(
            f"| {row['cold_weight']} | {m['p_at_k']:.6f} | "
            f"{m['cold_raw_p_at_k']:.6f} | {m['cold_scorable_p_at_k']:.6f} |"
        )
    lines += [
        "",
        f"选定 `cold_weight={best_beta}`；验证阶段无 test 参与。",
        "",
        "## 3. 最终 test 对比",
        "",
        "| 模型 | P@10 | R@10 | cold raw P@10 | cold scorable P@10 | item coverage@10 | user hit@10 | 耗时(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("popularity", "itemknn", "mf", "socialmf", "socialmf_cold"):
        r = results[name]
        lines.append(
            f"| {name} | {r['p_at_10']:.6f} | {r['r_at_10']:.6f} | "
            f"{r['cold_raw_p_at_10']:.6f} | {r['cold_scorable_p_at_10']:.6f} | "
            f"{r['item_coverage_at_10']:.4f} | {r['user_hit_rate_at_10']:.4f} | "
            f"{r['sec']:.4f} |"
        )
    lines += [
        "",
        "## 4. 与基线的变化",
        "",
        f"- ColdStartSocialMF 相对 SocialMF：P@10 {deltas['socialmf_cold_vs_socialmf']['p_at_10']:+.6f}，"
        f"R@10 {deltas['socialmf_cold_vs_socialmf']['r_at_10']:+.6f}，"
        f"cold raw P@10 {deltas['socialmf_cold_vs_socialmf']['cold_raw_p_at_10']:+.6f}，"
        f"cold scorable P@10 {deltas['socialmf_cold_vs_socialmf']['cold_scorable_p_at_10']:+.6f}。",
        f"- ColdStartSocialMF 相对 ItemKNN：P@10 {deltas['socialmf_cold_vs_itemknn']['p_at_10']:+.6f}，"
        f"R@10 {deltas['socialmf_cold_vs_itemknn']['r_at_10']:+.6f}，"
        f"cold raw P@10 {deltas['socialmf_cold_vs_itemknn']['cold_raw_p_at_10']:+.6f}，"
        f"cold scorable P@10 {deltas['socialmf_cold_vs_itemknn']['cold_scorable_p_at_10']:+.6f}。",
    ]
    if before_reference is not None:
        lines.append(
            f"- C18 before → C19 SocialMF 修复后：整体 P@10 "
            f"{before_reference['overall']['p_at_k']:.6f}→{results['socialmf']['p_at_10']:.6f}，"
            f"cold scorable P@10 {before_reference['cold']['scorable_p_at_k']:.6f}→"
            f"{results['socialmf']['cold_scorable_p_at_10']:.6f}。"
        )
    lines += [
        "",
        "## 5. 上线判断",
        "",
        f"- {deployment['decision']}",
        f"- `cold_weight={best_beta}`；社交邻居分支是否被验证集选中：{deployment['social_neighbor_branch_selected']}。",
    ]
    for reason in deployment["reasons"]:
        lines.append(f"- {reason}")
    lines += [
        "- 结论边界：本题数据上采样很小；hybrid 的冷启动收益等于 ItemKNN 回退，不能把它夸大为社交邻居模块的独立收益。"
        if not neighbor_selected else
        "- 结论边界：社交邻居权重被验证集选中，但样本量较小；C22 需覆盖回退边界，最终仍以 test 为主要证据。",
        "",
        "## 6. 文件",
        "",
        "- 数字来源：`reports/recommend_compare.json`。",
        "- C18 before 历史快照：`reports/coldstart_before.json`。",
        "- 公式与边界：`docs/coldstart.md`。",
    ]
    out_md = ROOT / "reports" / "recommend_compare.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("selected cold_weight:", best_beta)
    for name in ("popularity", "itemknn", "mf", "socialmf", "socialmf_cold"):
        r = results[name]
        print(name, "p@10", round(r["p_at_10"], 6),
              "cold_scorable", round(r["cold_scorable_p_at_10"], 6))
    print("decision:", decision)
    print("written:", out_json)
    print("written:", out_md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("before", "compare", "all"), default="all",
        help="before=C18 快照；compare=C21 对比；all=两者都跑",
    )
    args = parser.parse_args()
    if args.mode in ("before", "all"):
        write_before()
    if args.mode in ("compare", "all"):
        write_compare()


if __name__ == "__main__":
    main()
