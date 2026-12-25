"""C09 数据质量审计。

用法:
  python scripts/audit_data.py
  python scripts/audit_data.py --data data --out reports

输出:
  reports/data_audit.json
  reports/data_audit.md

审计只读取 data/，不修改数据；结果应能被重跑。
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402


def _leave_out(R, ratio=0.2, seed=42):
    """与基线 train.py 相同的按用户留出，用于审计冷启动口径。"""
    rng = np.random.default_rng(seed)
    Rtr = np.zeros_like(R)
    Rte = np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def audit(data_dir):
    d = D.load_all(str(data_dir))
    users, items = d["users"], d["items"]
    inter, social, texts, context = d["inter"], d["social"], d["texts"], d["context"]
    n_users, n_items = len(users), len(items)
    R = D.build_matrix(inter, n_users, n_items)

    # ---------- 基本质量和外键 ----------
    counts = {
        "users": len(users),
        "items": len(items),
        "interactions": len(inter),
        "social": len(social),
        "texts": len(texts),
        "context": len(context),
    }
    columns = {
        "users": list(users[0].keys()) if users else [],
        "items": list(items[0].keys()) if items else [],
        "interactions": list(inter[0].keys()) if inter else [],
        "social": list(social[0].keys()) if social else [],
        "texts": list(texts[0].keys()) if texts else [],
        "context": list(context[0].keys()) if context else [],
    }
    missing = {
        "users": _count_missing(users),
        "items": _count_missing(items),
        "interactions": _count_missing(inter),
        "social": _count_missing(social),
        "texts": _count_missing(texts),
        "context": _count_missing(context),
    }
    user_ids = {u["user_id"] for u in users}
    item_ids = {i["item_id"] for i in items}
    fk = {
        "interactions_user_item": all(
            r["user_id"] in user_ids and r["item_id"] in item_ids for r in inter
        ),
        "items_owner": all(i["owner_id"] in user_ids for i in items),
        "social_endpoints": all(
            r["src"] in user_ids and r["dst"] in user_ids for r in social
        ),
        "context_user_item": all(
            r["user_id"] in user_ids and r["item_id"] in item_ids for r in context
        ),
    }

    # ---------- 交互与矩阵 ----------
    pairs = [(r["user_id"], r["item_id"]) for r in inter]
    unique_pairs = len(set(pairs))
    noise = sum(int(r["is_noise"]) for r in inter)
    ts_values = [datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S") for r in inter]
    ts_min, ts_max = min(ts_values), max(ts_values)
    action_counts = Counter(r["action"] for r in inter)
    user_interaction_counts = Counter(r["user_id"] for r in inter)
    users_with_no_interactions = [
        u["user_id"] for u in users if user_interaction_counts[u["user_id"]] == 0
    ]

    # ---------- 文本 ----------
    label_counts = Counter(t["label"] for t in texts)
    source_counts = Counter(t["label_source"] for t in texts)
    grouped = defaultdict(list)
    for t in texts:
        grouped[t["text"]].append(t["label"])
    unique_texts = len(grouped)
    duplicate_rows = len(texts) - unique_texts
    conflicts = {
        text: labels
        for text, labels in grouped.items()
        if len(set(labels)) > 1
    }
    conflict_rows = sum(len(v) for v in conflicts.values())
    conflict_examples = [
        {
            "text": text,
            "labels": sorted(set(labels)),
            "rows": len(labels),
        }
        for text, labels in sorted(
            conflicts.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )[:5]
    ]

    # ---------- 社交 ----------
    edge_set = {(r["src"], r["dst"]) for r in social}
    self_loops = sum(1 for a, b in edge_set if a == b)
    reciprocal_duplicates = sum(
        1 for a, b in edge_set if (b, a) in edge_set and (a, b) < (b, a)
    )
    degree = Counter()
    for r in social:
        degree[r["src"]] += 1
        degree[r["dst"]] += 1
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, weight in D.social_edges(social, n_users):
        W[a, b] = W[b, a] = weight
    social_symmetric_after_build = bool(np.array_equal(W, W.T))
    weights = [float(r["weight"]) for r in social]

    # ---------- 情境 ----------
    context_fields = columns.get("context", [])
    is_evening_present = "is_evening" in context_fields
    is_weekend_present = "is_weekend" in context_fields
    context_aligned = len(context) == len(inter) and all(
        a["user_id"] == b["user_id"]
        and a["item_id"] == b["item_id"]
        and a["hour"] == b["hour"]
        for a, b in zip(inter, context)
    )
    evening_consistent = is_evening_present and all(
        int(r["is_evening"]) == int(int(r["hour"]) >= 18) for r in context
    )
    evening_count = sum(int(r["is_evening"]) for r in context) if is_evening_present else None

    # ---------- 冷启动口径 ----------
    Rtr, Rte = _leave_out(R)
    cold_idx = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    cold_zero_test = [
        f"u{i + 1:04d}" for i in cold_idx if Rte[i].sum() == 0
    ]
    cold = {
        "min_train_interactions": 3,
        "split_seed": 42,
        "cold_users": int(len(cold_idx)),
        "zero_test_users": cold_zero_test,
        "zero_test_count": len(cold_zero_test),
    }

    # ---------- 检查与 warning ----------
    checks = [
        {
            "name": "six_datasets_loaded",
            "status": "pass" if all(counts.values()) else "fail",
            "detail": f"行数: {counts}",
        },
        {
            "name": "no_missing_values",
            "status": "pass" if not any(missing.values()) else "warn",
            "detail": f"空值数: {missing}",
        },
        {
            "name": "foreign_keys",
            "status": "pass" if all(fk.values()) else "fail",
            "detail": fk,
        },
        {
            "name": "unique_user_item_pairs",
            "status": "pass" if unique_pairs == len(inter) else "fail",
            "detail": f"{unique_pairs}/{len(inter)}",
        },
        {
            "name": "social_no_self_loop_or_reciprocal_duplicate",
            "status": "pass" if self_loops == 0 and reciprocal_duplicates == 0 else "warn",
            "detail": f"自环={self_loops}，双向重复={reciprocal_duplicates}",
        },
        {
            "name": "context_alignment",
            "status": "pass" if context_aligned else "fail",
            "detail": "context 与 interactions 逐行 user_id/item_id/hour 对齐"
            if context_aligned
            else "context 与 interactions 未对齐",
        },
        {
            "name": "context_is_evening_consistent",
            "status": "pass" if evening_consistent else "warn",
            "detail": f"is_evening 存在={is_evening_present}，旧 is_weekend 存在={is_weekend_present}，"
            f"is_evening 数量={evening_count}，与 hour>=18 一致={evening_consistent}",
        },
    ]
    warnings = []
    if duplicate_rows > 0:
        warnings.append(
            f"文本重复: {len(texts)} 行只有 {unique_texts} 条唯一文本，重复 {duplicate_rows} 行。"
        )
    if conflicts:
        warnings.append(
            f"标签冲突: {len(conflicts)} 个唯一文本出现多个标签，覆盖 {conflict_rows} 行。"
        )
    if (ts_max - ts_min).total_seconds() > 30 * 86400:
        warnings.append(
            f"时间跨度异常: {ts_min.isoformat()} 至 {ts_max.isoformat()}，约 "
            f"{(ts_max - ts_min).total_seconds() / 86400:.2f} 天。"
        )
    if len(cold_zero_test) > 0:
        warnings.append(
            f"冷启动分母含 {len(cold_zero_test)} 个测试集无交互用户: {', '.join(cold_zero_test)}。"
        )
    if len(users_with_no_interactions) > 0:
        warnings.append(
            f"有 {len(users_with_no_interactions)} 个用户没有任何交互: "
            f"{', '.join(users_with_no_interactions)}。"
        )

    result = {
        "audit_version": 1,
        "data_dir": _relative_or_absolute(data_dir),
        "seed": 20260101,
        "counts": counts,
        "columns": columns,
        "missing": missing,
        "foreign_keys": fk,
        "interactions": {
            "unique_user_item_pairs": unique_pairs,
            "density": round(len(inter) / (n_users * n_items), 6),
            "noise_rows": noise,
            "noise_rate": round(noise / len(inter), 6),
            "action_counts": dict(action_counts),
            "ts_min": ts_min.isoformat(),
            "ts_max": ts_max.isoformat(),
            "ts_span_days": round((ts_max - ts_min).total_seconds() / 86400, 2),
            "users_with_no_interactions": users_with_no_interactions,
            "cold_start": cold,
        },
        "texts": {
            "rows": len(texts),
            "unique_texts": unique_texts,
            "duplicate_rows": duplicate_rows,
            "label_counts": dict(label_counts),
            "label_source_counts": dict(source_counts),
            "conflict_unique_texts": len(conflicts),
            "conflict_rows": conflict_rows,
            "conflict_examples": conflict_examples,
        },
        "social": {
            "edges": len(social),
            "stored_as_undirected_edge_list": True,
            "self_loops": self_loops,
            "reciprocal_duplicates": reciprocal_duplicates,
            "degree_min": min(degree.values()),
            "degree_max": max(degree.values()),
            "degree_mean": round(sum(degree.values()) / n_users, 2),
            "weight_min": min(weights),
            "weight_max": max(weights),
            "symmetric_after_build": social_symmetric_after_build,
        },
        "context": {
            "aligned": context_aligned,
            "columns": context_fields,
            "is_evening_present": is_evening_present,
            "is_weekend_present": is_weekend_present,
            "evening_count": evening_count,
            "is_evening_consistent_with_hour": evening_consistent,
        },
        "checks": checks,
        "warnings": warnings,
    }
    return result


def _relative_or_absolute(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _count_missing(rows):
    return sum(
        1
        for row in rows
        for value in row.values()
        if value is None or str(value).strip() == ""
    )


def write_markdown(result, path):
    lines = []
    lines.append("# 数据质量审计（C09）\n")
    lines.append(
        "> 数据全部由 `scripts/gen_data.py` 合成，seed=20260101；本报告由 "
        "`python scripts/audit_data.py` 生成，只读数据、不修改数据。\n"
    )
    lines.append("## 1. 数据集规模\n")
    lines.append("| 数据集 | 行数 | 字段 |")
    lines.append("|---|---:|---|")
    for name in ("users", "items", "interactions", "social", "texts", "context"):
        lines.append(
            f"| `{name}.csv` | {result['counts'][name]} | "
            f"{', '.join(result['columns'].get(name, []))} |"
        )
    lines.append("")
    lines.append("## 2. 质量检查\n")
    lines.append("| 检查 | 状态 | 结果 |")
    lines.append("|---|---|---|")
    for check in result["checks"]:
        detail = str(check["detail"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check['name']} | {check['status']} | {detail} |")
    lines.append("")
    lines.append("## 3. 交互与矩阵\n")
    inter = result["interactions"]
    lines.append(
        f"- 交互行数：{result['counts']['interactions']}；不重复 user-item 对："
        f"{inter['unique_user_item_pairs']}；稠密度：{inter['density']}。\n"
        f"- 噪声标记：{inter['noise_rows']} 行（{inter['noise_rate']:.2%}）。\n"
        f"- 时间范围：{inter['ts_min']} 至 {inter['ts_max']}，跨度约 {inter['ts_span_days']} 天。\n"
        f"- 冷启动：{inter['cold_start']['cold_users']} 个训练交互 < 3 的用户，"
        f"其中 {inter['cold_start']['zero_test_count']} 个测试集无交互："
        f"{', '.join(inter['cold_start']['zero_test_users'])}。\n"
    )
    lines.append("## 4. 文本数据\n")
    t = result["texts"]
    lines.append(
        f"- 文本行数：{t['rows']}；唯一文本：{t['unique_texts']}；重复行：{t['duplicate_rows']}。\n"
        f"- 标签分布：{t['label_counts']}；label_source：{t['label_source_counts']}。\n"
        f"- 冲突：{t['conflict_unique_texts']} 个唯一文本出现多个标签，覆盖 {t['conflict_rows']} 行。\n\n"
    )
    lines.append("| 冲突文本（示例） | 标签 | 行数 |")
    lines.append("|---|---|---:|")
    for ex in t["conflict_examples"]:
        text = ex["text"].replace("|", "\\|")
        lines.append(f"| {text} | {', '.join(ex['labels'])} | {ex['rows']} |")
    lines.append("")
    lines.append("## 5. 社交关系与情境\n")
    s = result["social"]
    c = result["context"]
    lines.append(
        f"- 社交边：{s['edges']}；自环：{s['self_loops']}；双向重复：{s['reciprocal_duplicates']}；"
        f"度范围：{s['degree_min']}–{s['degree_max']}，均值：{s['degree_mean']}；"
        f"权重范围：{s['weight_min']}–{s['weight_max']}；构建后对称：{s['symmetric_after_build']}。\n"
        f"- context：与 interactions 对齐：{c['aligned']}；"
        f"is_evening：{c['is_evening_present']}（旧 is_weekend：{c['is_weekend_present']}）；"
        f"is_evening=1：{c['evening_count']} 行；与 hour>=18 一致：{c['is_evening_consistent_with_hour']}。\n"
    )
    lines.append("## 6. 需要继续处理的 warning\n")
    if result["warnings"]:
        for warning in result["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("- 无")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = audit(data_dir)
    (out_dir / "data_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(result, out_dir / "data_audit.md")
    print(
        f"audit done: {result['counts']}; "
        f"warnings={len(result['warnings'])} -> "
        f"{out_dir / 'data_audit.json'}, {out_dir / 'data_audit.md'}"
    )


if __name__ == "__main__":
    main()
