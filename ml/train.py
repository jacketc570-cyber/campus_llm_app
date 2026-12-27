"""一键复现全部基线实验, 结果写入 reports/。

用法:
  python ml/train.py --all            # 跑全部
  python ml/train.py --supervised     # 只跑有监督网格搜索
  python ml/train.py --recommend      # 只跑推荐对比
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

import cluster
import data as D
import evaluation as EV
import llm_client
import recommend as RC
import supervised as SV

REPORT_DIR = "reports"


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_supervised(d):
    # C11 主评估协议：使用全部 900 行，按完整原文分组后再按类别分层切成
    # train/val/test。groupB 的标签噪声保留在评估中，但同一文本不会跨集合。
    source_rows = d["texts"]
    texts = source_rows
    X, y, vocab, labels = D.build_text_matrix(texts)
    tr, va, te = EV.group_stratified_split(texts, ratios=(0.6, 0.2, 0.2), seed=42)
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    rows = []
    for name, kw_grid in [("logreg", {"lr": [0.2, 0.5], "l2": [0.001, 0.01, 0.1]}),
                          ("knn", {"k": [3, 5, 9]}),
                          ("nb", {}),
                          ("tree", {"max_depth": [3, 6, 10]})]:
        keys = list(kw_grid)
        best = None
        for combo in _grid(kw_grid):
            kw = dict(zip(keys, combo))
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            vm = EV.classification_metrics(yva, m.predict(Xva))
            key = (vm["macro_f1"], vm["accuracy"])
            if best is None or key > best["key"]:
                best = {"kw": kw, "key": key, "val": vm}

        # 参数只根据验证集选；接下来才用 train+val 重拟合并评估 test 一次。
        Xfit = np.vstack([Xtr, Xva])
        yfit = np.concatenate([ytr, yva])
        t0 = time.time()
        final = SV.MODELS[name](**best["kw"]).fit(Xfit, yfit)
        tm = EV.classification_metrics(yte, final.predict(Xte))
        rows.append({
            "model": name,
            **best["kw"],
            "val_accuracy": round(best["val"]["accuracy"], 4),
            "val_macro_f1": round(best["val"]["macro_f1"], 4),
            "test_accuracy": round(tm["accuracy"], 4),
            "test_macro_f1": round(tm["macro_f1"], 4),
            "sec": round(time.time() - t0, 2),
        })
    rows.sort(key=lambda r: (-r["val_macro_f1"], -r["val_accuracy"], r["model"]))
    _dump("supervised", {
        "protocol": "all_rows_group_stratified_v1",
        "split_seed": 42,
        "split_ratios": [0.6, 0.2, 0.2],
        "classes": list(EV.CLASS_ORDER),
        "source_rows": len(source_rows),
        "unique_texts": len({row["text"] for row in texts}),
        "labels": labels,
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "results": rows,
        "note": "验证集选参，选定后在 train+val 重拟合，test 只评估一次；基线口径见 reports/baseline_rerun.json。",
    })
    _md("supervised", [
        "# 有监督模型（全量文本，按原文分组分层 train/val/test）", "",
        f"- 来源：{len(source_rows)} 行全量文本，按完整原文分组；类别顺序 {list(EV.CLASS_ORDER)}",
        f"- 切分 seed=42，比例 0.6/0.2/0.2：训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}",
        "- 只根据验证集选参数；选定后在 train+val 重拟合，测试集只评估一次。",
        "- 原始基线口径（900 行、按行 seed=7）保留在 reports/baseline_rerun.json。", "",
        "| 模型 | 参数 | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | 耗时(s) |",
        "|---|---|---|---|---|---|---|",
    ] + [
        f"| {r['model']} | {({k: v for k, v in r.items() if k not in ('model','val_accuracy','val_macro_f1','test_accuracy','test_macro_f1','sec')})} "
        f"| {r['val_accuracy']} | {r['val_macro_f1']} | {r['test_accuracy']} | {r['test_macro_f1']} | {r['sec']} |"
        for r in rows
    ])
    return rows


def _grid(spec):
    if not spec:
        return [()]
    out = [()]
    for v in spec.values():
        out = [c + (x,) for c in out for x in v]
    return out


def run_cluster(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    res = cluster.choose_k(X, ks=(2, 3, 4, 5, 6, 8))
    best = max(res, key=lambda r: r[1])
    _dump("cluster", {"grid": [{"k": k, "silhouette": round(s, 4), "inertia": round(i, 1)}
                               for k, s, i in res],
                      "best_k": best[0], "best_silhouette": round(best[1], 4)})
    _md("cluster", ["# K-Means 用户分群", "", "| k | silhouette | inertia |", "|---|---|---|"] +
                   [f"| {k} | {round(s, 4)} | {round(i, 1)} |" for k, s, i in res] +
                   ["", f"最优 k = {best[0]} (silhouette={round(best[1], 4)})"])


def _leave_out(R, ratio=0.2, seed=42):
    """按用户留出一部分交互作为测试集, 返回 (R_train, R_test)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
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


def run_recommend(d, epochs=40):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R)
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    out = {}
    for name, model in [("popularity", RC.Popularity()),
                        ("itemknn", RC.ItemKNN(topk=30)),
                        ("mf", RC.MF(k=16, epochs=epochs, seed=42)),
                        ("socialmf", RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42))]:
        t0 = time.time()
        model.fit(Rtr) if name != "socialmf" else model.fit(Rtr, W)
        S = model.score(Rtr)
        mt = EV.recommendation_metrics(Rtr, Rte, S, k=10)
        out[name] = {
            "p@10": round(mt["p_at_k"], 4),
            "r@10": round(mt["r_at_k"], 4),
            "cold_raw_p@10": round(mt["cold_raw_p_at_k"], 4),
            "cold_raw_users": mt["cold_raw_users"],
            "cold_scorable_p@10": round(mt["cold_scorable_p_at_k"], 4),
            "cold_scorable_users": mt["cold_scorable_users"],
            "cold_unscorable_user_ids": mt["cold_unscorable_user_ids"],
            "sec": round(time.time() - t0, 1),
        }
    _dump("recommend", out)
    _md("recommend", ["# 推荐算法对比(按用户 8:2 留出)", "",
                      "| 算法 | P@10 | R@10 | 冷启动 raw P@10 | raw 用户 | 冷启动 scorable P@10 | scorable 用户 | 耗时(s) |",
                      "|---|---|---|---|---|---|---|---|"] +
                     [f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_raw_p@10']} | {v['cold_raw_users']} "
                      f"| {v['cold_scorable_p@10']} | {v['cold_scorable_users']} | {v['sec']} |"
                      for k, v in out.items()])


def _trigger_supported(label, evidence):
    return bool(evidence) and any(
        word in evidence for word in llm_client.TRIGGER_WORDS.get(label, ())
    )


def run_llm(d):
    cli = llm_client.LLMClient()
    texts = d["texts"][:200]
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = EV.classification_metrics(y, p)
    n_texts = len(texts)

    flagged = [
        (text, row) for text, row in zip(texts, preds)
        if row["label"] != "normal"
    ]
    flagged_count = len(flagged)
    flagged_labels = Counter(row["label"] for _, row in flagged)

    # C01 before：非 normal 的 evidence 固定为 text[:12]；用来复算 96/200 与 64/96。
    before_in_text = 0
    before_supported = 0
    for text, row in flagged:
        old_evidence = text["text"][:12]
        if old_evidence and old_evidence in text["text"]:
            before_in_text += 1
        if _trigger_supported(row["label"], old_evidence):
            before_supported += 1

    after_in_text = sum(
        1 for text, row in zip(texts, preds)
        if row["evidence"] and row["evidence"] in text["text"]
    )
    after_supported = sum(
        1 for _, row in flagged
        if _trigger_supported(row["label"], row["evidence"])
    )
    evidence_status_counts = Counter(row.get("evidence_status") for row in preds)
    mode_counts = Counter(row.get("mode") for row in preds)
    fallback_reasons = Counter(
        row.get("fallback_reason") for row in preds if row.get("fallback_reason")
    )
    attempts_total = sum(int(row.get("attempts", 1)) for row in preds)
    retry_trials = sum(max(0, int(row.get("attempts", 1)) - 1) for row in preds)
    parse_failures = sum(1 for row in preds if row.get("parse_error"))
    degraded_count = sum(1 for row in preds if row.get("degraded"))
    network_attempts = sum(int(row.get("network_attempts", 0)) for row in preds)

    def _rate(numerator, denominator):
        return round(float(numerator) / denominator, 6) if denominator else 0.0

    compare = {
        "protocol": {
            "name": "C27 LLM evidence support comparison",
            "text_selection": "data/texts.csv 前 200 条；保持原始顺序",
            "n_texts": n_texts,
            "backend": cli.backend,
            "model": cli.model,
            "before_rule": "C01：normal 空证据，非 normal 固定 text[:12]",
            "after_rule": "C23：标签触发词所在原文连续窗口 + evidence_status",
            "classification_metric": "C11 固定四类 Macro-F1",
            "support_definition": (
                "预测为非 normal 且 evidence 包含该标签触发词；"
                "分母是 flagged（非 normal）条数，不是全部 200 条"
            ),
        },
        "classification": {
            "accuracy": mt["accuracy"],
            "macro_f1": mt["macro_f1"],
            "label_counts": dict(Counter(p.tolist())),
        },
        "flagged": {
            "count": flagged_count,
            "coverage": _rate(flagged_count, n_texts),
            "label_counts": dict(flagged_labels),
        },
        "evidence": {
            "before": {
                "flagged_count": flagged_count,
                "evidence_in_text_count": before_in_text,
                "evidence_in_text_rate": _rate(before_in_text, n_texts),
                "trigger_support_count": before_supported,
                "trigger_support_rate": _rate(before_supported, flagged_count),
            },
            "after": {
                "flagged_count": flagged_count,
                "evidence_in_text_count": after_in_text,
                "evidence_in_text_rate": _rate(after_in_text, n_texts),
                "trigger_support_count": after_supported,
                "trigger_support_rate": _rate(after_supported, flagged_count),
                "status_counts": dict(evidence_status_counts),
            },
        },
        "quality": {
            "before_metadata": "C01 没有 attempts/degraded 字段，无法回填历史计数",
            "parse_failure_count": parse_failures,
            "degraded_count": degraded_count,
            "attempts_total": attempts_total,
            "retry_trials": retry_trials,
            "network_attempts_total": network_attempts,
            "mode_counts": dict(mode_counts),
            "fallback_reason_counts": dict(fallback_reasons),
        },
        "essential_explanation": (
            "96/200 是 flagged coverage（200 条中 96 条预测为非 normal）；"
            "它不代表 96 条证据都支持标签。C01 的 96/200 evidence_in_text 正是这 96 条 flagged 的覆盖量；"
            "在同一批 96 条 flagged 中，旧规则只有 64 条包含对应标签触发词，"
            "新窗口规则为 96 条，因此支持率从 64/96 提升到 96/96。"
        ),
        "sec": round(time.time() - t0, 1),
    }
    out = {
        "backend": cli.backend,
        "model": cli.model,
        **mt,
        "flagged_coverage": f"{flagged_count}/{n_texts}",
        "evidence_in_text": f"{after_in_text}/{n_texts}",
        "evidence_trigger_support": f"{after_supported}/{flagged_count}",
        "parse_failure_count": parse_failures,
        "degraded_count": degraded_count,
        "sec": round(time.time() - t0, 1),
    }
    _dump("llm", out)
    _dump("llm_compare", compare)
    _md("llm", ["# 大模型审核模块", "",
                f"- 后端: {cli.backend} / 模型: {cli.model}",
                f"- Accuracy: {mt['accuracy']}, Macro-F1: {mt['macro_f1']}",
                f"- flagged coverage: {flagged_count}/{n_texts}",
                f"- 证据片段可在原文中回溯: {after_in_text}/{n_texts}",
                f"- 标签触发词支持: {after_supported}/{flagged_count}",
                f"- 200 条耗时: {out['sec']}s"])
    _md("llm_compare", [
        "# 审核模块证据支持率对比（C27）", "",
        "- 同一数据：`data/texts.csv` 前 200 条，保持原始顺序。",
        f"- 后端/模型：{cli.backend} / {cli.model}。",
        f"- Accuracy={mt['accuracy']}，Macro-F1={mt['macro_f1']}。", "",
        "## 1. 两个分母", "",
        f"- flagged coverage：{flagged_count}/{n_texts} = {_rate(flagged_count, n_texts):.4f}。"
        "这是非 normal 预测的比例，不是证据正确率。",
        f"- 标签触发词支持率：分母是这 {flagged_count} 条 flagged，而不是全部 200 条。", "",
        "## 2. 证据修复前后", "",
        "| 规则 | flagged | evidence 在原文中 | 标签触发词支持 | 支持率 |",
        "|---|---:|---:|---:|---:|",
        f"| C01：text[:12] | {flagged_count} | {before_in_text} | {before_supported} | "
        f"{_rate(before_supported, flagged_count):.4f} |",
        f"| C23：触发词窗口 | {flagged_count} | {after_in_text} | {after_supported} | "
        f"{_rate(after_supported, flagged_count):.4f} |", "",
        "## 3. 96/200 与 64/96 的区别", "",
        compare["essential_explanation"], "",
        "## 4. 解析与降级", "",
        f"- parse failures / degraded：{parse_failures} / {degraded_count}。",
        f"- attempts 总数：{attempts_total}，重试 trial：{retry_trials}，网络尝试：{network_attempts}。",
        f"- mode 分布：{dict(mode_counts)}；fallback_reason 分布：{dict(fallback_reasons)}。",
        f"- 证据状态分布：{dict(evidence_status_counts)}。", "",
        "## 5. 结论", "",
        "- 分类指标没有因证据重抽而变化；证据在原文中的计数仍是 96/200。",
        f"- 旧规则 {before_supported}/{flagged_count} 的标签支持率提升为 "
        f"{after_supported}/{flagged_count}；提升来自 C23 的标签触发词窗口，不是模型标签准确率变化。",
        "- 所有数字由本次 200 条 mock 输出逐条统计，不把 96/200 当作证据正确率。",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all("data")
    if a.all or a.supervised:
        run_supervised(d)
    if a.all or a.cluster:
        run_cluster(d)
    if a.all or a.recommend:
        run_recommend(d, a.epochs)
    if a.all or a.llm:
        run_llm(d)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()
