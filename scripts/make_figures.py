# -*- coding: utf-8 -*-
"""C16：从 C14/C15 的搜索 JSON 与曲线 CSV 生成四张结果图。

只读取报告数据，不修改 search_logreg/search_cluster JSON 或 curves CSV。
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DPI = 160

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "sans-serif"


def load_json(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def read_csv(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / filename
    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        metadata={"Software": "make_figures.py"},
    )
    plt.close(fig)
    return path


def make_logreg_val_curve(search):
    aggregates = search["aggregates"]
    by_pair = defaultdict(list)
    for item in aggregates:
        params = item["params"]
        by_pair[(float(params["lr"]), float(params["l2"]))].append(item)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for (lr, l2) in sorted(by_pair):
        rows = sorted(by_pair[(lr, l2)], key=lambda r: int(r["params"]["epochs"]))
        epochs = [int(r["params"]["epochs"]) for r in rows]
        means = [float(r["val_macro_f1_mean"]) for r in rows]
        stds = [float(r["val_macro_f1_std"]) for r in rows]
        ax.errorbar(
            epochs, means, yerr=stds, marker="o", capsize=3,
            linewidth=1.5, label=f"lr={lr:g}, l2={l2:g}",
        )
    ax.set_title("逻辑回归：验证集 Macro-F1 随 epochs 的变化")
    ax.set_xlabel("epochs（训练轮数）")
    ax.set_ylabel("验证集 Macro-F1 均值")
    ax.set_xticks([200, 400])
    ax.grid(alpha=0.25)
    ax.legend(title="参数组合", fontsize=9, ncol=2)
    fig.tight_layout()
    return save(fig, "logreg_val_curve.png")


def make_logreg_loss(selected, curves):
    params = selected["params"]
    lr, l2, epochs = float(params["lr"]), float(params["l2"]), int(params["epochs"])
    rows = [
        r for r in curves
        if float(r["lr"]) == lr
        and float(r["l2"]) == l2
        and int(r["epochs"]) == epochs
    ]
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append((int(r["epoch"]), float(r["loss"])))
    if len(by_seed) != 3:
        raise ValueError(
            f"selected parameter curve should have 3 seed curves, got {len(by_seed)}"
        )

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for seed in sorted(by_seed):
        points = sorted(by_seed[seed])
        ax.plot(
            [p[0] for p in points], [p[1] for p in points],
            linewidth=1.3, label=f"seed={seed}",
        )
    ax.set_title(
        f"逻辑回归：选定参数（lr={lr:g}, l2={l2:g}, epochs={epochs}）的训练损失"
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("训练损失（sum CE + l2）")
    ax.grid(alpha=0.25)
    ax.legend(title="随机初始化 seed")
    fig.tight_layout()
    return save(fig, "logreg_loss.png")


def make_kmeans_inertia(selected, curves):
    k = int(selected["k"])
    rows = [r for r in curves if int(r["k"]) == k]
    by_seed = defaultdict(list)
    trial_ids = {}
    for r in rows:
        seed = int(r["seed"])
        trial_ids[seed] = r["trial_id"]
        by_seed[seed].append((int(r["iteration"]), float(r["inertia"])))
    if len(by_seed) != 3:
        raise ValueError(f"selected k={k} should have 3 seed curves, got {len(by_seed)}")

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for seed in sorted(by_seed):
        points = sorted(by_seed[seed])
        values = [p[1] for p in points]
        if any(values[i + 1] > values[i] + 1e-9 for i in range(len(values) - 1)):
            raise ValueError(f"inertia curve for trial {trial_ids[seed]} is not non-increasing")
        ax.plot(
            [p[0] for p in points], values,
            marker="o", markersize=3, linewidth=1.3,
            label=f"seed={seed} ({trial_ids[seed]})",
        )
    ax.set_title(f"K-Means：选定 k={k} 下 3 个 seed 的 Inertia 曲线")
    ax.set_xlabel("iteration")
    ax.set_ylabel("Inertia（sum squared distance）")
    ax.grid(alpha=0.25)
    ax.legend(title="随机初始化 seed / trial")
    fig.tight_layout()
    return save(fig, "kmeans_inertia.png")


def make_kmeans_silhouette(search):
    aggregates = sorted(search["aggregates"], key=lambda a: int(a["k"]))
    trials = [t for t in search["trials"] if t["status"] == "ok"]

    ks = [int(a["k"]) for a in aggregates]
    means = [float(a["silhouette_mean"]) for a in aggregates]
    stds = [float(a["silhouette_std"]) for a in aggregates]
    selected_k = int(search["selected"]["k"])
    seeds = sorted({int(t["seed"]) for t in trials})

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.errorbar(
        ks, means, yerr=stds, marker="o", capsize=4,
        linewidth=1.6, color="#1f77b4", label="3 seed 均值 ± 标准差",
    )
    markers = ["s", "^", "D", "v", "P", "X"]
    for idx, seed in enumerate(seeds):
        values = {
            int(t["params"]["k"]): float(t["metrics"]["silhouette"])
            for t in trials if int(t["seed"]) == seed
        }
        xs = [k for k in ks if k in values]
        ys = [values[k] for k in xs]
        ax.scatter(
            xs, ys, marker=markers[idx % len(markers)], s=22, alpha=0.65,
            label=f"seed={seed}",
        )
    ax.axvline(
        selected_k, color="#d62728", linestyle="--", linewidth=1.2,
        label=f"选定 k={selected_k}",
    )
    ax.set_title("K-Means：不同 k 的 Silhouette（均值 ± 标准差与每个 seed）")
    ax.set_xlabel("k（簇数）")
    ax.set_ylabel("Silhouette 均值")
    ax.set_xticks(ks)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return save(fig, "kmeans_silhouette.png")


def main():
    search_logreg = load_json("search_logreg.json")
    search_cluster = load_json("search_cluster.json")
    logreg_curves = read_csv("curves/logreg.csv")
    kmeans_curves = read_csv("curves/kmeans.csv")

    paths = [
        make_logreg_val_curve(search_logreg),
        make_logreg_loss(search_logreg["selected"], logreg_curves),
        make_kmeans_inertia(search_cluster["selected"], kmeans_curves),
        make_kmeans_silhouette(search_cluster),
    ]
    for path in paths:
        print("saved:", path)


if __name__ == "__main__":
    main()
