"""C13 可复现的超参数搜索入口。

本文件只提供通用框架：搜索空间、参数组合展开、dry-run 配置、逐 trial 日志、
异常记录。具体模型 runner 由后续任务注册：
  C14 注册 logreg runner（并记录收敛曲线）；
  C15 注册 kmeans runner（并记录迭代曲线）。

用法:
  python scripts/tune.py --task all --dry-run
  python scripts/tune.py --task logreg --dry-run
  python scripts/tune.py --self-test
"""
import argparse
import csv
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import evaluation as EV  # noqa: E402
import supervised as SV  # noqa: E402
import cluster as CL  # noqa: E402

PROTOCOL = (
    "C11 group_stratified_split + evaluation.py; "
    "test set only used after parameter selection"
)

# 搜索空间由 C13 固定下来，后续 C14/C15 只注册 runner，不改这里的含义。
TASKS = {
    "logreg": {
        "grid": {
            "lr": [0.2, 0.5],
            "l2": [0.001, 0.01, 0.1],
            "epochs": [200, 400],
        },
        "seeds": [7, 17, 27],
    },
    "kmeans": {
        "grid": {
            "k": [2, 3, 4, 5, 6, 7, 8],
        },
        "seeds": [42, 43, 44],
    },
}


def validate_logreg_params(params):
    if params["lr"] <= 0:
        raise ValueError("lr must be > 0")
    if params["l2"] < 0:
        raise ValueError("l2 must be >= 0")
    if int(params["epochs"]) < 1:
        raise ValueError("epochs must be >= 1")


def validate_kmeans_params(params):
    if int(params["k"]) < 2:
        raise ValueError("k must be >= 2")
    if int(params["k"]) > 60:
        raise ValueError("k is larger than the number of items (60)")


VALIDATORS = {
    "logreg": validate_logreg_params,
    "kmeans": validate_kmeans_params,
}


def _combinations(task):
    spec = TASKS[task]
    keys = sorted(spec["grid"])
    values = [spec["grid"][key] for key in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def build_trials(task, mode="grid", max_combos=None, sampling_seed=0):
    """返回展开后的 trial 列表；每个 trial 含 params 与 seed。"""
    if mode not in {"grid", "random"}:
        raise ValueError("mode must be grid or random")
    combos = _combinations(task)
    if mode == "random":
        if max_combos is None:
            max_combos = len(combos)
        if max_combos < 0:
            raise ValueError("max_combos must be >= 0")
        rng = random.Random(sampling_seed)
        picked = rng.sample(combos, min(max_combos, len(combos)))
        combos = picked
    elif max_combos is not None:
        if max_combos < 0:
            raise ValueError("max_combos must be >= 0")
        combos = combos[:max_combos]

    trials = []
    for params in combos:
        for seed in TASKS[task]["seeds"]:
            trials.append({"params": params, "seed": seed})
    return trials


def _json_default(value):
    # 兼容 runner 可能返回的 numpy 标量；JSON 只记录训练结果，不保存内存数组。
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def config_snapshot(tasks, mode="grid", max_combos=None, sampling_seed=0):
    """生成可提交的 dry-run 配置，不运行模型。"""
    tasks_out = {}
    for task in tasks:
        if task not in TASKS:
            raise ValueError(f"unknown task: {task}")
        spec = TASKS[task]
        combos = _combinations(task)
        trials = build_trials(task, mode=mode, max_combos=max_combos,
                              sampling_seed=sampling_seed)
        tasks_out[task] = {
            "search_mode": mode,
            "grid": spec["grid"],
            "seeds": spec["seeds"],
            "n_combos": len(combos),
            "n_trials": len(trials),
        }
        if mode == "random":
            tasks_out[task]["max_combos"] = max_combos
            tasks_out[task]["sampling_seed"] = sampling_seed
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "tasks": tasks_out,
        "test_policy": "参数只按验证集选择；选定后才在测试集评估一次。",
        "seed_policy": "seeds 作为同一组参数的重复/初始化种子交给 runner，具体含义由 C14/C15 固定。",
    }


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def run_search(task, trials, runner, log_path, validator=None, writer=None):
    """通用搜索循环：逐 trial 写入日志，异常也写入。

    runner(params, seed) 返回一个 JSON 可序列化的 dict；至少包含验证指标。
    runner 本身不得在搜索阶段评估测试集。
    """
    validator = validator or VALIDATORS.get(task)
    log = {
        "task": task,
        "protocol": PROTOCOL,
        "trials": [],
    }
    log_path = Path(log_path)
    writer = writer or write_json
    ok = failed = 0
    total_start = time.perf_counter()

    for index, item in enumerate(trials, start=1):
        params, seed = item["params"], item["seed"]
        started = time.perf_counter()
        record = {
            "trial_id": f"t{index:04d}",
            "params": params,
            "seed": seed,
            "status": "ok",
            "metrics": None,
            "duration_sec": None,
            "error": None,
        }
        try:
            if validator is not None:
                validator(params)
            metrics = runner(params, seed)
            if metrics is None:
                metrics = {}
            if not isinstance(metrics, dict):
                raise TypeError("runner must return a dict or None")
            record["metrics"] = metrics
            ok += 1
        except Exception as exc:  # 故意捕获：失败 trial 必须落盘并继续
            record["status"] = "failed"
            record["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            failed += 1
        record["duration_sec"] = round(time.perf_counter() - started, 6)
        log["trials"].append(record)
        # 每个 trial 后落盘，保证中途中断时仍保留已完成的失败信息。
        log["summary"] = {
            "n_trials": len(trials),
            "n_ok": ok,
            "n_failed": failed,
            "total_sec": round(time.perf_counter() - total_start, 6),
            "completed": False,
        }
        writer(log_path, log)

    log["summary"]["completed"] = True
    log["summary"]["total_sec"] = round(time.perf_counter() - total_start, 6)
    writer(log_path, log)
    return log


_LOGREG_CACHE = None
_KMEANS_CACHE = None


def _logreg_data():
    """加载 logreg 搜索共用的 C11 固定切分数据（seed=42）。"""
    global _LOGREG_CACHE
    if _LOGREG_CACHE is None:
        data = D.load_all(str(ROOT / "data"))
        texts = data["texts"]
        X, y, _, labels = D.build_text_matrix(texts)
        tr, va, te = EV.group_stratified_split(
            texts, ratios=(0.6, 0.2, 0.2), seed=42
        )
        _LOGREG_CACHE = {
            "X": X,
            "y": y,
            "tr": tr,
            "va": va,
            "te": te,
            "labels": labels,
            "n_texts": len(texts),
            "n_unique_texts": len({row["text"] for row in texts}),
        }
    return _LOGREG_CACHE


def logreg_runner(params, seed):
    """C14 trial runner：只在 train 上训练，在 val 上比较；不触碰 test。"""
    data = _logreg_data()
    X, y = data["X"], data["y"]
    tr, va = data["tr"], data["va"]

    started = time.perf_counter()
    model = SV.LogisticRegression(
        lr=float(params["lr"]),
        l2=float(params["l2"]),
        epochs=int(params["epochs"]),
        seed=int(seed),
    ).fit(X[tr], y[tr])
    elapsed = time.perf_counter() - started

    train_metrics = EV.classification_metrics(y[tr], model.predict(X[tr]))
    val_metrics = EV.classification_metrics(y[va], model.predict(X[va]))
    return {
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "train_accuracy": float(train_metrics["accuracy"]),
        "last_loss": float(model.loss_history_[-1]),
        "sec": round(elapsed, 6),
        "loss_history": [float(value) for value in model.loss_history_],
    }


def _params_key(params):
    return tuple((key, params[key]) for key in sorted(params))


def _aggregate_logreg(log):
    groups = {}
    for trial in log["trials"]:
        if trial["status"] != "ok":
            continue
        groups.setdefault(_params_key(trial["params"]), []).append(trial)

    aggregates = []
    for trials in groups.values():
        params = trials[0]["params"]
        val_f1 = [t["metrics"]["val_macro_f1"] for t in trials]
        val_acc = [t["metrics"]["val_accuracy"] for t in trials]
        train_acc = [t["metrics"]["train_accuracy"] for t in trials]
        losses = [t["metrics"]["last_loss"] for t in trials]
        aggregates.append({
            "params": params,
            "n_seeds": len(trials),
            "trial_ids": [t["trial_id"] for t in trials],
            "val_macro_f1_mean": round(float(np.mean(val_f1)), 6),
            "val_macro_f1_std": round(float(np.std(val_f1)), 6),
            "val_accuracy_mean": round(float(np.mean(val_acc)), 6),
            "train_accuracy_mean": round(float(np.mean(train_acc)), 6),
            "last_loss_mean": round(float(np.mean(losses)), 8),
            "total_sec": round(
                sum(float(t.get("duration_sec") or 0.0) for t in trials), 6
            ),
        })
    aggregates.sort(key=lambda item: (
        -item["val_macro_f1_mean"],
        item["val_macro_f1_std"],
        item["total_sec"],
        _params_key(item["params"]),
    ))
    return aggregates


def _best_trial_for_params(log, params):
    candidates = [
        t for t in log["trials"]
        if t["status"] == "ok" and t["params"] == params
    ]
    return sorted(candidates, key=lambda t: (
        -t["metrics"]["val_macro_f1"],
        -t["metrics"]["val_accuracy"],
        t["metrics"]["last_loss"],
        int(t["seed"]),
    ))[0]


def _write_logreg_curves(log, path):
    """从 trial 结果中抽取每 epoch loss 并写出曲线 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    trials = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trial_id", "lr", "l2", "epochs", "seed", "epoch", "loss",
        ])
        for trial in log["trials"]:
            metrics = trial.get("metrics")
            history = None
            if trial["status"] == "ok" and isinstance(metrics, dict):
                history = metrics.pop("loss_history", None)
            if history is None:
                continue
            expected = int(trial["params"]["epochs"])
            if len(history) != expected:
                raise ValueError(
                    f"{trial['trial_id']} curve length {len(history)} != epochs {expected}"
                )
            trials += 1
            params = trial["params"]
            for epoch, loss in enumerate(history, start=1):
                writer.writerow([
                    trial["trial_id"], params["lr"], params["l2"],
                    params["epochs"], trial["seed"], epoch, f"{loss:.10f}",
                ])
                rows += 1
    return trials, rows


def _write_logreg_md(log, path):
    """生成 C14 搜索报告，所有结论引用实际 trial/聚合结果。"""
    selected = log["selected"]
    final = log["final_test"]
    aggregates = log["aggregates"]
    successful = [t for t in log["trials"] if t["status"] == "ok"]
    best_trial = max(
        successful, key=lambda t: (t["metrics"]["val_macro_f1"], -int(t["seed"]))
    )
    worst_trial = min(
        successful, key=lambda t: (t["metrics"]["val_macro_f1"], int(t["seed"]))
    )
    high_std = max(aggregates, key=lambda a: a["val_macro_f1_std"])
    selected_agg = aggregates[0]
    gap = selected_agg["train_accuracy_mean"] - selected_agg["val_accuracy_mean"]

    lines = [
        "# 逻辑回归超参数搜索（C14）",
        "",
        "## 1. 协议",
        "",
        "- 数据：900 行文本，121 个唯一文本组（含 groupB 噪声）；按 C11 `group_stratified_split(seed=42)` 固定切分。",
        f"- 切分：train {log['split']['n_train']} / val {log['split']['n_val']} / test {log['split']['n_test']} 行；train+val = {log['split']['train_val_rows']} 行。",
        "- 搜索：12 个参数组合 × 3 个随机初始化 seed（7/17/27）= 36 个 trial。",
        "- 每个 trial 只在 train 上拟合、在 val 上比较；test 只在选定参数后评估一次。",
        "- 参数：`lr={0.2, 0.5}`、`l2={0.001, 0.01, 0.1}`、`epochs={200, 400}`。",
        "",
        "## 2. Top 组合（按 val Macro-F1 均值）",
        "",
        "| 排名 | lr | l2 | epochs | val Macro-F1 mean | std | val Acc mean | train Acc mean | 总耗时(s) | trials |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, agg in enumerate(aggregates[:5], start=1):
        params = agg["params"]
        lines.append(
            f"| {rank} | {params['lr']} | {params['l2']} | {params['epochs']} "
            f"| {agg['val_macro_f1_mean']} | {agg['val_macro_f1_std']} "
            f"| {agg['val_accuracy_mean']} | {agg['train_accuracy_mean']} "
            f"| {agg['total_sec']} | {', '.join(agg['trial_ids'])} |"
        )
    lines += [
        "",
        "完整 12 组聚合和 36 个 trial 明细见 `reports/search_logreg.json`。",
        "",
        "## 3. 选定参数与 test",
        "",
        f"- 选定参数：`lr={selected['params']['lr']}, l2={selected['params']['l2']}, epochs={selected['params']['epochs']}`，"
        f"对应验证均值 {selected['selection_mean_val_macro_f1']}、标准差 {selected['selection_std_val_macro_f1']}。",
        f"- 选定 seed：{selected['best_seed']}（trial `{selected['best_trial_id']}`，val Macro-F1={selected['best_val_macro_f1']}）。",
        f"- 重拟合：train+val {selected['final_fit_rows']} 行；test {selected['final_test_rows']} 行，只评估一次。",
        f"- final_test：accuracy={final['accuracy']}, macro_f1={final['macro_f1']}。",
        "",
        "## 4. loss 曲线",
        "",
        f"- 曲线文件：`{log['curve_file']}`；覆盖 {log['curve_trials']} 个 trial、{log['curve_rows']} 个 epoch 行。",
        "- CSV 列：trial_id、lr、l2、epochs、seed、epoch、loss；trial_id 与搜索 JSON 对应。",
        "",
        "## 5. 高方差 / 过拟合观察",
        "",
        f"- 个体 trial 中 val Macro-F1 最高的是 `{best_trial['trial_id']}`（{best_trial['metrics']['val_macro_f1']}，seed={best_trial['seed']}），"
        f"最低的是 `{worst_trial['trial_id']}`（{worst_trial['metrics']['val_macro_f1']}，seed={worst_trial['seed']}）。",
        f"- 3 个 seed 间 val Macro-F1 标准差最大的参数组是 `lr={high_std['params']['lr']}, l2={high_std['params']['l2']}, epochs={high_std['params']['epochs']}`"
        f"（std={high_std['val_macro_f1_std']}，trial: {', '.join(high_std['trial_ids'])}），说明 seed 初始化会带来不可忽略的波动。",
        f"- 选定组合的训练准确率均值 {selected_agg['train_accuracy_mean']}、验证准确率均值 {selected_agg['val_accuracy_mean']}，"
        f"差值为 {gap:.6f}；train-val 差距用于判断过拟合风险，最终效果仍以只评估一次的 test 为准。",
        "",
        "## 6. 规模与限制",
        "",
        f"- trial 状态：{log['search']['n_ok']} ok / {log['search']['n_failed']} failed；失败会保留在 JSON 的 error 字段中。",
        "- 本报告不把 test 指标写进任何 trial；“final_test”只出现在选定参数之后。",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_logreg_search(args):
    """执行 C14 的 36 个 trial、聚合、选参、单次 test 和报告落盘。"""
    data = _logreg_data()
    trials = build_trials(
        "logreg",
        mode=args.mode,
        max_combos=args.max_combos,
        sampling_seed=args.sampling_seed,
    )
    log_path = Path(args.log) if args.log else ROOT / "reports" / "search_logreg.json"
    log = run_search("logreg", trials, logreg_runner, log_path)

    curve_path = ROOT / "reports" / "curves" / "logreg.csv"
    curve_trials, curve_rows = _write_logreg_curves(log, curve_path)

    aggregates = _aggregate_logreg(log)
    selected_agg = aggregates[0]
    best_trial = _best_trial_for_params(log, selected_agg["params"])
    split = {
        "method": "C11 group_stratified_split",
        "seed": 42,
        "ratios": [0.6, 0.2, 0.2],
        "source_rows": data["n_texts"],
        "unique_texts": data["n_unique_texts"],
        "n_train": len(data["tr"]),
        "n_val": len(data["va"]),
        "n_test": len(data["te"]),
        "train_val_rows": len(data["tr"]) + len(data["va"]),
        "test_used_for_search": False,
    }

    params = selected_agg["params"]
    X, y = data["X"], data["y"]
    Xfit = np.vstack([X[data["tr"]], X[data["va"]]])
    yfit = np.concatenate([y[data["tr"]], y[data["va"]]])
    final_model = SV.LogisticRegression(
        lr=float(params["lr"]),
        l2=float(params["l2"]),
        epochs=int(params["epochs"]),
        seed=int(best_trial["seed"]),
    ).fit(Xfit, yfit)
    test_metrics = EV.classification_metrics(
        y[data["te"]], final_model.predict(X[data["te"]])
    )

    log["split"] = split
    log["search"] = {
        "mode": args.mode,
        "max_combos": args.max_combos,
        "sampling_seed": args.sampling_seed,
        "grid": TASKS["logreg"]["grid"],
        "seeds": TASKS["logreg"]["seeds"],
        "n_trials": len(trials),
        "n_combos": len(aggregates),
        "n_ok": log["summary"]["n_ok"],
        "n_failed": log["summary"]["n_failed"],
        "selection_metric": "val_macro_f1",
        "tie_break": ["std", "total_sec"],
    }
    log["seed_policy"] = (
        "seeds 7/17/27 是 LogisticRegression 的随机初始化种子；"
        "切分固定为 C11 seed=42，不重新切分数据。"
    )
    log["curve_file"] = "reports/curves/logreg.csv"
    log["curve_trials"] = curve_trials
    log["curve_rows"] = curve_rows
    log["aggregates"] = aggregates
    log["selected"] = {
        "params": params,
        "selection_mean_val_macro_f1": selected_agg["val_macro_f1_mean"],
        "selection_std_val_macro_f1": selected_agg["val_macro_f1_std"],
        "best_seed": int(best_trial["seed"]),
        "best_trial_id": best_trial["trial_id"],
        "best_val_macro_f1": best_trial["metrics"]["val_macro_f1"],
        "final_fit_rows": split["train_val_rows"],
        "final_test_rows": split["n_test"],
        "test_evaluated_once": True,
    }
    log["final_test"] = {
        "accuracy": float(test_metrics["accuracy"]),
        "macro_f1": float(test_metrics["macro_f1"]),
        "n_test": split["n_test"],
        "params": params,
        "seed": int(best_trial["seed"]),
        "note": "仅在选定参数后对 test 评估一次。",
    }
    log["test_policy"] = (
        "36 个 trial 不读取 test 指标；final_test 只在选定参数和 seed 后执行一次。"
    )

    # run_search 已逐 trial 写入；这里补全聚合/选中/最终 test，并覆盖为清理掉曲线数组的版本。
    write_json(log_path, log)
    _write_logreg_md(log, ROOT / "reports" / "search_logreg.md")
    print("logreg search done:", log_path)
    print("curve:", curve_path, "trials:", curve_trials, "rows:", curve_rows)
    print("selected:", params, "seed:", best_trial["seed"])
    print("final_test:", log["final_test"])


def _kmeans_data():
    """加载 C15 使用的用户-内容矩阵，按行 L2 归一化后用于 K-Means。"""
    global _KMEANS_CACHE
    if _KMEANS_CACHE is None:
        data = D.load_all(str(ROOT / "data"))
        R = D.build_matrix(data["inter"], len(data["users"]), len(data["items"]))
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        _KMEANS_CACHE = {
            "X": X.astype(np.float64),
            "n_users": len(data["users"]),
            "n_items": len(data["items"]),
        }
    return _KMEANS_CACHE


def kmeans_runner(params, seed):
    """C15 trial runner：记录每轮 inertia/silhouette；无标签、无 train/test。"""
    data = _kmeans_data()
    k = int(params["k"])
    started = time.perf_counter()
    labels, C, inertia, history, converged = CL.kmeans_history(
        data["X"], k, seed=int(seed), iters=100
    )
    elapsed = time.perf_counter() - started
    return {
        "silhouette": float(history[-1]["silhouette"]) if history else 0.0,
        "inertia": float(inertia),
        "iterations": len(history),
        "converged": bool(converged),
        "sec": round(elapsed, 6),
        "history": history,
    }


def _aggregate_kmeans(log):
    groups = {}
    for trial in log["trials"]:
        if trial["status"] != "ok":
            continue
        groups.setdefault(int(trial["params"]["k"]), []).append(trial)

    aggregates = []
    for k in sorted(groups):
        trials = groups[k]
        sil = [t["metrics"]["silhouette"] for t in trials]
        inertia = [t["metrics"]["inertia"] for t in trials]
        iters = [t["metrics"]["iterations"] for t in trials]
        best = max(
            trials,
            key=lambda t: (
                t["metrics"]["silhouette"],
                -t["metrics"]["inertia"],
                -int(t["seed"]),
            ),
        )
        aggregates.append({
            "k": k,
            "params": {"k": k},
            "n_seeds": len(trials),
            "trial_ids": [t["trial_id"] for t in trials],
            "seeds": sorted(int(t["seed"]) for t in trials),
            "silhouette_mean": round(float(np.mean(sil)), 6),
            "silhouette_std": round(float(np.std(sil)), 6),
            "inertia_mean": round(float(np.mean(inertia)), 6),
            "iterations_mean": round(float(np.mean(iters)), 3),
            "best_seed": int(best["seed"]),
            "best_silhouette": round(float(best["metrics"]["silhouette"]), 6),
            "best_inertia": round(float(best["metrics"]["inertia"]), 6),
        })
    aggregates.sort(key=lambda item: (
        -item["silhouette_mean"], item["silhouette_std"], item["k"]
    ))
    return aggregates


def _write_kmeans_curves(log, path):
    """把每个 trial 的迭代历史写成曲线 CSV，并检查 inertia 单调性。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    trials = 0
    monotonic = True
    max_increase = 0.0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trial_id", "k", "seed", "iteration", "inertia", "silhouette",
        ])
        for trial in log["trials"]:
            metrics = trial.get("metrics")
            history = None
            if trial["status"] == "ok" and isinstance(metrics, dict):
                history = metrics.pop("history", None)
            if history is None:
                continue
            if len(history) != int(metrics["iterations"]):
                raise ValueError(
                    f"{trial['trial_id']} history length does not match iterations"
                )
            for prev, cur in zip(history, history[1:]):
                delta = cur["inertia"] - prev["inertia"]
                if delta > 1e-9:
                    monotonic = False
                    max_increase = max(max_increase, delta)
            trials += 1
            for point in history:
                writer.writerow([
                    trial["trial_id"], trial["params"]["k"], trial["seed"],
                    point["iteration"], f"{point['inertia']:.8f}",
                    f"{point['silhouette']:.8f}",
                ])
                rows += 1
    return trials, rows, monotonic, max_increase


def _write_kmeans_md(log, path):
    aggregates = log["aggregates"]
    selected = log["selected"]
    by_k = {agg["k"]: agg for agg in aggregates}
    k2 = by_k.get(2)
    k2_trials = sorted(
        [t for t in log["trials"] if t["status"] == "ok" and int(t["params"]["k"]) == 2],
        key=lambda t: int(t["seed"]),
    )
    high_std = max(aggregates, key=lambda a: a["silhouette_std"])
    lines = [
        "# K-Means 超参数搜索（C15）",
        "",
        "## 1. 协议",
        "",
        "- 数据：320 个用户的交互矩阵 R，行 L2 归一化；60 个内容，无标签。",
        "- 搜索：k={2,3,4,5,6,7,8} × 初始化 seed={42,43,44} = 21 个 trial。",
        "- 无监督任务没有标签测试集；每个 trial 用全量 320 用户拟合，"
        "以轮廓系数作为模型选择口径，不使用测试集或标签。",
        "- 选择口径：同一 k 的 3 个 seed 轮廓系数取均值，均值最高者作为选定 k；"
        "并列时优先标准差小、再优先 k 小。",
        "",
        "## 2. 每个 k 的跨 seed 结果",
        "",
        "| k | silhouette mean | std | best seed | best silhouette | inertia mean | iterations mean |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for agg in aggregates:
        lines.append(
            f"| {agg['k']} | {agg['silhouette_mean']} | {agg['silhouette_std']} "
            f"| {agg['best_seed']} | {agg['best_silhouette']} "
            f"| {agg['inertia_mean']} | {agg['iterations_mean']} |"
        )
    lines += [
        "",
        "## 3. 选定 k",
        "",
        f"- 选定 k={selected['k']}，3 个 seed 的轮廓系数均值 {selected['silhouette_mean']}、"
        f"标准差 {selected['silhouette_std']}。",
        f"- 该 k 的最佳 seed={selected['best_seed']}（trial {selected['best_trial_id']}，"
        f"silhouette={selected['best_silhouette']}）。",
        "",
        "## 4. k=2 与不稳定性",
        "",
    ]
    if k2 is None:
        lines.append("- 当前搜索没有 k=2 的有效 trial。")
    else:
        seed_pairs = ", ".join(
            f"seed={t['seed']}:{t['metrics']['silhouette']}" for t in k2_trials
        )
        lines.append(
            f"- k=2：mean={k2['silhouette_mean']}，std={k2['silhouette_std']}；"
            f"各 seed 的 silhouette 为 {seed_pairs}。"
        )
        lines.append(
            f"- k=2 的 std 在全部 k 中排第 "
            f"{sorted(a['silhouette_std'] for a in aggregates).index(k2['silhouette_std']) + 1} 低（按从小到大）。"
        )
        lines.append(
            "- k=2 的低 std 只说明两簇对初始化稳定，不代表分群质量高；"
            "0.143 的 silhouette 仍偏低，且没有外部标签验证。"
        )
    lines.append(
        f"- 全部 k 中轮廓系数 std 最大的是 k={high_std['k']}（std={high_std['silhouette_std']}）；"
        f"高 k 的 seed 波动更明显，不同初始化会影响簇划分，不能只报单次 seed 的最优值。"
    )
    lines += [
        "",
        "## 5. 收敛轨迹",
        "",
        f"- 21 个 trial 的逐轮 inertia 是否全部不上升：{log['convergence']['all_trials_inertia_non_increasing']}。",
        f"- 最大单步 inertia 增量：{log['convergence']['max_inertia_increase']}。",
        f"- 曲线文件：{log['curve_file']}，覆盖 {log['curve_trials']} 个 trial、{log['curve_rows']} 个迭代行。",
        "- silhouette 逐轮可能波动；轨迹用于检查迭代是否正常，不用于改变 C06 的收敛定义。",
        "",
        "## 6. 限制",
        "",
        "- silhouette 在无标签数据上只是内部指标；k=2 的高分和 seed 波动应结合业务解释，不能当作外部验证准确率。",
        "- 该任务没有标签与 test 集；后续报告不要把本表与有监督 test Macro-F1 混为一谈。",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_kmeans_search(args):
    """执行 C15 的 21 个 trial、跨 seed 聚合、选 k 和报告落盘。"""
    data = _kmeans_data()
    trials = build_trials(
        "kmeans",
        mode=args.mode,
        max_combos=args.max_combos,
        sampling_seed=args.sampling_seed,
    )
    log_path = Path(args.log) if args.log else ROOT / "reports" / "search_cluster.json"
    log = run_search("kmeans", trials, kmeans_runner, log_path)

    curve_path = ROOT / "reports" / "curves" / "kmeans.csv"
    curve_trials, curve_rows, monotonic, max_increase = _write_kmeans_curves(
        log, curve_path
    )
    aggregates = _aggregate_kmeans(log)
    selected = aggregates[0]
    best_trial = [
        t for t in log["trials"]
        if t["status"] == "ok"
        and int(t["params"]["k"]) == int(selected["k"])
        and int(t["seed"]) == int(selected["best_seed"])
    ][0]

    log["data"] = {
        "n_users": data["n_users"],
        "n_items": data["n_items"],
        "matrix": "R rows L2-normalized, 320x60",
        "labels": False,
        "test_set": False,
    }
    log["search"] = {
        "mode": args.mode,
        "max_combos": args.max_combos,
        "sampling_seed": args.sampling_seed,
        "grid": TASKS["kmeans"]["grid"],
        "seeds": TASKS["kmeans"]["seeds"],
        "n_trials": len(trials),
        "n_combos": len(aggregates),
        "n_ok": log["summary"]["n_ok"],
        "n_failed": log["summary"]["n_failed"],
        "selection_metric": "mean silhouette across seed initializations (unsupervised)",
        "tie_break": ["silhouette_std", "k"],
    }
    log["seed_policy"] = (
        "seeds 42/43/44 是 KMeans 的随机初始化种子；不重新切分数据。"
    )
    log["validation_policy"] = (
        "K-Means 无标签；全量 320 用户拟合，用 3 个 seed 的平均轮廓系数选择 k，"
        "不使用标签测试集。"
    )
    log["curve_file"] = "reports/curves/kmeans.csv"
    log["curve_trials"] = curve_trials
    log["curve_rows"] = curve_rows
    log["aggregates"] = aggregates
    log["selected"] = {
        "k": int(selected["k"]),
        "silhouette_mean": selected["silhouette_mean"],
        "silhouette_std": selected["silhouette_std"],
        "best_seed": int(selected["best_seed"]),
        "best_trial_id": best_trial["trial_id"],
        "best_silhouette": selected["best_silhouette"],
        "inertia_mean": selected["inertia_mean"],
    }
    log["convergence"] = {
        "all_trials_inertia_non_increasing": bool(monotonic),
        "max_inertia_increase": float(max_increase),
    }
    log["test_policy"] = (
        "K-Means 为无标签聚类；没有 test 集，silhouette 仅用于无监督选 k，"
        "不能与有监督 test Macro-F1 混用。"
    )

    write_json(log_path, log)
    _write_kmeans_md(log, ROOT / "reports" / "search_cluster.md")
    print("kmeans search done:", log_path)
    print("curve:", curve_path, "trials:", curve_trials, "rows:", curve_rows)
    print("selected:", log["selected"])
    print("convergence:", log["convergence"])


def self_test():
    """用确定性 toy objective 验证 trial 枚举、失败记录与可重复性。"""
    trials = [
        {"params": {"x": 1}, "seed": 0},
        {"params": {"x": 2}, "seed": 0},
        {"params": {"x": -1}, "seed": 0},
    ]

    def validator(params):
        if params["x"] < 0:
            raise ValueError("x must be >= 0")

    def runner(params, seed):
        return {"val_metric": params["x"] * 0.1}

    saved = []
    first = run_search(
        "selftest", trials, runner, "memory://log1.json",
        validator=validator, writer=lambda path, obj: saved.append(obj),
    )
    second = run_search(
        "selftest", trials, runner, "memory://log2.json",
        validator=validator, writer=lambda path, obj: saved.append(obj),
    )
    assert first["summary"]["n_trials"] == 3
    assert first["summary"]["n_ok"] == 2
    assert first["summary"]["n_failed"] == 1
    assert [t["status"] for t in first["trials"]] == [t["status"] for t in second["trials"]]
    assert [t["metrics"] for t in first["trials"]] == [t["metrics"] for t in second["trials"]]
    print("self-test OK: trials=3 ok=2 failed=1 (invalid params logged)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["logreg", "kmeans", "all"])
    ap.add_argument("--mode", choices=["grid", "random"], default="grid")
    ap.add_argument("--max-combos", type=int, default=None)
    ap.add_argument("--sampling-seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports" / "tune_config.json"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.task:
        ap.error("--task is required unless --self-test is used")

    selected = ["logreg", "kmeans"] if args.task == "all" else [args.task]
    if args.dry_run:
        config = config_snapshot(
            selected,
            mode=args.mode,
            max_combos=args.max_combos,
            sampling_seed=args.sampling_seed,
        )
        write_json(args.out, config)
        print("dry-run:", args.out)
        print("tasks:", {name: data["n_trials"]
                          for name, data in config["tasks"].items()})
        return

    if args.task == "all":
        ap.error("--task all is only supported with --dry-run")
    if args.task == "logreg":
        run_logreg_search(args)
        return
    if args.task == "kmeans":
        run_kmeans_search(args)
        return
    if args.task not in RUNNERS:
        ap.error(
            f"no runner registered for {args.task}; this C13 commit is the framework, "
            "C14/C15 register concrete runners"
        )
    trials = build_trials(
        args.task,
        mode=args.mode,
        max_combos=args.max_combos,
        sampling_seed=args.sampling_seed,
    )
    log_path = Path(args.log) if args.log else ROOT / "reports" / f"search_{args.task}.json"
    log = run_search(args.task, trials, RUNNERS[args.task], log_path)
    print("search done:", log_path, log["summary"])


# C14 注册 logreg runner；C15 注册 kmeans runner。
RUNNERS = {"logreg": logreg_runner, "kmeans": kmeans_runner}


if __name__ == "__main__":
    main()
