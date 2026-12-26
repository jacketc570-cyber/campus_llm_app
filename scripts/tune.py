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
import itertools
import json
import random
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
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


# 由 C14/C15 填充；当前故意保持为空，避免 C13 提前跑模型。
RUNNERS = {}


if __name__ == "__main__":
    main()
