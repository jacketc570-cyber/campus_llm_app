#!/usr/bin/env python
"""C37 一键复现离线实验、生成结果清单与运行日志。

用法（在仓库根目录，先安装 requirements-dev.txt）：
    python scripts/reproduce.py

输出：
    reports/manifest.json   结构化运行清单与输出文件 SHA256
    reports/reproduce.log   完整命令行输出

默认流程只做离线复现：数据审计、标签审计、超参数搜索、训练/推荐/LLM 实验、
冷启动对比、图表和 unittest。性能基准需要先启动 uvicorn 服务，作为可选步骤
单独运行 scripts/bench_api.py，不包含在这里，避免一键流程偷偷启动网络服务。
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA_DIR = ROOT / "data"
MANIFEST_PATH = REPORTS / "manifest.json"
LOG_PATH = REPORTS / "reproduce.log"


def _file_record(relative_path):
    path = ROOT / relative_path
    record = {"path": Path(relative_path).as_posix(), "exists": path.exists()}
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
        record["bytes"] = path.stat().st_size
    else:
        record["sha256"] = None
        record["bytes"] = None
    return record


def _read_repo_git():
    """只读 .git 文件读取 SHA，不依赖 git 命令或个人路径。"""
    git_path = ROOT / ".git"
    if not git_path.exists():
        return {"branch": None, "commit": None}
    if git_path.is_file():
        line = git_path.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir:"):
            return {"branch": None, "commit": None}
        git_dir = (ROOT / line.split(":", 1)[1].strip()).resolve()
    else:
        git_dir = git_path
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return {"branch": None, "commit": head}
    ref = head[5:].strip()
    branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else None
    ref_file = git_dir / ref
    commit = None
    if ref_file.exists():
        commit = ref_file.read_text(encoding="utf-8").strip()
    else:
        packed = git_dir / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    commit = parts[0]
                    break
    return {"branch": branch, "commit": commit}


def _package_versions():
    versions = {}
    for name in (
        "numpy", "matplotlib", "fastapi", "uvicorn", "starlette", "httpx",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _environment():
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": _package_versions(),
    }


def _step(step_id, title, args, seeds, seed_note, outputs, source_report=None):
    return {
        "id": step_id,
        "title": title,
        "args": list(args),
        "command": "python " + " ".join(str(arg) for arg in args),
        "seeds": seeds,
        "seed_note": seed_note,
        "expected_outputs": [Path(path).as_posix() for path in outputs],
        "source_report": source_report,
    }


def build_steps():
    return [
        _step(
            "data_audit",
            "数据审计",
            [
                "scripts/audit_data.py", "--data", "data", "--out", "reports",
            ],
            {"data_generation_seed": 20260101},
            "审计读取固定 data/；数据生成 seed 为 20260101。",
            ["reports/data_audit.json", "reports/data_audit.md"],
            "reports/data_audit.json",
        ),
        _step(
            "label_audit",
            "标签审计",
            ["scripts/audit_labels.py"],
            {"split_seed": 7},
            "标签审计的 train/test 切分 seed=7。",
            ["reports/label_audit.csv"],
            "reports/label_audit.csv",
        ),
        _step(
            "tune_logreg",
            "LogisticRegression 超参数搜索",
            [
                "scripts/tune.py", "--task", "logreg", "--mode", "grid",
                "--sampling-seed", "0",
            ],
            {
                "search_seeds": [7, 17, 27],
                "split_seed": 42,
                "sampling_seed": 0,
            },
            "搜索内部 seed=7/17/27；数据切分 seed=42，采样 seed=0。",
            [
                "reports/search_logreg.json",
                "reports/search_logreg.md",
                "reports/curves/logreg.csv",
            ],
            "reports/search_logreg.json",
        ),
        _step(
            "tune_kmeans",
            "K-Means 超参数搜索",
            [
                "scripts/tune.py", "--task", "kmeans", "--mode", "grid",
                "--sampling-seed", "0",
            ],
            {"search_seeds": [42, 43, 44], "sampling_seed": 0},
            "K-Means 初始化 seed=42/43/44，采样 seed=0。",
            [
                "reports/search_cluster.json",
                "reports/search_cluster.md",
                "reports/curves/kmeans.csv",
            ],
            "reports/search_cluster.json",
        ),
        _step(
            "train_all",
            "有监督、聚类、推荐和 LLM 评估",
            ["ml/train.py", "--all", "--epochs", "40"],
            {
                "supervised_split_seed": 42,
                "cluster_seed": 42,
                "recommend_holdout_seed": 42,
                "mf_seed": 42,
                "socialmf_seed": 42,
                "epochs": 40,
            },
            "训练入口固定上述 seed；LLM 默认离线 mock/offline-mock。",
            [
                "reports/supervised.json", "reports/supervised.md",
                "reports/cluster.json", "reports/cluster.md",
                "reports/recommend.json", "reports/recommend.md",
                "reports/llm.json", "reports/llm.md",
                "reports/llm_compare.json", "reports/llm_compare.md",
            ],
            "reports/recommend.json / reports/llm_compare.json",
        ),
        _step(
            "analyze_coldstart",
            "冷启动基线与推荐对比分析",
            ["scripts/analyze_coldstart.py", "--mode", "all"],
            {
                "outer_split_seed": 42,
                "inner_validation_seed": 43,
                "mf_seed": 42,
                "socialmf_seed": 42,
                "epochs": 40,
            },
            "外层留出 seed=42，内层验证 seed=43；模型 seed=42，epochs=40。",
            [
                "reports/coldstart_before.json",
                "reports/coldstart_before.md",
                "reports/recommend_compare.json",
                "reports/recommend_compare.md",
            ],
            "reports/recommend_compare.json",
        ),
        _step(
            "make_figures",
            "从搜索结果生成四张图",
            ["scripts/make_figures.py"],
            {},
            "只读搜索 JSON/CSV 和固定 matplotlib 配置，不做随机初始化。",
            [
                "reports/figures/logreg_val_curve.png",
                "reports/figures/logreg_loss.png",
                "reports/figures/kmeans_inertia.png",
                "reports/figures/kmeans_silhouette.png",
            ],
            "reports/search_logreg.json / reports/search_cluster.json",
        ),
        _step(
            "unittest",
            "全量 unittest 回归",
            ["-m", "unittest", "discover", "-s", "tests", "-v"],
            {},
            "测试使用各自显式固定种子；无外部网络调用。",
            [],
            None,
        ),
    ]


def _header(lines):
    return "\n".join(lines) + "\n"


def _sanitize_log(path):
    """去掉日志里的本机绝对仓库路径，清单保持相对路径口径。"""
    text = path.read_text(encoding="utf-8")
    root_variants = {
        str(ROOT),
        str(ROOT).replace("\\", "/"),
    }
    for variant in sorted(root_variants, key=len, reverse=True):
        text = text.replace(variant, "<repo>")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main():
    started_all = time.perf_counter()
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    steps = build_steps()
    REPORTS.mkdir(parents=True, exist_ok=True)
    git = _read_repo_git()
    environment = _environment()
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"

    step_records = []
    failure = None

    with LOG_PATH.open("w", encoding="utf-8", newline="\n") as log:
        log.write(_header([
            "============================================================",
            "Campus LLM App - reproducible offline experiment log",
            "============================================================",
            f"started_at_utc: {generated_at}",
            f"git_branch: {git.get('branch')}",
            f"git_commit: {git.get('commit')}",
            f"python: {environment['python']} ({environment['implementation']})",
            f"platform: {environment['platform']}",
            f"cpu_count: {environment['cpu_count']}",
            "packages: " + json.dumps(environment["packages"], ensure_ascii=False),
            "",
            "NOTE: performance benchmark is not part of this offline run.",
            "Run scripts/bench_api.py against a fresh local uvicorn server separately.",
        ]))
        log.flush()

        for index, step in enumerate(steps, 1):
            log.write(_header([
                "",
                f"=== [{index}/{len(steps)}] {step['id']}: {step['title']} ===",
                f"$ {step['command']}",
                "seeds: " + json.dumps(step["seeds"], ensure_ascii=False),
                f"seed_note: {step['seed_note']}",
            ]))
            log.flush()
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, *step["args"]],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
            duration = time.perf_counter() - started
            log.write(_header([
                f"--- exit_code={completed.returncode} "
                f"duration_sec={duration:.4f} ---",
            ]))
            log.flush()

            record = {
                "id": step["id"],
                "title": step["title"],
                "command": step["command"],
                "argv": ["python", *step["args"]],
                "seeds": step["seeds"],
                "seed_note": step["seed_note"],
                "exit_code": completed.returncode,
                "duration_sec": round(duration, 4),
                "source_report": step["source_report"],
                "outputs": [],
            }
            if completed.returncode != 0:
                record["status"] = "failed"
                record["error"] = f"step exited with {completed.returncode}"
                step_records.append(record)
                failure = f"{step['id']} exit {completed.returncode}"
                break

            missing = [
                path for path in step["expected_outputs"]
                if not (ROOT / path).is_file()
            ]
            if missing:
                record["status"] = "failed"
                record["error"] = "missing outputs: " + ", ".join(missing)
                step_records.append(record)
                failure = f"{step['id']} missing outputs"
                break

            record["status"] = "passed"
            record["outputs"] = [
                _file_record(path) for path in step["expected_outputs"]
            ]
            step_records.append(record)
            print(
                f"[{index}/{len(steps)}] {step['id']}: passed "
                f"({duration:.2f}s)",
                flush=True,
            )

        total_duration = time.perf_counter() - started_all
        passed = sum(1 for record in step_records if record["status"] == "passed")
        failed = sum(1 for record in step_records if record["status"] == "failed")
        all_passed = failure is None and len(step_records) == len(steps)
        log.write(_header([
            "",
            "============================================================",
            f"summary: planned={len(steps)} executed={len(step_records)} "
            f"passed={passed} failed={failed} all_passed={all_passed}",
            f"total_duration_sec: {total_duration:.4f}",
            "============================================================",
        ]))
        log.flush()

    _sanitize_log(LOG_PATH)
    output_records = []
    for step in step_records:
        output_records.extend(step["outputs"])
    manifest = {
        "schema": "reproduce_manifest/v1",
        "generated_at": generated_at,
        "end_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": ".",
        "entrypoint": "scripts/reproduce.py",
        "command": "python scripts/reproduce.py",
        "git": git,
        "git_note": (
            "git.commit is HEAD at run time; this manifest and its own C37 commit "
            "are produced after that HEAD. Reports are regenerated outputs."
        ),
        "environment": environment,
        "inputs": [
            _file_record(path) for path in [
                "requirements.txt",
                "requirements-dev.txt",
                "data/users.csv",
                "data/items.csv",
                "data/interactions.csv",
                "data/texts.csv",
                "data/social.csv",
                "data/context.csv",
            ]
            if (ROOT / path).exists()
        ],
        "steps": step_records,
        "outputs": output_records,
        "summary": {
            "planned_steps": len(steps),
            "executed_steps": len(step_records),
            "passed_steps": passed,
            "failed_steps": failed,
            "all_passed": all_passed,
            "failure": failure,
            "total_duration_sec": round(total_duration, 4),
        },
        "log": _file_record("reports/reproduce.log"),
        "performance_benchmark": {
            "included": False,
            "reason": "requires a running local HTTP server; kept as a separate optional command",
            "server_command": (
                "python -m uvicorn app.main:app --host 127.0.0.1 --port 8777"
            ),
            "benchmark_command": (
                "python scripts/bench_api.py --label reproduce_after "
                "--base-url http://127.0.0.1:8777 --stage-profile "
                "--before-report reports/perf_before.json"
            ),
            "existing_reports": [
                _file_record(path) for path in [
                    "reports/perf_before.json",
                    "reports/perf_before.md",
                    "reports/perf_after.json",
                    "reports/perf_after.md",
                ]
            ],
        },
        "notes": [
            "All paths in this manifest are relative to the repository root.",
            "Output hashes describe this run; timing fields inside reports may vary between runs.",
            "Metric values live in the source JSON/Markdown reports listed under each step.",
            "The benchmark is intentionally excluded and has separate commands above.",
        ],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if all_passed:
        print(f"manifest: {MANIFEST_PATH.relative_to(ROOT)}")
        print(f"log:      {LOG_PATH.relative_to(ROOT)}")
        print(f"steps:    {passed}/{len(steps)} passed")
        return 0
    print(f"reproduction failed: {failure}", file=sys.stderr)
    print(f"manifest: {MANIFEST_PATH.relative_to(ROOT)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
