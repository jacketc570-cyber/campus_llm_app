#!/usr/bin/env python
"""C33 推荐接口基准客户端。

用法（先在仓库根目录启动服务）：
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    python scripts/bench_api.py --label before
    python scripts/bench_api.py --label after --concurrency 1

客户端只使用 Python 标准库，向真实的本地 HTTP 服务发请求。输出：
    reports/perf_<label>.json
    reports/perf_<label>.md

场景（每组固定 100 个请求，冷/热分母分开）：
    single_cold  100 个不同用户的 k=10 冷请求
    single_hot   20 个已预热 key，重复 100 次 k=10
    batch_cold   100 个唯一的 5 人批次：50 批 k=5 + 50 批 k=20，共 500 个唯一 key
    batch_hot    一个已预热的 5 人 k=10 批次，重复 100 次

要求服务刚启动且 cache_size=0；热场景的预热不计入计时。为了让 before/after
使用同一组用户，用户池按固定规则从前 250 个至少 20 条可推荐未读内容的用户中
选取；所有参数和原始时延样本都会写入 JSON。
"""

import argparse
import csv
import http.client
import json
import math
import os
import platform
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from urllib.parse import urlencode, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

# 四个场景都以 100 个请求为一组；这些常量同时写进报告，before/after 保持相同。
SCENARIO_REQUESTS = 100
USER_POOL_SIZE = 250
MIN_ELIGIBLE_UNREAD = 20
SINGLE_COLD_USERS = 100
SINGLE_HOT_USERS = 20
BATCH_SIZE = 5
BATCH_COLD_K = (5, 20)
SINGLE_K = 10
BATCH_HOT_K = 10


def read_csv_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_user_pool(data_dir, size=USER_POOL_SIZE, min_unread=MIN_ELIGIBLE_UNREAD):
    """按 users.csv 顺序选出至少有 min_unread 条可推荐未读内容的用户。

    可推荐未读 = 该用户没有交互过，且内容 owner_id 不是该用户。这样批量场景中
    每个用户都能返回完整的 k 条，不会混入全读用户或自己的内容。
    """
    users = read_csv_rows(Path(data_dir) / "users.csv")
    items = read_csv_rows(Path(data_dir) / "items.csv")
    interactions = read_csv_rows(Path(data_dir) / "interactions.csv")
    read_ids = {}
    for row in interactions:
        read_ids.setdefault(row["user_id"], set()).add(row["item_id"])
    pool = []
    for user in users:
        user_id = user["user_id"]
        eligible = sum(
            1
            for item in items
            if item["item_id"] not in read_ids.get(user_id, set())
            and item["owner_id"] != user_id
        )
        if eligible >= min_unread:
            pool.append(user_id)
        if len(pool) >= size:
            break
    if len(pool) < size:
        raise ValueError(
            f"only {len(pool)} users have >= {min_unread} eligible unread items; "
            f"need {size}"
        )
    return pool


def _single_request(user_id, k):
    return {
        "method": "GET",
        "path": "/api/recommend",
        "params": {"user_id": user_id, "k": k},
        "expect_items": k,
        "batch_users": 1,
    }


def _batch_request(user_ids, k):
    return {
        "method": "POST",
        "path": "/api/recommend/batch",
        "json": {
            "users": [{"user_id": user_id, "k": k} for user_id in user_ids]
        },
        "expect_items": k,
        "batch_users": len(user_ids),
    }


def build_scenarios(raw_users):
    users = list(raw_users)
    cold_users = users[:SINGLE_COLD_USERS]
    hot_users = users[:SINGLE_HOT_USERS]

    single_cold = [_single_request(user_id, SINGLE_K) for user_id in cold_users]
    single_hot = [
        _single_request(hot_users[index % len(hot_users)], SINGLE_K)
        for index in range(SCENARIO_REQUESTS)
    ]

    batch_cold = []
    for k in BATCH_COLD_K:
        for start in range(0, USER_POOL_SIZE, BATCH_SIZE):
            batch_cold.append(
                _batch_request(users[start:start + BATCH_SIZE], k)
            )

    hot_batch = [_batch_request(users[:BATCH_SIZE], BATCH_HOT_K)]
    batch_hot = [
        _batch_request(users[:BATCH_SIZE], BATCH_HOT_K)
        for _ in range(SCENARIO_REQUESTS)
    ]

    scenarios = [
        {
            "name": "single_cold",
            "endpoint": "GET /api/recommend",
            "cache_state": "cold",
            "description": "不同用户首次请求，k=10",
            "k_values": [SINGLE_K],
            "batch_users": 1,
            "requests": single_cold,
            "prewarm": [],
        },
        {
            "name": "single_hot",
            "endpoint": "GET /api/recommend",
            "cache_state": "hot",
            "description": "20 个已预热用户的 k=10 请求，循环 100 次",
            "k_values": [SINGLE_K],
            "batch_users": 1,
            "requests": single_hot,
            "prewarm": [
                _single_request(user_id, SINGLE_K) for user_id in hot_users
            ],
        },
        {
            "name": "batch_cold",
            "endpoint": "POST /api/recommend/batch",
            "cache_state": "cold",
            "description": "100 个唯一的 5 人批次；50 批 k=5，50 批 k=20",
            "k_values": list(BATCH_COLD_K),
            "batch_users": BATCH_SIZE,
            "requests": batch_cold,
            "prewarm": [],
        },
        {
            "name": "batch_hot",
            "endpoint": "POST /api/recommend/batch",
            "cache_state": "hot",
            "description": "一个已预热的 5 人 k=10 批次，重复 100 次",
            "k_values": [BATCH_HOT_K],
            "batch_users": BATCH_SIZE,
            "requests": batch_hot,
            "prewarm": hot_batch,
        },
    ]
    for scenario in scenarios:
        if len(scenario["requests"]) != SCENARIO_REQUESTS:
            raise AssertionError(
                f"{scenario['name']} has {len(scenario['requests'])} requests"
            )
    return scenarios


class ApiClient:
    """一个持久 HTTP 连接的极简 JSON 客户端；每次请求返回毫秒耗时和响应体。"""

    def __init__(self, base_url, timeout=30.0):
        parts = urlsplit(base_url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("base URL must be http://host[:port]")
        self.host = parts.hostname
        self.port = parts.port or 80
        self.timeout = timeout
        self.connection = None

    def close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    def _connect(self):
        if self.connection is None:
            self.connection = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout
            )
        return self.connection

    def request(self, method, path, params=None, payload=None):
        url_path = path
        if params:
            url_path += "?" + urlencode(params)
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        for attempt in (0, 1):
            connection = self._connect()
            started = time.perf_counter()
            try:
                connection.request(method, url_path, body=body, headers=headers)
                response = connection.getresponse()
                raw = response.read()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 1:
                    raise
                continue
            if response.status != 200:
                raise RuntimeError(
                    f"{method} {url_path} -> HTTP {response.status}: "
                    f"{raw[:300].decode('utf-8', 'replace')}"
                )
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"{method} {url_path} returned non-JSON body"
                ) from exc
            return elapsed_ms, parsed
        raise RuntimeError("request failed after retry")


def validate_response(request, response):
    if "batch_users" in request and request["method"] == "POST":
        results = response.get("results") if isinstance(response, dict) else None
        if not isinstance(results, list) or len(results) != request["batch_users"]:
            raise AssertionError("batch response has wrong result count")
        for result in results:
            if not result.get("ok"):
                raise AssertionError(f"batch entry failed: {result.get('error')}")
            items = result.get("items")
            if not isinstance(items, list) or len(items) != request["expect_items"]:
                raise AssertionError(
                    f"batch entry returned {len(items or [])} items, "
                    f"expected {request['expect_items']}"
                )
        return
    if not isinstance(response, list) or len(response) != request["expect_items"]:
        raise AssertionError(
            f"single response returned {len(response) if isinstance(response, list) else 'non-list'} items, "
            f"expected {request['expect_items']}"
        )


def send_and_validate(client, request):
    elapsed_ms, response = client.request(
        request["method"],
        request["path"],
        params=request.get("params"),
        payload=request.get("json"),
    )
    validate_response(request, response)
    return elapsed_ms


def percentile(sorted_values, percent):
    """线性插值分位数，等价于 numpy.percentile 的默认口径。"""
    if not sorted_values:
        raise ValueError("empty sample")
    position = (len(sorted_values) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def summarize(samples):
    if not samples:
        raise ValueError("empty scenario")
    values = sorted(samples)
    return {
        "n": len(values),
        "p50_ms": round(percentile(values, 50), 4),
        "p95_ms": round(percentile(values, 95), 4),
        "p99_ms": round(percentile(values, 99), 4),
        "mean_ms": round(statistics.fmean(values), 4),
        "min_ms": round(values[0], 4),
        "max_ms": round(values[-1], 4),
        "samples_ms": [round(value, 4) for value in values],
    }


def _parse_url(base_url):
    parts = urlsplit(base_url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError("base URL must be http://host[:port]")
    return parts.hostname, parts.port or 80


def _run_worker(base_url, requests, timeout, start_barrier):
    client = ApiClient(base_url, timeout=timeout)
    try:
        # 每个线程先单独建立连接；不计入时延，但避免把 TCP 建连混进第一个样本。
        client.request("GET", "/api/stats")
        start_barrier.wait()
        return [send_and_validate(client, request) for request in requests]
    finally:
        client.close()


def run_scenario(base_url, scenario, concurrency, timeout):
    if scenario["prewarm"]:
        prewarm_client = ApiClient(base_url, timeout=timeout)
        try:
            for request in scenario["prewarm"]:
                send_and_validate(prewarm_client, request)
        finally:
            prewarm_client.close()

    requests = scenario["requests"]
    if concurrency == 1:
        parts = [requests]
    else:
        parts = [requests[index::concurrency] for index in range(concurrency)]
        parts = [part for part in parts if part]

    workers = min(concurrency, len(parts))
    barrier = threading.Barrier(workers)
    samples = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run_worker, base_url, part, timeout, barrier)
            for part in parts[:workers]
        ]
        for future in futures:
            samples.extend(future.result())

    summary = summarize(samples)
    result = {
        "name": scenario["name"],
        "endpoint": scenario["endpoint"],
        "cache_state": scenario["cache_state"],
        "description": scenario["description"],
        "k_values": scenario["k_values"],
        "batch_users": scenario["batch_users"],
        "concurrency": concurrency,
        "prewarm_requests": len(scenario["prewarm"]),
        **summary,
    }
    return result


def package_versions():
    versions = {}
    for name in ("numpy", "fastapi", "uvicorn", "starlette", "httpx"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_info(root):
    git_path = root / ".git"
    if not git_path.exists():
        return {"branch": None, "commit": None}
    if git_path.is_file():
        line = git_path.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir:"):
            return {"branch": None, "commit": None}
        git_dir = (root / line.split(":", 1)[1].strip()).resolve()
    else:
        git_dir = git_path
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return {"branch": None, "commit": head}
    ref = head[5:].strip()
    branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else None
    ref_file = git_dir / ref
    if ref_file.exists():
        commit = ref_file.read_text(encoding="utf-8").strip()
    else:
        commit = None
        packed = git_dir / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    commit = parts[0]
                    break
    return {"branch": branch, "commit": commit}


def collect_environment():
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
    }


def _format_ms(value):
    return f"{value:.3f}"


def render_markdown(report):
    rows = report["scenarios"]
    lines = [
        f"# 推荐接口性能基准（{report['label']}）",
        "",
        f"- 标签：`{report['label']}`",
        f"- 生成时间（UTC）：{report['generated_at']}",
        f"- 服务地址：{report['server']['base_url']}",
        f"- Git 分支/提交：`{report['git']['branch']}` / `{report['git']['commit']}`",
        f"- Python / 平台：{report['environment']['python']} / "
        f"{report['environment']['platform']}",
        f"- 并发度：{report['method']['concurrency']}",
        f"- 每组请求数：{report['method']['requests_per_scenario']}；"
        "百分位口径：线性插值（与 numpy.percentile 默认口径一致）",
        "",
        "## 1. 方法与口径",
        "",
        "基准客户端连接真实本地 HTTP 服务，使用标准库 `http.client` 的持久连接；"
        "每个请求记录服务端响应完整返回前的端到端毫秒时延，不包含客户端 JSON 解析。"
        "冷/热分母分开统计，不允许把热命中和冷未命中混成一个 P95。",
        "",
        f"- 用户池：按 `users.csv` 顺序选取前 {USER_POOL_SIZE} 个至少有 "
        f"{MIN_ELIGIBLE_UNREAD} 条可推荐未读内容的用户；报告记录 "
        f"{len(report['user_pool']['all'])} 个。",
        "- 单用户冷：100 个不同用户，k=10，每个 key 首次请求、不预热。",
        "- 单用户热：20 个已预热 key，循环 100 次，k=10。",
        "- 批量冷：100 个唯一的 5 人批次；其中 50 批 k=5、50 批 k=20，"
        "共 500 个此前未使用的 key。",
        "- 批量热：一个已预热的 5 人 k=10 批次，重复 100 次。",
        "",
        "热场景的预热请求不计入时延；预热后每个用户都已有对应的 Top-K 缓存。"
        "批次请求的时延按“一次 HTTP 批量请求”统计，不是按用户平均。"
        "本轮训练集、模型、mock LLM、样本用户和场景构造在 before/after 中保持一致。",
        "",
        "## 2. 结果",
        "",
        "| 场景 | 缓存 | 接口 | 批大小 | n | P50 (ms) | P95 (ms) | P99 (ms) | 最大值 (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in rows:
        lines.append(
            f"| {scenario['name']} | {scenario['cache_state']} | "
            f"{scenario['endpoint']} | {scenario['batch_users']} | "
            f"{scenario['n']} | {_format_ms(scenario['p50_ms'])} | "
            f"{_format_ms(scenario['p95_ms'])} | {_format_ms(scenario['p99_ms'])} | "
            f"{_format_ms(scenario['max_ms'])} |"
        )
    lines.extend(
        [
            "",
            "## 3. 服务端观测",
            "",
            f"- 起始 `/api/stats.cache_size`：{report['server']['stats_start'].get('cache_size')}",
            f"- 结束 `/api/stats.cache_size`：{report['server']['stats_end'].get('cache_size')}",
            f"- LLM 后端/模型：{report['server']['stats_start'].get('llm_backend')} / "
            f"{report['server']['stats_start'].get('llm_model')}",
            "",
            "该 JSON 同时保存全部原始样本 `samples_ms`，后续可复算或检查异常值；"
            "本报告只描述性能，不代表推荐效果提升。",
        ]
    )
    if report["label"] == "before":
        lines.extend(
            [
                "",
                "## 4. 基线瓶颈定位（before）",
                "",
                "- 基线推荐缓存是没有上限的 `dict`，缓存命中路径只做 key 查找；"
                "冷未命中路径才会重新执行 `ItemKNN.score(R)`、选候选和逐条 `explain`。"
                "因此单用户 `single_hot` 应明显快于 `single_cold`，这两个分母不能合并。",
                "- 基线 `recommend_batch` 逐条调用 `recommend`；批量冷请求中每个用户"
                "都会重复调用一次 `model.score(R)`。这是 `batch_cold` 的主要优化空间，"
                "也是后续预计算相似度和按 k 分组的主要收益来源。",
                "- 基线没有 LRU/TTL，缓存只增不减；本轮 600 个唯一 key 会让"
                "`cache_size` 从 0 增长，后续应与缓存上限和 TTL 的 after 结果对照。",
            ]
        )
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="C33 推荐接口 before/after 基准")
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000",
        help="已启动服务的地址，默认 http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--label", required=True,
        help="运行标签，例如 before 或 after；输出 reports/perf_<label>.{json,md}",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="并发线程数；每组请求总数固定为 100",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.label):
        parser.error("--label must match [a-z0-9][a-z0-9_-]*")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    host, port = _parse_url(args.base_url)
    client = ApiClient(args.base_url, timeout=args.timeout)
    try:
        _, stats_start = client.request("GET", "/api/stats")
        if not isinstance(stats_start, dict):
            raise RuntimeError("/api/stats did not return an object")
        if stats_start.get("cache_size") != 0:
            raise RuntimeError(
                "benchmark needs a freshly started server with cache_size=0; "
                f"got {stats_start.get('cache_size')}"
            )

        user_pool = build_user_pool(args.data_dir)
        scenarios = build_scenarios(user_pool)
        results = []
        for scenario in scenarios:
            result = run_scenario(
                args.base_url, scenario, args.concurrency, args.timeout
            )
            results.append(result)
            print(
                f"{result['name']}: n={result['n']} "
                f"p50={result['p50_ms']:.3f}ms p95={result['p95_ms']:.3f}ms "
                f"p99={result['p99_ms']:.3f}ms",
                flush=True,
            )
        _, stats_end = client.request("GET", "/api/stats")
    finally:
        client.close()

    report = {
        "schema": "bench_api/v1",
        "label": args.label,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_info(ROOT),
        "server": {
            "base_url": args.base_url,
            "host": host,
            "port": port,
            "command": f"python -m uvicorn app.main:app --host {host} --port {port}",
            "stats_start": stats_start,
            "stats_end": stats_end,
        },
        "environment": collect_environment(),
        "method": {
            "requests_per_scenario": SCENARIO_REQUESTS,
            "concurrency": args.concurrency,
            "percentile_method": "linear_interpolation",
            "latency_unit": "ms",
            "http_client": "http.client (one persistent connection per worker)",
            "prewarm_requests_excluded_from_timing": True,
            "cache_states_counted_separately": True,
            "user_pool_size": USER_POOL_SIZE,
            "min_eligible_unread": MIN_ELIGIBLE_UNREAD,
            "single_k": SINGLE_K,
            "batch_hot_k": BATCH_HOT_K,
            "batch_size": BATCH_SIZE,
            "batch_cold_k_values": list(BATCH_COLD_K),
            "warmup_or_excluded_requests": {
                "stats_calls_start_end": 2,
                "connection_warm_calls_per_worker_per_scenario": args.concurrency,
                "total_connection_warm_calls": args.concurrency * len(scenarios),
                "scenario_prewarm_requests": sum(
                    len(s["prewarm"]) for s in scenarios
                ),
            },
        },
        "user_pool": {
            "selection_rule": (
                f"first {USER_POOL_SIZE} users in users.csv with at least "
                f"{MIN_ELIGIBLE_UNREAD} eligible unread items "
                "(not read and owner_id != user_id)"
            ),
            "all": user_pool,
        },
        "scenarios": results,
        "notes": [
            "Before/after 必须使用同一组用户、k、批量大小和并发度。",
            "冷/热是缓存状态，不表示用户属性；两者 P95 不能合并。",
            "性能数据不代表推荐效果提升。",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"perf_{args.label}.json"
    md_path = args.output_dir / f"perf_{args.label}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
