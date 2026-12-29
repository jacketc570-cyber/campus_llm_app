# C41 发布前干净环境验收

- 验收日期：2026-12-29
- 验收分支：`release/day10-submission`
- 被测代码提交：`48c0e33`（C37–C40 合并后的 main；C41 只追加文档和冒烟脚本）
- 验收结论：**通过**。干净环境 62/62 测试通过，8/8 复现步骤通过，真实 HTTP
  冒烟通过；已知限制和依赖漂移风险见第 6 节。

## 1. 干净环境

从全新 `.venv` 开始，不使用之前用于接口验收的隔离依赖目录：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

- OS：Windows 11 10.0.26100（AMD64，16 个逻辑 CPU）
- Python：3.12.14（CPython）
- 安装方式：`.venv` 为空目录新建，执行 `requirements-dev.txt`；没有复用旧环境。
- `.venv/` 已被 `.gitignore` 忽略，不进入提交。

直接依赖与关键解析版本：

| 包 | 干净环境版本 |
|---|---:|
| numpy | 2.6.0 |
| fastapi | 0.170.2 |
| uvicorn | 0.58.0 |
| matplotlib | 3.11.2 |
| httpx | 0.29.0 |
| starlette | 1.11.2 |
| pydantic | 2.14.4 |

完整 `pip freeze`（关键传递依赖）：

```text
annotated-doc==0.0.7
annotated-types==0.9.0
anyio==4.16.0
certifi==2026.11.20
click==8.5.1
contourpy==1.4.0
cycler==0.12.1
fastapi==0.170.2
fonttools==4.69.1
h11==0.16.0
httpcore==1.0.9
httpx==0.29.0
idna==3.22
kiwisolver==1.5.1
matplotlib==3.11.2
numpy==2.6.0
opentelemetry-api==1.46.2
packaging==26.4
pillow==13.0.0
pydantic==2.14.4
pydantic_core==2.50.5
pyparsing==3.3.4
python-dateutil==4.0.0
starlette==1.11.2
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
uvicorn==0.58.0
```

## 2. 全量测试

在干净的 detached worktree（`48c0e33`）中执行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

结果：

```text
Ran 62 tests in 0.435s
OK
```

- 通过：62 / 62；通过率 100%；失败 0；错误 0。
- 覆盖算法、数据切分、评测指标、LLM 校验/重试/降级、推荐与冷启动、
  C28–C34 API/缓存/发布闭环、前端入口等。
- 控制台出现一条 `StarletteDeprecationWarning`（httpx 与
  starlette.testclient 的弃用提示），不影响测试结果；见第 6 节风险。

## 3. 一键复现

在同一个干净 worktree 中执行：

```powershell
.\.venv\Scripts\python.exe scripts\reproduce.py
```

结果：**8/8 步骤通过**；总耗时约 26.93 秒（本地机器）。

| 步骤 | 结果 |
|---|---|
| 数据审计 | passed |
| 标签审计 | passed |
| 逻辑回归调参 | passed |
| K-Means 调参 | passed |
| 训练/推荐/LLM `train --all` | passed |
| 冷启动对比 | passed |
| 四张图 | passed |
| unittest | passed |

干净 worktree 生成的 `reports/manifest.json`：

- `summary.all_passed=true`，`passed_steps=8`，`failed_steps=0`
- 环境记录中 `numpy=2.6.0`
- 该次运行位于 detached worktree，Git commit 为 `48c0e33`

### 与 C37 正式 reports 的数值对照

将干净 worktree 生成的结果与仓库内 C37 reports 对比，以下核心数值一致：

- `search_logreg.json` 的选中参数、验证均值、最终 test；
- `search_cluster.json` 的选中 k、平均 silhouette、标准差；
- `cluster.json` 的 best_k / best_silhouette；
- `recommend.json`、`recommend_compare.json` 的所有模型 P@10/R@10/冷启动指标；
- `llm.json`、`llm_compare.json` 的 Accuracy/Macro-F1/证据支持；
- `data_audit.json` 的计数、警告和检查结果。

唯一可见的非计时差异是 `supervised.json` 中并列模型的排列顺序：C37 使用
NumPy 2.3.5，干净环境使用 NumPy 2.6.0，浮点并列排序导致行顺序不同；表中
各模型的值相同。C39 报告按模型列出数值，不依赖该行顺序。

## 4. 真实 HTTP 手工验收

在干净 `.venv` 中启动全新服务：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8779
```

另开终端执行仓库内的可复用冒烟脚本：

```powershell
.\.venv\Scripts\python.exe scripts\smoke_release.py --base-url http://127.0.0.1:8779
```

脚本退出码为 0，实际观察：

| 检查 | 结果 |
|---|---|
| `GET /` | 200；包含 身份 / 发布内容 / 推荐流 / 审核记录 |
| 登录 `u0008` | 200，`name=用户0008` |
| `u0012 k=2` 初始推荐 | 200，2 条；`i0007`、`i0035` |
| 批量 `u0012 k=1` + `u9999 k=1` | 200；前者 ok，后者 ok=false、404、`user not found` |
| `u0008` 发布 normal 文本 | 200；`published=true`，`item_id=p0001`，owner=`u0008`，title 为正文前 20 字 |
| 再次 `u0012 k=2` | 最后一条 `p0001`，`exploration=true`，`score=0.0`，reason=`新发布内容，探索推荐` |
| `u0008` 发布 `微信代写，私聊` | 200；`published=false`、`item=null`、label=`ad` |
| `GET /api/audit?limit=2` | 2 条；标签按追加顺序为 normal、ad |
| `GET /api/stats` | users=320、items=60、interactions=5290、`llm_backend=mock`、`llm_model=offline-mock`、cache_size=1、capacity=256、TTL=60.0 |
| 发布缺 user_id | 422，`detail=user_id is required` |

服务在验收后被停止；HTTP 冒烟只向服务进程内存写入测试发布内容，没有修改
`data/*.csv` 或正式 `reports/`。没有使用截图替代上述命令。

## 5. 性能基准冒烟（干净环境）

在干净环境的新服务上额外运行一次：

```powershell
python scripts\bench_api.py --label c41check --base-url http://127.0.0.1:8779 \
  --stage-profile --output-dir <临时目录>
```

脚本退出码 0；4 个场景各 100 请求，输出到临时 worktree，不覆盖正式
`reports/perf_*.json`。本次 P95（ms）：

| 场景 | C35 正式 after | C41 干净环境冒烟 |
|---|---:|---:|
| single_cold | 1.089 | 1.083 |
| single_hot | 0.782 | 0.891 |
| batch_cold | 2.302 | 2.490 |
| batch_hot | 1.589 | 1.550 |

缓存结束观测与正式报告一致：`cache_size=256`、capacity=256、TTL=60.0、
hits=620、misses=605、evictions=349、hit_rate=0.5061。

性能是单次、localhost、mock、并发 1 的测量，存在运行波动；C41 的这次结果
是对基准脚本可运行的冒烟，不替代 C35 的正式 before/after 报告。尤其
`single_hot` 的小幅差异不能当成稳定的加速结论，报告仍须保留单次实验限制。

## 6. 未解决风险与边界

- **依赖未完全锁版本**：`requirements.txt` 使用下限范围；干净环境解析到
  NumPy 2.6.0，而 C37 正式 reports 生成于 NumPy 2.3.5。核心实验数值一致，
  但并列排序/耗时字段会有环境差异。后续若要严格复刻，应在发布环境固定锁文件。
- **性能结果有运行波动**：C41 干净环境冒烟与 C35 正式结果不完全相同；
  `single_hot` 的差异尤其不足以支持稳定加速结论。
- **无鉴权/无持久化**：没有 token、cookie、会话、HTTPS、限流；审核记录、
  发布池、缓存都在进程内存，重启清空；发布不写回 CSV。
- **LLM 默认 mock**：真实后端未在本次验收中联外网；真实后端失败回退 mock
  并带 `degraded`，`published` 仍只按 label 判断。mock 结果不代表真实线上
  模型质量。
- **前端无浏览器自动化**：有 API 测试和手工浏览器验证，未引入 Playwright/
  Selenium；XSS 修复有代码审查/手工证据但无自动化守护。
- **数据边界保留**：900 行文本仅 121 条唯一文本、49 个文本有标签冲突、
  时间跨度约 840 天；D16 的“词袋+二元”注释仍与字符 unigram 实现不一致。
- **httpx/Starlette 弃用警告**：测试输出中出现
  `StarletteDeprecationWarning`，当前不影响 62 个测试通过；升级依赖时需复核。
- **性能基准不在离线复现脚本内**：它需要单独启动全新 uvicorn，故 C37 的
  8 步复现不包含 C33/C35 的 HTTP 基准。

## 7. C41 同步的必要文档修复

- `docs/hyperparameter.md`：同步为 C37 当前 `search_logreg.json` /
  `search_cluster.json` 的选中参数、验证指标和最终 test（旧 lr=0.5 文案被替换）。
- `docs/architecture.md`：从 C02 基线描述更新为当前实现（发布入池、探索位、
  LRU+TTL、批量按 k、统计字段、真实 LLM 降级）；不再标记批量接口为“计划中”。
- `docs/defect_register.md`：修正 D01 的 C28 修改文件归属、D13 的报告路径
  `report/report.md` 和 C37 合并后 main 哈希；将超参数文档标记为 C41 已同步。
- `README.md`：链接 `report/report.md`、`reports/verification.md` 和
  `scripts/smoke_release.py`。
- `report/report.md`：把“仓库历史说明文档”措辞改为“历史提交中的旧值”。
- 新增 `scripts/smoke_release.py`，作为第 4 节真实 HTTP 冒烟的可复用命令。

未改生产代码、正式实验 JSON、性能报告和 C37 manifest/log；C41 验收使用临时
worktree，避免用干净环境结果覆盖正式 C37 报告哈希。
