# 校园社群大模型推荐与内容审核平台

面向校园社群场景的推荐与内容审核应用：用 ItemKNN 做 Top-K 推荐，用大模型
兼容层做内容审核，审核通过的新内容进入内存推荐池并参与探索位，前端提供
身份、发布、推荐与审核记录四个功能区。

当前仓库已经完成推荐候选过滤与探索位、审核 JSON 校验与证据回溯、审核失败
降级、发布入池与缓存失效、有界 LRU+TTL 缓存、相似度预计算、批量按 `k` 分组、
Web 四功能区、接口测试、性能基准和一键复现实验。默认使用离线 mock，无需
GPU、无需网络即可运行。

## 1. 快速开始

以下命令都在仓库根目录执行，即包含 `README.md` 的目录。

### 1.1 Windows PowerShell

推荐使用 Python 3.12（验证环境为 3.12.14）：

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python scripts/reproduce.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

如果 PowerShell 执行策略阻止激活脚本，可以不激活，直接使用虚拟环境内的
Python：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\reproduce.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 1.2 Linux / macOS bash

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python scripts/reproduce.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 1.3 只运行服务

如果只启动 Web 服务、不运行测试或复现脚本，可以只安装生产依赖：

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`requirements.txt` 当前包含 `numpy`、`fastapi`、`uvicorn`、`matplotlib`。
`requirements-dev.txt` 在它基础上增加 `httpx`，因为 FastAPI `TestClient`
需要 `httpx`；运行 unittest 或 `scripts/reproduce.py` 时必须使用
`requirements-dev.txt`。
报告导出使用独立的 `requirements-report.txt`（`python-docx`、`pypdf`），
不参与服务和 62 个 unittest 的运行。

## 2. 启动与访问

启动服务后：

- 浏览器页面：<http://127.0.0.1:8000/>
- FastAPI 自动接口文档：<http://127.0.0.1:8000/docs>
- 页面是单页应用，包含四个功能区：**身份、发布内容、推荐流、审核记录**；
  不是四个独立路由。
- 默认后端为 `mock` / `offline-mock`，不访问网络或 GPU。

## 3. 真实 LLM 后端

### 3.1 环境变量

代码中与外部 LLM 相关的环境变量只有以下四个：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_BACKEND` | `mock` | `mock` / `dashscope` / `deepseek` / `zhipu` / `local` / `ollama`；未知值会显式降级到 `mock` |
| `LLM_BASE_URL` | 各 profile 默认 | 本地 vLLM/Ollama 或其他 OpenAI 兼容服务的 base URL |
| `LLM_MODEL` | 各 profile 默认 | 模型名称；非 mock 后端不设置时使用当前 profile 默认值；mock 使用 `offline-mock` |
| `LLM_API_KEY` | `EMPTY` | 远程服务需要时设置；不要写入仓库、日志或提交历史 |

**本实现不会自动加载 `.env` 文件。** 仓库没有 `python-dotenv`；`.env`、
`.env.*` 只是被 `.gitignore` 忽略，写入 `.env` 不会自动生效。请通过当前
终端的环境变量或系统环境变量配置，不要把 API key 提交到仓库。

### 3.2 本地 vLLM / Ollama

本地 LLM 和 Web 服务不要占用同一个端口。例如让 vLLM 使用 8001，Web 使用
8000：

```powershell
# 终端 1：本地 vLLM 示例，监听 8001
# 具体启动命令以 vLLM 版本为准；这里只给出端口与模型示例。
# vllm serve <model> --port 8001

# 终端 2：Web 使用 8000，并通过 LLM_BASE_URL 指向 8001
$env:LLM_BACKEND = "local"
$env:LLM_BASE_URL = "http://127.0.0.1:8001/v1"
$env:LLM_MODEL = "Qwen2.5-7B-Instruct"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Ollama 默认端口是 11434：

```powershell
ollama serve
ollama pull qwen2.5:7b

$env:LLM_BACKEND = "ollama"
# 默认 LLM_BASE_URL 为 http://127.0.0.1:11434/v1
$env:LLM_MODEL = "qwen2.5:7b"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Linux/macOS 把 `$env:NAME = "value"` 换成 `export NAME='value'` 即可。若本地
LLM 已经占用 8000，应改用其他端口启动 Web，或继续让本地 LLM 使用 8001。

### 3.3 远程 OpenAI 兼容服务

以下只是占位示例，请使用自己的 key，不要写入仓库：

```powershell
# Windows PowerShell
$env:LLM_BACKEND = "deepseek"
$env:LLM_API_KEY = "<your-api-key>"
$env:LLM_MODEL = "deepseek-chat"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Linux / macOS
export LLM_BACKEND=deepseek
export LLM_API_KEY='<your-api-key>'
export LLM_MODEL='deepseek-chat'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

可用的远程 profile 名称为 `dashscope`、`deepseek`、`zhipu`；`local` 和
`ollama` 使用本地 OpenAI 兼容服务。真实后端请求超时会重试，失败后会回退
mock 并在审核元信息中标记 `degraded=true`；未知 `LLM_BACKEND` 也会显式回退
mock。

## 4. 四功能区演示

以下演示使用当前数据中的固定用户：`u0008` 有 3 条未读、`u0012` 有 14 条
未读，`u0001` 的 60 条交互全部已读。页面发布框只有“用户编号”和“发布内容”
输入，不单独填写 title/category；API 可选字段见 [docs/api.md](docs/api.md)。

1. 打开 <http://127.0.0.1:8000/>，确认页面依次显示“身份”“发布内容”
   “推荐流”“审核记录”。
2. 在“用户编号”填入 `u0008`（输入框默认可能是 `u0001`，请替换），点击
   “进入社群”，页面应显示 `用户0008`。
3. 在“发布内容”输入
   `期末周图书馆延长开放，欢迎同学们来自习。`，点击“发布”。
   审核结果应为 `normal`、`published=true`，生成内容 `p0001`；UI 不单独
   填写标题，标题默认取正文前 20 字，分类默认 `校园动态`。
4. 把用户编号改为 `u0012` 并进入，刷新推荐。`u0012` 推荐条数为 10，
   最后一条应是新发布内容 `p0001`，带“新内容探索”标记，`exploration=true`；
   发布者 `u0008` 看不到自己的 `p0001`。
5. 切回 `u0008`，发布 `微信代写，私聊`。审核标签应为 `ad`、`published=false`、
   `item=null`；该内容不能进入推荐池。
6. 在“审核记录”查看标签、置信度、证据等字段。记录按追加顺序由 API 返回，
   前端反转显示；被拦截的发布不会成为推荐项。
7. 可观察 `u0001`：它的 60 条内容都已读，没有未读基础推荐；如果内存池中
   有非本人新内容，只会在探索位出现；没有新发布内容时推荐为空。不要假设
   `u0001` 一定有 Top-10。
8. 重启服务会清空内存内容池、审核记录和缓存；发布内容不会写回
   `data/*.csv`。

## 5. 测试与一键复现

先安装 `requirements-dev.txt`，然后运行测试：

```bash
python -m unittest discover -s tests -v
```

当前应有 **62 个测试通过**。测试覆盖登录、单用户/批量推荐、发布与拦截、
发布入池、缓存失效、错误参数等；测试使用 mock，不访问真实网络或真实 API key。

一键复现（不启动 Web 服务，也不运行性能基准）：

```bash
python scripts/reproduce.py
```

当前流程共 **8 步**：数据审计、标签审计、LogisticRegression 调参、
K-Means 调参、train --all、冷启动对比、四张图生成、全量 unittest。
当前 `reports/manifest.json` 的记录为 **8/8 通过**；输出为：

- `reports/manifest.json`：结构化运行清单与输出文件 SHA256
- `reports/reproduce.log`：完整命令行输出

复现流程只使用离线数据和 mock LLM；结果文件以 `reports/manifest.json`
记录的实际输出为准。当前 `reports/recommend.json` 的推荐字段口径为
`cold_raw` / `cold_scorable`。

发布前的干净虚拟环境验收记录见 `reports/verification.md`。

## 6. 性能基准

性能基准是单独步骤，不包含在 `scripts/reproduce.py` 中。它需要先启动一个
**全新**的本地 uvicorn 服务（`cache_size=0`），然后再运行客户端：

```bash
# 终端 1（仓库根目录，先激活虚拟环境）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 终端 2：对当前代码运行 after 基准
python scripts/bench_api.py --label after
```

可选阶段剖析：

```bash
python scripts/bench_api.py --label after --stage-profile
```

基准客户端会写 `reports/perf_after.json` 和 `reports/perf_after.md`；不要用
已有缓存的服务复测。before/after 的已提交结果、阶段分解、缓存观测和实验
局限见 [docs/performance.md](docs/performance.md)，
原始数据见 `reports/perf_before.json`、`reports/perf_after.json`。
P95 是接口耗时指标，不是推荐准确率或 Recall。

## 7. 目录与文档索引

```text
app/main.py                  FastAPI 服务与七个入口
app/static/index.html        单页四功能区前端
ml/data.py                   数据加载、矩阵构建、切分
ml/supervised.py             逻辑回归、KNN、朴素贝叶斯、CART
ml/cluster.py                K-Means 与轮廓系数
ml/recommend.py              Popularity / ItemKNN / MF / SocialMF 与指标
ml/recommend_service.py      推荐服务、缓存、探索位、批量按 k 分组
ml/llm_client.py              mock/真实 LLM 调用、审核 JSON 校验与重试
ml/train.py                  离线训练与实验入口
scripts/reproduce.py         8 步一键复现
scripts/bench_api.py         推荐接口性能基准
scripts/smoke_release.py     发布前真实 HTTP 冒烟（需全新服务）
scripts/export_final_report.py 报告 Markdown → 排版 DOCX（供导出 PDF）
scripts/audit_data.py        数据审计
scripts/audit_labels.py      标签审计
scripts/tune.py              超参数搜索
scripts/analyze_coldstart.py 冷启动对比
scripts/make_figures.py      生成搜索结果图
tests/                       unittest 测试
data/                        固定用户、内容、交互与社交数据
reports/                     JSON/Markdown 实验报告、图表、manifest、日志
docs/                        架构、API、性能、冷启动等文档
report/                      实验报告正文、定稿 PDF/DOCX 与排版页号
```

主要文档：

- [docs/api.md](docs/api.md)：七个 API 入口的请求、响应、字段与错误码
- [docs/architecture.md](docs/architecture.md)：系统结构与模块边界
- [docs/performance.md](docs/performance.md)：before/after 与 single_cold 阶段分析
- [docs/coldstart.md](docs/coldstart.md)：冷启动与 SocialMF 说明
- [docs/data_dictionary.md](docs/data_dictionary.md)：数据字段与口径
- [docs/defect_register.md](docs/defect_register.md)：缺陷与修复记录
- [docs/hyperparameter.md](docs/hyperparameter.md)：超参数实验说明
- [docs/contribution.md](docs/contribution.md)：分工、贡献占比与答辩分工
- [docs/repro_index.md](docs/repro_index.md)：报告数字到命令/seed/输出字段的索引
- [docs/demo_script.md](docs/demo_script.md)：3–5 分钟演示口播稿、分镜、录屏清单与离线备用方案
- [reports/verification.md](reports/verification.md)：C41 干净环境验收记录

实验报告定稿见 [report/final_report.pdf](report/final_report.pdf)（19 页，含目录、
页码、图表、分工与附录）；可编辑的 Markdown 正文见 [report/report.md](report/report.md)，
Word 排版源为 [report/final_report.docx](report/final_report.docx)。
导出流程：`python scripts/export_final_report.py` 生成 DOCX，用 LibreOffice
转换为 PDF；目录页码的静态回填方式见脚本文件头。

答辩材料：[report/答辩.pptx](report/答辩.pptx)（12 页）与
[report/screenshots/](report/screenshots/)（5 张真实页面截图）；
演示脚本与录屏清单见 [docs/demo_script.md](docs/demo_script.md)。
录屏视频不进入 Git，随课程资料包提交；实际信息见该文档第 9 节。

## 8. 已知限制

- **无鉴权**：没有 token、cookie 或会话状态；`/api/login` 只检查用户是否存在，
  不是身份认证。调用方需在每次请求中传 `user_id`。
- **内存态**：发布内容池、审核记录和推荐缓存都在当前进程内存中，
  重启服务会清空；发布内容不会写回 `data/items.csv` 或 `data/interactions.csv`。
- **原始数据口径不变**：`/api/stats.items` 仍是原始 60 条内容，新发布内容
  不计入该字段。
- **默认 mock**：默认 LLM 后端使用离线规则，不代表真实 LLM 的线上效果；
  真实后端失败会回退 mock 并带 `degraded=true`。
- **缓存 TTL 是访问时惰性过期**：过期条目在下一次访问时才删除；`cache_size`
  是当前保留条目数，可能暂时包含尚未被访问清理的过期条目。
- **测试边界**：测试使用 mock，不覆盖真实浏览器自动化，也不证明真实线上
  模型质量；性能结果是本地、单机、mock 实验口径，不等于生产 SLA。
- **前端验证方式**：当前前端在浏览器中手工验证，没有浏览器自动化测试。

## 9. 安全与配置

- 不要把真实 `LLM_API_KEY`、仓库 token 或个人敏感信息写入 README、日志、
  截图或提交历史；示例只使用 `<your-api-key>`。
- `.gitignore` 已忽略 `.env`、`.env.*`、`.venv/`、`venv/`、`env/`；这不会
  让 `.env` 自动加载，只防止误提交。
- 未知 `LLM_BACKEND` 会明确落到 mock，不会误连本地服务。
- API 响应不会返回 `LLM_API_KEY`；C26 的测试验证了成功和降级结果均不泄露 key。
