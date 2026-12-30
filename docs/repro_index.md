# 实验复现索引（C42 建立，C43 定稿同步）

- 索引对象：`report/report.md` 与 `report/final_report.pdf`（C43 定稿，表 1–表 12、图 1–图 4）
- 正式实验数据：C37 重新生成的 `reports/*.json`；核验清单为 `reports/manifest.json`
- 干净环境验收：`reports/verification.md`（C41）
- 当前分支：`release/day10-submission`
- 编写日期：2026-12-29（C42）；同步日期：2026-12-30（C43）

本索引覆盖 `report/report.md` 与定稿 PDF 的 **表 1–表 12** 和 **图 1–图 4**。所有命令
均在仓库根目录执行；Windows 可直接用 `.venv\Scripts\python.exe`，Linux/macOS
使用 `python`（或 `python3`）。运行实验前安装 `requirements-dev.txt`。

## 1. 报告表 1–12

| 报告位置 | 指标 / 当前值 | 复现命令 | seed / 样本 | 输出文件 / 字段 | 核验状态 |
|---|---|---|---|---|---|
| 表 1 模块职责 | 11 个模块/目录职责；见报告表 1 | `git ls-files app ml scripts tests` | 无实验 seed | `app/`、`ml/`、`scripts/`、`tests/`、`docs/`；核对文件存在 | C41 文件树核对；无实验数值 |
| 表 2 六张数据集与审计检查 | users 320；items 60；interactions 5290；social 971；texts 900；context 5290；checks 全部 pass | `python scripts/audit_data.py --data data --out reports`；`python scripts/audit_labels.py` | 数据生成 seed `20260101`；审计无随机 | `reports/data_audit.json → counts / checks / warnings`；`reports/label_audit.csv` | C37 manifest 8/8；C41 干净环境 62/62、8/8；核心计数一致 |
| 表 3 有监督模型对照 | LR：val 0.8959，test Acc 0.8427 / Macro 0.8139；NB：0.8959 / 0.9157 / 0.9065；CART：0.8959 / 0.9045 / 0.8902；KNN：0.8589 / 0.9157 / 0.9065 | `python ml/train.py --all --epochs 40` | 分组切分 seed=42；train/val/test=538/184/178；epochs=40 | `reports/supervised.json → protocol / results` | C37 manifest；C41 干净环境值一致；仅并列行顺序与计时不同 |
| 表 4 两个搜索的选中结果 | LR：`lr=0.2,l2=0.01,epochs=200`，val mean 0.895783，test Acc 0.8596 / Macro 0.8312；KMeans：`k=2`，silhouette mean 0.143334 | `python scripts/tune.py --task logreg --mode grid --sampling-seed 0`；`python scripts/tune.py --task kmeans --mode grid --sampling-seed 0` | LR seeds 7/17/27，split 42；KMeans seeds 42/43/44；采样 seed=0 | `reports/search_logreg.json → selected / final_test`；`reports/search_cluster.json → selected / aggregates` | C37 manifest；C41 干净环境数值一致；当前值不使用旧 lr=0.5 文案 |
| 表 5 推荐模型与冷启动指标 | Popularity：P@10 0.127813，cold scorable 0.035294；ItemKNN：0.215312 / 0.052941；MF：0.178125 / 0.023529；SocialMF：0.195000 / 0.035294；Hybrid：0.195937 / 0.052941 | `python scripts/analyze_coldstart.py --mode all` | 外层 seed=42；内层 seed=43；模型 seed=42；epochs=40；raw 20 / scorable 17 | `reports/recommend_compare.json → protocol / results` | C37 manifest；C41 干净环境核心值一致 |
| 表 6 SocialMF 修复前后与冷启动回退 | C18 before：0.142188 / 0.010000 / 0.011765；C19 after：0.195000 / 0.030000 / 0.035294；C21 Hybrid：0.195937 / 0.045000 / 0.052941 | `python scripts/analyze_coldstart.py --mode all` | 同表 5；before 快照为 C18，after 为 C19/C21 | `reports/coldstart_before.json → overall / cold`；`reports/recommend_compare.json → results / validation / deployment` | C37 manifest；C41 验证；`validation.selected_cold_weight=0.0` |
| 表 7 200 条文本上的审核指标 | Accuracy 0.8250；Macro-F1 0.809132；flagged coverage 96/200；证据在原文 96/200；触发词支持 64/96→96/96；parse failure / degraded 0/0 | `python ml/train.py --llm` | 固定 `data/texts.csv` 前 200 条，顺序不变；mock/offline-mock | `reports/llm.json`；`reports/llm_compare.json → classification / flagged / evidence / quality` | C37 manifest；C41 干净环境核心值一致 |
| 表 8 端到端 P50/P95/P99 | 四场景 P95：single_cold 1.4380→1.0890（-24.3%）；single_hot 0.8275→0.7819（-5.5%）；batch_cold 4.2573→2.3015（-45.9%）；batch_hot 1.3965→1.5893（+13.8%） | 启动全新服务后：`python scripts/bench_api.py --label after --base-url http://127.0.0.1:8000`；before 来自 C33 基线 | 固定 250 人池；4 场景×100 请求；并发 1；冷/热分离；mock | `reports/perf_before.json`、`reports/perf_after.json → scenarios[]` | 正式数据为 C37/C35；before 来源 C33，after 来源 C35；C41 只做 temp `perf_c41check` 冒烟，不作为正式报告 |
| 表 9 缓存观测 | cache_size 600→256；capacity 256；TTL 60.0s；hits 620；misses 605；evictions 349；hit_rate 0.5061 | 同表 8 的 after 基准 | 同上；命中率包含热场景预热，不是生产命中率 | `reports/perf_after.json → server.stats_end` | 正式数据来自 C35；C41 冒烟缓存计数一致；349 是容量淘汰，不是 TTL 过期 |
| 表 10 single_cold 阶段 P95 | 打分 0.4418→0.0034；候选生成 0.0556→0.0346；解释 0.0359→0.0201；service 0.5730→0.0785；service+序列化 0.6075→0.0992（完整行见报告表 10） | 同表 8 并加 `--stage-profile`；before stage 由 C35 嵌入 `perf_after.json` | 100 个 single_cold key；进程内 100 样本；不含 HTTP/FastAPI/uvicorn | `reports/perf_after.json → stage_profile / before_stage_profile` | 正式阶段数据来自 C35；C41 只做冒烟；P95 不可相加，不能把 service 0.0785 当成 HTTP P95 |
| 表 11 缺陷处理摘要 | 状态汇总：已修复 10（D01–D10）、已缓解 1（D11）、已澄清 2（D12/D13）、保留 2（D14/D15）、未修复 1（D16） | `python -m unittest discover -s tests -v`；D01/D03 专项命令见 §3 | 各测试自己的固定 seed；D13 区分任务书表 2 / baseline_rerun / C37 | `docs/defect_register.md`；`reports/verification.md`；`tests/` | C41 干净环境 62/62；D14/D15/D16 未被写成已修复；D10 无真实浏览器自动化 |
| 表 12 团队分工与贡献 | 截至 C42：42 个非合并提交（A 21 / B 21）；计划至 C46 各 23；贡献 A 50.0% / B 50.0% | `git rev-list --count --no-merges HEAD`；`git shortlog -sn --no-merges HEAD`；`git log --reverse --format='%h|%an|%s'` | 截至 C42；按任务与交付物工程量，不拆分小时 | `docs/contribution.md`；`report/report.md → §13` | C42 作者统计已核对；C43 写入报告并同步此表 |

表 8–表 10 的口径特别说明：

- before 端到端来自 C33 基线 `reports/perf_before.json`；after 端到端和阶段
  数据来自 C35 的正式 `reports/perf_after.json`。
- 性能是单次、单机、localhost、并发 1、mock LLM 的实验；P95 只说明接口耗时，
  不代表推荐效果或生产 SLA。
- C41 的 `perf_c41check` 是临时 worktree 的冒烟输出，不是正式 reports，不能替代
  C35 的 before/after。

## 2. 报告图 1–4

| 报告位置 | 当前内容 | 复现命令 | seed / 样本 | 输出文件 / 字段 | 核验状态 |
|---|---|---|---|---|---|
| 图 1 | 选中 LR 配置的验证集 Macro-F1 曲线；选中配置 `lr=0.2,l2=0.01,epochs=200` | `python scripts/tune.py --task logreg --mode grid --sampling-seed 0`；`python scripts/make_figures.py` | seeds 7/17/27；split 42 | `reports/figures/logreg_val_curve.png`；`reports/search_logreg.json`；`reports/curves/logreg.csv` | C37 manifest 8/8 中包含 make_figures；C41 8/8 复现通过 |
| 图 2 | 选中 LR 配置的训练损失曲线 | 同图 1 | 同图 1 | `reports/figures/logreg_loss.png`；`reports/search_logreg.json`；`reports/curves/logreg.csv` | 同上 |
| 图 3 | K-Means k=2 的三个 seed inertia 收敛曲线 | `python scripts/tune.py --task kmeans --mode grid --sampling-seed 0`；`python scripts/make_figures.py` | seeds 42/43/44；k=2 | `reports/figures/kmeans_inertia.png`；`reports/search_cluster.json`；`reports/curves/kmeans.csv` | C37/C41 8/8 复现；核心数值一致 |
| 图 4 | K-Means k=2…8 的 silhouette 分布 | 同图 3 | seeds 42/43/44；k=2…8 | `reports/figures/kmeans_silhouette.png`；`reports/search_cluster.json` | 同上 |

## 3. 复现与核验命令

### 3.1 一键复现

```bash
python -m unittest discover -s tests -v
python scripts/reproduce.py
```

- C37 的 `reports/manifest.json` 记录 8/8 通过、输出文件 SHA256 和命令/seed。
- C41 干净环境验收记录 62/62 测试、8/8 复现、真实 HTTP 冒烟通过，见
  `reports/verification.md`。
- C41 干净环境使用 NumPy 2.6.0，C37 正式 reports 使用 NumPy 2.3.5；核心实验
  数值一致，唯一可见差异是 `supervised.json` 并列模型的排序和计时字段，不是
  数值变化。
- `scripts/reproduce.py` 不启动 Web 服务，也不执行性能基准；性能需单独启动
  uvicorn（见下）。

### 3.2 两条现场缺陷演示

```bash
# D01：已读过滤 / u0001 全读
python -m unittest tests.test_app.ApiTest.test_recommend_excludes_read_items -v

# D03：证据触发词位置
python -m unittest tests.test_llm.TestEvidenceStatus -v
```

可选：

```bash
python -m unittest tests.test_app.ApiTest.test_own_original_item_filtered -v
python -m unittest tests.test_recommend.TestSocialMFRegularization -v
```

### 3.3 性能基准

```bash
# 终端 1：全新服务（cache_size=0）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 终端 2：after 端到端基准
python scripts/bench_api.py --label after --base-url http://127.0.0.1:8000

# 可选：after + single_cold 阶段剖析
python scripts/bench_api.py --label after --stage-profile \
  --base-url http://127.0.0.1:8000
```

before 端到端数据在 C33 快照；before 阶段数据由 C35 嵌入
`reports/perf_after.json → before_stage_profile`。不要用 C41 临时
`perf_c41check` 替代正式 before/after。

## 4. 核验状态与已知注意事项

- `reports/manifest.json`：8/8 步通过，`summary.all_passed=true`；这是 C37
  正式数据清单。
- `reports/verification.md`：C41 干净环境 62/62 测试、8/8 复现、HTTP 冒烟；
  NumPy 2.6.0 下核心数值与 C37 一致，仅有 supervised 并列排序/计时差异。
- 正式性能报告：`reports/perf_before.json`（C33）与
  `reports/perf_after.json`（C35）；C41 的临时性能冒烟不进入正式报告。
- `docs/hyperparameter.md` 已由 C41 同步为 C37 的当前选中参数 `lr=0.2`；
  本索引不引用历史 `lr=0.5` 或旧 test 数值。
- **报告引用已修正**：C42 指出的摘要表号问题（LLM 指标误写为表 8）已由 C43
  改为 **表 7**；当前 `report/report.md`、`report/final_report.pdf` 与本索引的
  表号一致。表 12 为 C43 新增的分工汇总，已补入索引。
- 报告 PDF 由 `scripts/export_final_report.py` 读取 `report/report.md` 生成
  `report/final_report.docx`，再用 LibreOffice 导出 `report/final_report.pdf`；
  目录是静态目录，页码记录在 `report/toc_pages.json`。
- 所有临时 worktree 输出、`perf_c41check` 和 C41 smoke 输出均不是正式
  `reports/`；正式数据以 C37/C35 的已提交文件为准。
