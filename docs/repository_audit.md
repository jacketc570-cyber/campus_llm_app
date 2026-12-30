# 提交历史体检与 v1.0 发布审计

- 日期：2026-12-30
- 仓库：`jacketc570-cyber/campus_llm_app`
- 审计分支：`release/day10-submission`
- C46 起点（父提交）：C45 `fd87106`（`docs(demo): 完成 3–5 分钟演示脚本与录屏清单`）
- C46 最终提交：本文件所在提交；最终 40 位哈希见 annotated tag `v1.0` 的指向与 `git rev-parse v1.0^{commit}`。文件不能包含自身提交哈希，因此本文件不写自引用哈希。
- 提交后状态：`HEAD = C46`；`v1.0 -> C46`；`baseline-v0 -> 729154c` 保持不动；未合并 main。
- 检查环境：Windows 11 / PowerShell；Git 2.56.1.windows.2；Python 3.12.14；仓库根目录相对路径；远端分支与标签通过 GitHub API 核对。
- 检查范围：提交历史、作者统计、分支与标签、测试与复现、正式报告与答辩材料、演示视频事实、仓库安全卫生、已知局限。所有结论均来自当场命令输出、Git 对象或已提交文件。

## 0. 结论

**PASS（无阻塞项）**。

提交历史、分支、测试、复现、交付物、视频信息、安全扫描与已知局限均已核对。C46 只新增 `docs/repository_audit.md`，并修改 `README.md` 一句、`docs/demo_script.md` §9 与 `report/答辩.pptx` 的文件属性；未修改代码、测试、正式报告、reports 或 C44 幻灯片内容。C46 提交后为 46 个非合并提交，A 23 / B 23；`v1.0` 为指向 C46 的 annotated tag。

## 1. 提交历史

### 1.1 统计与作者

- C46 提交前：45 个非合并提交，A（Chen WeiWen）23 个、B（廖世豪）22 个。
- C46 提交后：**46 个非合并提交，A 23 个、B 23 个**。
- 统计口径：`git rev-list --count --no-merges HEAD` 与 `git shortlog -sn --no-merges HEAD`；merge commit 不计入。
- 作者姓名：`Chen WeiWen`、`廖世豪`；GitHub 账号分别为 `jacketc570-cyber`、`liaoshihao2026`。未发现作者名不符，未使用 `--author`、未改写历史。
- 任务按 A/B 交错；C46 由 B 提交，补足 B 的第 23 个非合并提交。

### 1.2 提交总表（46 行）

| 序号 | 短哈希 / 标识 | 作者 | 提交说明 |
|---:|---|---|---|
| 1 | `729154c` | Chen WeiWen | chore(repo): 导入课程基线并建立可复现起点 |
| 2 | `36e6749` | 廖世豪 | docs(architecture): 冻结模块图、数据流与接口约定 |
| 3 | `2c39e8b` | Chen WeiWen | docs(data): 补充数据字典与基线实验口径 |
| 4 | `8446b57` | 廖世豪 | test(smoke): 增加数据加载与基线链路冒烟测试 |
| 5 | `4f7cae1` | Chen WeiWen | fix(logreg): 统一损失口径并修正偏置梯度 |
| 6 | `12b8239` | 廖世豪 | fix(cluster): 修正 K-Means 初始标签与重复拟合 |
| 7 | `4ed2f75` | Chen WeiWen | fix(data): 将情境字段统一为 is_evening |
| 8 | `4609e2e` | 廖世豪 | docs(defects): 建立实现与注释不一致台账 |
| 9 | `1ba9316` | Chen WeiWen | feat(data): 增加数据质量审计脚本 |
| 10 | `dec5796` | 廖世豪 | feat(data): 量化标注冲突并建立分组切分 |
| 11 | `75e00ca` | Chen WeiWen | refactor(eval): 抽取统一指标与固定评测协议 |
| 12 | `0f2300c` | 廖世豪 | test(eval): 覆盖指标边界、分组切分与冷启动口径 |
| 13 | `2d4d364` | Chen WeiWen | feat(exp): 搭建可复现的超参数搜索入口 |
| 14 | `cb9250d` | 廖世豪 | feat(exp): 完成逻辑回归网格搜索与收敛曲线 |
| 15 | `8ca526d` | Chen WeiWen | feat(exp): 完成 K-Means 的 k/seed 搜索与收敛日志 |
| 16 | `ca22d08` | 廖世豪 | feat(report): 从搜索结果生成对比图与收敛曲线 |
| 17 | `2b6d96b` | Chen WeiWen | docs(exp): 解释逻辑回归与 K-Means 的参数选择 |
| 18 | `563787b` | 廖世豪 | feat(exp): 复现 SocialMF 冷启动并拆解失败原因 |
| 19 | `1ca42b6` | Chen WeiWen | fix(recommend): 修正 SocialMF 社交正则的更新方向 |
| 20 | `b5487f0` | 廖世豪 | feat(recommend): 增加社交邻居与热门回退的冷启动策略 |
| 21 | `8394f80` | Chen WeiWen | feat(exp): 对比推荐算法与冷启动策略并形成结论 |
| 22 | `62ea260` | 廖世豪 | test(recommend): 覆盖评分边界和冷启动回退 |
| 23 | `cd0e176` | Chen WeiWen | fix(llm): 按标签关键词抽取可回溯证据片段 |
| 24 | `3d435fc` | 廖世豪 | feat(llm): 增加 JSON 校验与解析失败重试 |
| 25 | `6aa82a5` | Chen WeiWen | feat(llm): 完善离线降级与后端配置 |
| 26 | `e37341c` | 廖世豪 | test(llm): 覆盖证据相关性、重试与降级 |
| 27 | `0ad7563` | Chen WeiWen | feat(exp): 输出审核结构化指标与证据支持率 |
| 28 | `bef862c` | 廖世豪 | fix(api): 修正推荐候选过滤并校验请求参数 |
| 29 | `317913d` | Chen WeiWen | feat(service): 抽取推荐服务并支持批量接口 |
| 30 | `b437f87` | 廖世豪 | feat(api): 让审核通过的新内容进入推荐池 |
| 31 | `07b8597` | Chen WeiWen | feat(ui): 安全展示证据、置信度与推荐理由 |
| 32 | `1fb5395` | 廖世豪 | test(api): 覆盖四页面闭环与异常路径 |
| 33 | `ca55873` | Chen WeiWen | feat(bench): 建立推荐接口基准与 P95 基线 |
| 34 | `6ff3b39` | 廖世豪 | perf(rec): 增加带 TTL 的 LRU 缓存并预计算相似度 |
| 35 | `bef4c48` | Chen WeiWen | feat(bench): 复测缓存优化并输出 P95 阶段分解 |
| 36 | `20a12cd` | 廖世豪 | docs(perf): 写入优化前后对比与瓶颈分析 |
| 37 | `fc6d6b5` | Chen WeiWen | feat(scripts): 一键复现实验并生成结果清单 |
| 38 | `457cd30` | 廖世豪 | docs(api): 重写 README、API 与运行说明 |
| 39 | `bbb07b1` | Chen WeiWen | docs(report): 完成实验报告主体初稿与图表索引 |
| 40 | `48c0e33` | 廖世豪 | docs(defects): 逐条关闭实现与注释不一致问题 |
| 41 | `e958090` | Chen WeiWen | test(release): 完成全量回归与干净环境验收 |
| 42 | `1af8374` | 廖世豪 | docs(submission): 补充分工表与实验复现索引 |
| 43 | `b6b497f` | Chen WeiWen | docs(report): 定稿实验报告并导出 PDF |
| 44 | `db5d00f` | 廖世豪 | docs(ppt): 制作答辩 PPT 与离线截图素材 |
| 45 | `fd87106` | Chen WeiWen | docs(demo): 完成 3–5 分钟演示脚本与录屏清单 |
| 46 | `v1.0`（本提交） | 廖世豪 | chore(release): 完成提交历史体检并发布 v1.0 |

说明：第 46 行是 C46 自身；哈希不写入本文件，避免自引用。C46 的父提交是第 45 行 `fd87106`，`v1.0` 指向第 46 行。

原始核对命令：

```powershell
git rev-list --count --no-merges HEAD
git shortlog -sn --no-merges HEAD
git log --reverse --format='%h|%an|%s'
git log --format='%h|%an|%ae|%s' -20
```

## 2. 分支与标签

### 2.1 远程分支

审计时远端共 1 个 main + 10 个任务分支；全部保留，未删除、未合并、未 force push。

| 分支 | 远端提交 | 说明 |
|---|---|---|
| `main` | `48c0e33` | C40；未合并 release，未移动 |
| `feat/day01-baseline-contract` | `93de1dd` | 保留 |
| `fix/day02-core-correctness` | `93fea44` | 保留 |
| `feat/day03-data-evaluation` | `5482e69` | 保留 |
| `exp/day04-hyperparameter` | `a61c3a1` | 保留 |
| `feat/day05-socialmf-coldstart` | `cc91689` | 保留 |
| `feat/day06-llm-audit` | `21535a0` | 保留 |
| `feat/day07-app-recommend` | `52e7891` | 保留 |
| `perf/day08-cache-batch` | `d7653d1` | 保留 |
| `docs/day09-repro-report` | `862285a` | 保留 |
| `release/day10-submission` | C46（父 `fd87106`） | 本次发布分支；C46 提交后推送 |

`release/day10-submission` 的 C46 提交后状态为 46 个非合并提交；`main` 仍为 `48c0e33`，未合并 release。

### 2.2 标签

| 标签 | 指向 | 类型 | 状态 |
|---|---|---|---|
| `baseline-v0` | `729154c` | 既有标签（commit 指向） | 未移动 |
| `v1.0` | C46 最终提交 | annotated tag | C46 提交后创建并推送 |

标签命令核对：`git tag -n`、`git show --stat --oneline v1.0`、`git tag -a v1.0 -m "v1.0: 课程综合项目最终交付"`（C46 提交后执行）。未打签名伪造标签，未移动 `baseline-v0`。

## 3. 测试与复现

- 本次执行：`python -m unittest discover -s tests -q`；结果 **Ran 62 tests in 0.339s，OK**（退出码 0）。
- `reports/manifest.json`：`planned_steps=8`、`executed_steps=8`、`passed_steps=8`、`failed_steps=0`、`all_passed=true`、`total_duration_sec=26.6162`；8 个步骤均为 `passed`。该 manifest 的 C37 `git.commit` 为 `20a12cd`，是生成时的 HEAD 记录。
- `reports/verification.md`（C41）：干净环境 62/62 测试通过、8/8 复现步骤通过、真实 HTTP 冒烟通过；C41 是在 `48c0e33` 上追加验证与冒烟脚本。
- C37 正式 reports 未被 C46 改写：`reports/manifest.json` 最近一次变更为 C37 `fc6d6b5`；C41 只新增 `reports/verification.md`；C46 diff 不含 `reports/`、代码或测试。
- `scripts/reproduce.py`、`reports/reproduce.log`、`scripts/smoke_release.py` 均存在；未在本 C46 重新生成正式 reports，也未用 C41 临时 `perf_c41check` 替代正式性能表。

## 4. 交付物核查

| 交付物 | 核查结果 |
|---|---|
| `report/final_report.pdf` | 存在；C43 定稿，19 页；C46 未改 |
| `report/final_report.docx` | 存在；Word 排版源；C46 未改 |
| `report/report.md` | 存在；表 1–12、图 1–4 来源；C46 未改 |
| `report/toc_pages.json` | 存在；目录页码到第 19 页 |
| `report/答辩.pptx` | 存在；12 页；5 张截图 + 4 张报告图；12 页讲稿备注；无外链；C46 仅清理 core properties |
| `report/screenshots/01–05` | 5 张真实本地页面截图均存在；默认 mock/offline-mock；无 key/个人敏感信息 |
| `docs/demo_script.md` | 存在；§9 已填最终视频信息；脚本正文未重写 |
| `reports/figures/` | `logreg_val_curve.png`、`logreg_loss.png`、`kmeans_inertia.png`、`kmeans_silhouette.png` 均存在 |
| `reports/manifest.json` | 存在；8/8；详见第 3 节 |
| `reports/reproduce.log` | 存在；C37 复现日志；未重写 |
| `reports/verification.md` | 存在；C41 验收 62/62、8/8、HTTP 冒烟 |
| `scripts/smoke_release.py` | 存在；C41 HTTP 冒烟脚本；未改 |
| `README`、API、架构、性能、冷启动、数据字典、缺陷台账、超参、贡献、复现索引、演示脚本 | 均存在；C46 只改 README 一句与 demo_script §9 |
| `docs/repository_audit.md` | 本文件；C46 新增 |

### 4.1 C46 的三类收尾

1. `README.md` 仅替换录屏说明一句：`录屏视频不进入 Git，随课程资料包提交；实际信息见该文档第 9 节。`
2. `docs/demo_script.md` §9 更新为最终视频信息；§10 及脚本正文未改。
3. `report/答辩.pptx` 只改 core properties：title `面向校园社群的大模型推荐与内容审核平台｜答辩`；subject `课程综合项目答辩`；author/last_modified_by `廖世豪`；comments `数字取自实验报告、reports/ 与演示截图；默认 mock/offline-mock。`；keywords `推荐系统; 内容审核; 大模型; 可解释性`；category `课程综合项目`；created/modified `2026-12-30 15:00:00`。

PPT 清理前后复核：

- 幻灯片 12 页、讲稿备注 12 页、图片 9 个（5 张截图 + 4 张报告图）均保持；
- 幻灯片文本、图片 SHA256、图表数据与讲稿逐页比对一致；
- 无外部超链接/外部关系；
- 重新渲染 12 页检查未见内容变化；
- 文件属性中已无 `C44`、`C43`、`Steve Canny` 或 2013 年日期等痕迹。

## 5. 演示视频

视频由 A 录制并确认；**不进入 Git，不写 URL**，随课程资料压缩包提交。

| 项目 | 值 |
|---|---|
| 录制状态 | 已录制（无口播 · 中文字幕版）；随课程资料压缩包提交；不写“待录制” |
| 视频链接 | 不需要；视频随课程资料包上传，不写 URL，也不需要仓库内链接 |
| 本地母版路径 | `outputs\demo\campus_llm_demo_4min.mp4`（A 工作区；不入 Git） |
| 文件名 | `campus_llm_demo_4min.mp4` |
| 时长 | 4:40（280 秒） |
| 分辨率 / 编码 | 1920×1200 / 15 fps / H.264（yuv420p）/ 无音轨 / 中文字幕烧录 |
| 讲解人 / 日期 | 无口播，中文字幕版；A（Chen WeiWen）制作；录制日期 2026-12-30 |
| SHA-256 | `86a7179eacd2d652099130e4df21892b26918c6a5e35139c534f87d9d0b26c72` |

以上为 A 提供的事实；仓库内没有视频文件，因此本审计不读取/复制本地母版，也不声称在仓库内独立复核 SHA-256。`docs/demo_script.md` §9 与 `README.md` 已指向同一事实。

## 6. 安全与卫生

| 检查 | 结果 |
|---|---|
| `git ls-files` 敏感路径（`.env*`、`.venv/`、`venv/`、mp4/mov/webm/mkv/avi） | 无输出；未入库 |
| `git check-ignore -v .env` | `.gitignore` 第 14 行命中；未读取 `.env` 内容 |
| 常见 token/key 形态 regex | `git grep` 无输出 |
| `LLM_API_KEY` 出现位置 | 仅 README/docs/测试/代码说明中的占位符或说明；无真实值 |
| 视频/大媒体入库 | 无 mp4/mov/webm/mkv/avi 入库；视频随课程资料包提交 |
| 敏感个人信息 | 本审计未新增手机号、邮箱、身份证号或聊天截图；作者统计只写姓名 + GitHub 账号 |
| 外部链接 | PPT 无外部链接/外部关系；图片与图表均嵌入 |

说明：`ml/llm_client.py` 的说明性示例包含占位 `sk-xxx`，不是可用密钥；本次未发现真实 key/token。Git 提交元数据中的作者邮箱保留在历史中，但未写入本审计。

## 7. 已知局限（保留口径）

- **缺陷**：D01–D16 状态为已修复 10、已缓解 1、已澄清口径 2、保留记录 2、未修复 1。D11 重复文本/标签冲突仍保留；D14 时间跨度 839.96 天、D15 目标 6400 与实际交互 5290 的差异保留；D16 注释仍写“词袋 + 二元特征”，实现为字符 unigram，未修复。
- **系统边界**：无 token/session 鉴权、无持久化、无限流、无 HTTPS；发布内容、审核记录、缓存都在进程内存，重启清空；发布不写回 CSV。
- **LLM 边界**：默认 mock/offline-mock；真实后端质量未验证；失败会 degraded 回退；不能把 mock 指标写成真实大模型成绩。
- **解释边界**：推荐理由是模板式解释；审核证据是触发词窗口；不是 SHAP/因果模型/语义蕴含；无真实浏览器自动化测试。
- **性能边界**：本地单次、单机、mock、并发 1；`batch_hot` P95 上升 13.8%、P99 上升 23.3%；不写成“整体提速”或生产 SLA。
- **贡献与历史状态**：A 50.0% / B 50.0%，不拆工时；C42 `docs/contribution.md` 保持历史计划口径，C46 不回写它。C43–C46 均已完成（C43 报告、C44 PPT、C45 演示脚本、C46 本次发布）。C44 PPT 第 11 页保留当时“C45/C46 尚未完成”的历史文字；C46 按任务书未改幻灯片内容，只在文件属性与本审计中收尾。
- **视频**：视频为 A 工作区母版，仓库无法独立验证其内容/SHA-256；本审计记录 A 确认的事实，不把视频放入 Git。

## 8. 发布动作与最终状态

C46 提交后执行：

```powershell
git tag -a v1.0 -m "v1.0: 课程综合项目最终交付"
git push
git push origin v1.0
git rev-parse v1.0^{commit}
git rev-list --count --no-merges HEAD
git shortlog -sn --no-merges HEAD
```

- C46 提交信息：`chore(release): 完成提交历史体检并发布 v1.0`。
- C46 作者：B（廖世豪）。
- 预期最终状态：46 个非合并提交；A 23 / B 23；本地与远端 `release/day10-submission` 指向 C46；`v1.0` annotated tag 指向 C46；`main` 仍为 `48c0e33`，未合并；`baseline-v0` 仍为 `729154c`；任务分支均保留。
- 如标签推送失败：保留本地提交与 tag，向 A 报告失败原因，不删 tag 重打不同哈希；但本审计不把“未推送”写成已完成。

## 附录 A：原始提交明细

见 §1.2 的 46 行表。其 45 行原始输出来自 C46 提交前 `git log --reverse --format='%h|%an|%s'`；第 46 行是正在形成的 C46 提交，短哈希由 tag `v1.0` 定位。

## 附录 B：关键命令与摘要输出

```text
# C46 提交前
git rev-list --count --no-merges HEAD  -> 45
git shortlog -sn --no-merges HEAD      -> A 23 / B 22

# C46 提交后（预期/发布核对）
git rev-list --count --no-merges HEAD  -> 46
git shortlog -sn --no-merges HEAD      -> A 23 / B 23

# 测试
python -m unittest discover -s tests -q
Ran 62 tests in 0.339s
OK

# 复现清单
reports/manifest.json -> all_passed=true; 8/8; total_duration_sec=26.6162

# C41 验收
reports/verification.md -> 62/62 tests; 8/8 reproduce; HTTP smoke passed

# 视频
campus_llm_demo_4min.mp4; 4:40 (280s); 1920x1200; 15 fps; H.264/yuv420p; no audio; burned-in Chinese subtitles
SHA-256 86a7179eacd2d652099130e4df21892b26918c6a5e35139c534f87d9d0b26c72
```
