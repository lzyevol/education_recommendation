# 系统交付周工单（12-21 → 12-25）

> 上位目标：**系统交付**（导师明确"做好"= 系统可交付，而非方法有效性）。
> 已冻结的模型与参数：capped refit（每折 L0、G=0.20、T=0.05、S=0.15）+ 逐 KC 收缩先验（α=5）。本周不重调。
> 前置成果：WO-A（Adapter + 修复命令 + demo）、WO-B（⑤ 收口）、WO-C（逐 KC 先验）均已完成，159 项测试通过。

## 第 0 步：先审查，不要先编码（约 1 小时）

在动手之前，先回答"这个计划是否合理、有没有问题"。这是本工单的第一个交付物，不是可选项。

请读：
- `README.md`、`PROJECT_HANDOFF.md` 的最新章节
- `experiments/results/demo/report.md`（现在的 demo 输出长什么样）
- `experiments/results/recommendation/churn/report.md`、`experiments/results/priors/ladder.md`
- `src/memory/updater.py`、`src/memory/trace.py`、`src/data/sources/`
- `experiments/feasibility/` 下的命令与报告

然后逐条回答，写进 `research/system_plan_review.md`：

| 问题 | 要求 |
| --- | --- |
| 现有资产能否支撑下面五项？缺什么？ | 具体到文件/接口 |
| 哪些项可以砍、哪些必须加？ | 给出理由与替代方案 |
| 有没有与既有冻结协议/语义冲突的地方？ | 指出冲突条目 |
| 哪些验收门可能过不了、为什么？ | 按门逐条判断风险 |
| 是否存在"为了做系统而做系统"的风险？ | 例如持久化层是否过度设计 |
| 当前是否该直接进系统交付，还是应该先写论文/先对齐导师？ | 给出你的判断 |

**在这个审查完成并给出结论之前，不要开始写任何系统代码。**
若审查结论是"计划不合理"，就提出替代计划并停下等确认。

---

## 本周五项交付

### S1 统一入口 + 轻量持久化（2.5 天）

**目标**：从"散在实验目录的脚本"变成"一个能装能跑的入口"。

命令形态（示例，可微调但需在 README 写清）：

```powershell
python -m src.system ingest --source xes3g5m
python -m src.system audit  --out experiments/results/system/review_queue.csv
python -m src.system state  --student 7
python -m src.system correct --evidence <evidence_id> --to 0
python -m src.system report --student 7 --out experiments/results/system/student_7.md
```

**持久化**：SQLite（默认实现），存事件、逐 KC 状态、版本、修订记录。必须满足：

1. 重复 `ingest` 同一数据源，事件数与版本数不变（幂等）；
2. 进程关闭后重开，`state` 查询与关闭前逐位一致；
3. 与现有内存实现（`LearnerMemory`）在同一批学生上逐位一致（1e-12）；
4. 一次修订只增加一个版本，旧版本仍可查。

**硬门 S1-1**：持久化层必须藏在接口后面（如 `Store` 协议），
平台如果自带存储，替换这一层不需要改 `src/memory`、`src/knowledge`。

**硬门 S1-2**：A1 那条隔离门继续成立——
`src/memory`、`src/knowledge`、`src/evidence` 不得出现具体数据源名或列名。

### S2 数据集级审计 + 审核队列（1 天）

现在 demo 的报告是"一个学生的状态"，缺的是"这个班有哪些记录值得人看一眼"。

```powershell
python -m src.system audit --source xes3g5m --out experiments/results/system/review_queue.csv
```

产出两样：

1. **汇总**：四类（重复、时间倒退、别名误折叠、统计异常）的报警数、涉及学生数、可适用证据数；
   口径与 `experiments/results/correction/` 的既有审计保持一致，不一致要说明原因；
2. **审核队列 CSV**（教师逐条可读），字段至少：

```
finding_id, type, student_id, source_row, position, window_index,
question_id, kc_id, kc_name, evidence_id, reason, severity, suggested_action
```

`kc_name` 来自 `kc_routes_map.json`；无名称回退为 id。

**门 S2**：同一数据源重跑，四类计数与既有审计报告逐项一致（允许因范围不同而有差异，但必须列出差异与理由）。

### S3 教师修订闭环（1 天）

一条可演示的流程：

```powershell
python -m src.system review  --student 7          # 列出该生的可疑记录
python -m src.system correct --finding <finding_id>  # 应用修订
python -m src.system report  --student 7          # 自动刷新报告
```

要求：

- 修订后报告给出**改前/改后对比**与受影响的 KC；
- 一次修订一个版本、可回查；重复应用同一 `finding_id` 幂等；
- 修订时复用 `src/memory/updater.py` 的 `correct_event`，不另写一套。

**门 S3**：对同一 finding 重复执行 5 次，版本数与状态不变；报告改动可复现。

### S4 数据接入契约（0.5 天）

`docs/DATA_CONTRACT.md`，一页，给数据方/导师看：

- 必需字段：学生 ID、题目 ID、作答、时间戳、**题目→KC 映射**；
- 可选字段：来源标识、作答用时、重试次数；
- 字段映射模板（CSV 表或 JSON）；
- **若拿不到 KC 映射**：降级方案（用平台标签 / 教师标一个子集）与影响说明；
- 常见失败模式（时间戳粒度、跨系统 ID 冲突、多 KC 题）。

**门 S4**：能把 XES3G5M 与合成源各映射一份；文档中每一条都有对应的代码位置。

### S5 演示脚本 + 讲稿（0.5 天）

- `scripts/demo.ps1`（或 `.py`）：从空库开始，`ingest → audit → review → correct → report` 一条命令跑完；
- `docs/DEMO_SCRIPT.md`：5 分钟讲稿，含三个数字与边界声明。

**门 S5**：清空数据库后一条命令跑通全程，不需要手工步骤；总耗时记录在案。

---

## 本周三条不可违反

1. **冻结模型与参数**：refit（L0 分折、G=0.20、T=0.05、S=0.15）+ 逐 KC 先验（α=5）。
   不重调、不改协议、不做任何"让 Brier 更好看"的尝试。
2. **不新增算法**：不写新的推荐 ranker、不改 churn 指标、不碰证据加权机制、不碰测试集。
3. **不改既有结果**：`experiments/results/` 下 11-26 至 12-15 的产物一律只读；新产物放
   `experiments/results/system/`；不覆盖任何冻结协议。

## 验收（周五的成绩单）

- [ ] `research/system_plan_review.md` 已交，且审查结论明确
- [ ] 一条命令能把 `ingest → audit → state → correct → report` 跑通
- [ ] 持久化：重启一致、重复 ingest 幂等、与内存实现逐位一致
- [ ] 审核队列 CSV 可读（含 KC 名称），计数与既有审计对得上
- [ ] 教师修订闭环跑通，改前/改后可看、版本可查
- [ ] `DATA_CONTRACT.md` + `DEMO_SCRIPT.md` 完成
- [ ] 全套测试通过（当前 159 项，新增测试后报总数），A1 隔离门仍零命中

## 汇报格式

```
任务：第 0 步审查 / S1 / S2 / S3 / S4 / S5
命令：
产物：
审查结论：GO / CONDITIONAL GO / 建议改计划（说明）
S1：重启一致 / 幂等 / 与内存一致的最大差 / A1 零命中
S2：四类计数与既有审计的差异
S3：重复 5 次版本不变 / 报告可复现
S4/S5：是否完成
测试总数：
卡住的地方：
下一步建议：
```

## 汇报纪律

- 第 0 步的审查结论必须先报，不要"边做边看"；
- 每完成 S1—S5 各项停下报一次；
- 如果 S1 的持久化在做了一半发现"与内存实现不一致"，先停下报告差异，不要改容差；
- 如果审查认为某一项不该做（例如持久化过度设计），**可以砍**，但要在 `system_plan_review.md` 写明理由。
