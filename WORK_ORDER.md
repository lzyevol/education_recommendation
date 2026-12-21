# 执行工单（WORK_ORDER）

> 给接手执行的 agent：这是**唯一的操作入口**。战略与判据见 `PROJECT_EXECUTION_PLAN.md` v2，缺口清单见 `PROJECT_CHECKLIST.md`，背景与证据见 `REVIEW_PACKET.md`。
> 阅读顺序：本文件 → `PROJECT_EXECUTION_PLAN.md` §2.1（预注册表）→ 需要时再查 README / PROJECT_HANDOFF。

## 1. 项目一句话

用"证据约束的动态学习者记忆"改进知识追踪（数据集 XES3G5M）。第一版规则在真实数据上**未**改善预测指标；当前阶段不是加新方法，而是先把协议、基线、统计口径这三层地基做对。

## 2. 当前状态（2026-11-28）

### 2.1 已完成且可信（可直接使用，不要重做）

| 产物 | 位置 | 说明 |
| --- | --- | --- |
| 四份全量标准化 JSONL | `data/processed/` | 与原始 CSV 逐条对账通过 |
| 固定参数 BKT | `src/knowledge/estimator.py` | 先预测后更新，多 KC 先算全部事前预测 |
| 记忆与版本 | `src/data/learner_memory.py` | 原子提交、幂等、暂缓、版本查询 |
| 证据规则 V1 | `src/evidence/evaluator.py` | `first_conflict_binary_v1`，二元 `w∈{0,1}` |
| Fold 4 与测试回放 | `experiments/evidence_study.py`、`evidence_test.py` | 输出 `experiments/results/evidence_v1/` |
| 冷启动诊断 | `experiments/diagnose_cold_start.py` | 报告在 `experiments/results/diagnostics/cold_start/` |
| 冲突前提检验 | `experiments/conflict_audit.py` | 报告在 `experiments/results/evidence_audit/` |
| 验收四项 100% | `experiments/verify_evidence.py` | 追溯/重放/幂等/等价 |
| 单元测试 | `tests/` | 41 项通过 |

### 2.2 半成品（**不要当成已完成**）

| 文件 | 状态 |
| --- | --- |
| `experiments/power_sim.py` | 已修完 `applied_count` 的 bug，全量结果见 §2.3；smoke 已验证 |
| `PROJECT_EXECUTION_PLAN.md` | v2 战略层，**不含逐项命令**；逐项命令在本文件 |

### 2.3 最新事实（写进报告前必须引用）

| 事实 | 数值 | 来源 |
| --- | --- | --- |
| 测试题目级 Brier / AUC / ACC | 0.2677 / 0.5529 / 0.3443 | `evidence_v1/test/report.json` |
| Fold 4 题目级 Brier / AUC / ACC | 0.2205 / 0.6182 / 0.5608 | `evidence_v1/fold4/report.json` |
| 测试冷启动目标占比 | 79.3%（KC 观察级 77.5%） | `diagnostics/cold_start/report.json` |
| 冷启动层 Brier / 预测均值 / 实际正确率 | 0.2953 / 0.4295 / 0.7858 | 同上 |
| 冷启动层对总 Brier 的贡献 | 87.5% | 同上 |
| 首次冲突两类回带率 | 0.7104 / 0.2961 | `evidence_audit/report.json` |
| 匹配基线（延续时仍为 a） | 0.8831（a=1）/ 0.5690（a=0） | 同上 |
| 右删失 | 33.5% | 同上 |
| **预热层最小可检出 ΔB** | **0.00047**（学生级 bootstrap SE 0.000168） | `power/report.json` |
| 全部目标最小可检出 ΔB | 0.000183 | 同上 |
| **第一版对称规则在预热层的效应** | **−0.003551（比总体 −0.0013 更严重）** | 同上 |

### 2.4 未开始

`experiments/select_params_reset.py`（WO-06）、常数基线重算（WO-05b）、功效重算（WO-02b）、掩码合成（WO-03b）、先验阶梯（WO-07）、五组规则对照（WO-09）、判定报告（WO-10）、第二数据集（WO-11/12）、纠错闭环（WO-13）。

**接手起点：WO-05b 之后的四项连续任务见 [`WORK_ORDER_KT_PHASE.md`](WORK_ORDER_KT_PHASE.md)**（WO-06a → WO-06 → WO-07 → WO-09）。已交付的 WO-03b 验收通过（见上文与 `experiments/results/reset_protocol_mask_synthesis.md`）；核对 WO-03/04/05 的审查结论见 `experiments/results/REVIEW_WO03-05.md`。

## 3. 环境与约定

- 根目录 `.`，所有命令在此运行。
- Python 3.14，依赖 pandas / numpy / matplotlib；无虚拟环境要求。
- 统一用 `python -m <包.模块>` 运行，不要 `python experiments/xxx.py`。
- 每次改动后必须跑：`python -m unittest discover -s tests -q`（当前 41 项）。
- **PowerShell 下 python 的 stderr 会让退出码变成 1**，看到 `[exit code: 1]` 但输出 `OK` 属正常，不要误判为失败。
- 所有新结果落 `experiments/results/<主题>/`，同时写 `report.json` 与 `report.md`。
- 图里**只用英文标签**：本机 matplotlib 缺中文字体，中文会变成方框并刷一屏 warning。

## 4. 任务队列

依赖关系：WO-01 → WO-02 → WO-03 →（WO-04…WO-08）→ WO-09 → WO-10；WO-11 在第 3 周做 3 天 hard gate；WO-13 可全程并行。

### WO-01 冻结协议（0.5 天）— ✅ 已完成 2026-11-28

- 产物：`PROTOCOL.md`（v1，含预注册表、划分、指标、阈值、三档判定、变更记录）。
- 接手方只需复核，不要重写；如需改动，追加到 `PROTOCOL.md` §9。

### WO-02 功效模拟（0.5 天，阻断性）— ✅ 已完成 2026-11-28

- 产物：`experiments/results/power/report.json`、`experiments/power_sim.py`。
- 结果：预热层 2,890 学生 / 338,134 目标，最小可检出 ΔB **0.00047**（80% 功效），故 δ=0.002 是实用门槛而非功效限制。
- 附带发现：第一版对称规则在预热层让 Brier 变差 **0.003551**（bootstrap SE 0.000168，区间不含 0），比总体的 −0.0013 更严重。
- 注意：`bkt_kc_decisions` 无 `applied_count`，历史长度按日志顺序自行累加（脚本已实现）。

### WO-03 学生级回放器（1 天）

- 目标：在 Fold 0—3 上复现测试侧的"每窗重置、历史更新、目标只评分"协议，支持按学生子集运行。
- 步骤：
  1. 新增 `experiments/reset_protocol.py`，接口 `load_windows(path, student_ids=, folds=, max_rows=)` 与 `evaluate(windows, params, prior=None, mode=...)`；
  2. **不要改 `evidence_test.py`**；用它的输出做回归；
  3. 在测试窗口 CSV 前 2,000 行上跑 C11，与 `evidence_v1/test/test_predictions.jsonl` 的前 N 条逐目标比对。
- 产物：`experiments/reset_protocol.py`、`experiments/results/reset_protocol_regression.json`。
- 完成判据：逐目标概率差 ≤ `1e-12`；泄漏排除规则（题目 + KC 集合 + 时间戳与目标相同的历史位置）与 `evidence_test.py` 完全一致。

### WO-04 学生级嵌套划分（0.5 天）

- 目标：外层 5 折、内层 3 折，均按学生，固定种子。
- 产物：`experiments/results/splits/folds.json`（每折的学生 ID 列表，可复现）。
- 完成判据：同一学生只出现在一个外层折；内层折只从该外层训练部分生成；重新生成时文件逐字节一致。

### WO-05 训练集常数基线（0.5 天）

- 目标：只用训练学生估计正确率，作同目标常数预测。
- 注意：**不能用测试集基准率 0.7956**（那是事后量）。
- 产物：`experiments/results/baselines/constant/{report.json, predictions.jsonl}`。
- 完成判据：题目级与 KC 级两版；训练/外层分离可验证。

### WO-03b 滑动窗口评价器（**阻断 WO-06**）— ✅ 已完成 2026-12-02

- 引擎：`experiments/reset_protocol.py` 增加学生级流式评价器与 `--history-mode {capped,full}`，保留原 `--regression`；默认不写逐目标预测。
- 四项门实测：重建 383,823 窗 / 3,613 学生 **失配 0**；测试集 1,102,810 目标与既有 C11 预测 **最大差 0**；开发集 3,557,113 目标，冷启动 **2,312,600**、有历史 **1,244,513**；单 KC 零历史常数误差 0、Brier 等式差 0。
- 交叉核对：开发集冷启动层 Brier 0.29532，与此前独立诊断的测试冷启动层 0.2953 一致；冷启动占比 65.01% 对测试 65.52%，口径同构。
- 耗时：测试集 99 秒，开发集 capped/full 47/44 秒；46 项测试通过。
- 局限：门 2 只校验 `capped`；`full` 在测试集无独立参照，正确性由开发集与单元测试支撑，且只作对照口径。

### WO-05b 分层与整体指标（0.5 天）

- 现状：评价器只累计了"结构性冷启动"与"最小 KC 历史为 0"两个桶，**缺整体 Brier、有历史层 Brier、AUC 和学生级配对和**——WO-06 与消融都要用。
- 扩展 `_accumulate/_finalize_summary`：整体、有历史层、五个历史层（0/1/2/3—5/6+）各报 Brier 与 AUC；按学生累计目标数与平方误差和，供簇 bootstrap。
- 产物：更新 `experiments/results/baselines/constant/{report.json, report.md}`（分整体/分层）。
- 完成判据：分层 Brier 加权可还原整体 Brier；学生目标数之和等于 3,557,113。

### WO-02b 重算功效（0.5 天）

- 在同一目标集合上重算：冷启动层对任何方法都是常数，不提供信息；**有效样本其实是约 124 万个有历史目标**。
- 报出新的最小可检出 ΔB；若 > 0.002，δ 必须上调并记入 `PROTOCOL.md` §9。

### WO-06 受约束 refit（2 天，**前置：WO-03b 通过**）

- 目标：固定 `P(G)=0.20`、`P(T)=0.05`，只估 `P(L0)`、`P(S)`。
- 步骤：外层 5 折；内层 3 折上做搜索（`L0∈[0.5,0.95]`、`S∈[0.02,0.35]` 网格或坐标下降），先用 600 学生/内折子样本；外层全量只评一次。
- 产物：`experiments/results/bkt_refit/{report.json, selection_curve.csv, profile_brier.png}`。
- 完成判据：报出外层配对 ΔB（相对常数基线与 C11）、按五个历史层分列、参数的学生 bootstrap 范围；profile **Brier**（不叫 profile likelihood）。
- 已知坑：不能报"`P(S)=0.05` 与 20.4% 错误率不符"——`p₀=G+(1−G−S)L₀` 三参数不可由总体正确率分别识别，`L0=0.78` 时隐含错误率 21.5%，两者相容。

### WO-07 先验阶梯（1.5 天）

- 目标：逐 KC 收缩先验（Beta，写清样本量阈值与收缩强度）、学生偏置（**只用该目标时刻允许的历史**，严禁用未来作答或评分目标）。
- 产物：`experiments/results/priors/{ladder.json, ladder.md}`。
- 完成判据：所有级别固定列报，**不因外层输赢删级**；报"有多少 KC 因样本量不足退回全局值"。

### WO-08 基线汇总表（0.5 天）

- 目标：常数 / C11 / refit / refit+逐 KC 先验 四条基线 × 五个历史层，带区间。
- 产物：`experiments/results/summary/baseline_ladder.md`。
- 完成判据：每个数字可追到脚本；表格由脚本生成，不手改。

### WO-09 五组规则对照（2 天）

- 组：A 全部应用 / B 旧对称暂缓 / C 仅"先两次答对后答错"暂缓 / D 仅"先两次答错后答对"暂缓 / E **频率匹配随机暂缓**（按 C 的触发率随机挑同等数量的 KC 更新暂缓，种子固定）。
- 固定 refit 基线、同一目标集合、同一参数。
- 产物：`experiments/results/evidence_v2/{report.json, ablation_matrix.md, pairwise.jsonl}`。
- 完成判据：逐目标配对文件可按 `event_id` 对齐；E 组把"方向正确"与"只是更新更少"分开。

### WO-10 判定与分层报告（1 天）

- 报告：两个冲突方向、五个历史层、同题重复、时间间隔、多 KC。
- 判定：C 组预热层 ΔB 的 95% 区间**下界** > δ，且总体 ΔB 的区间**下界** > −0.001。
- 产物：`experiments/results/evidence_v2/decision.md`。
- **禁令**：不得用"区间跨 0"代替非劣效；`ΣJ` 下降只能称稳定性收益。

### WO-11 第二数据集可行性（3 天 hard gate，第 3 周）

- 目标：ASSISTments / Junyi / EdNet 任一，**先冻映射与流程，再读标签**。
- 3 个工作日内若事件映射与 KC 对齐跑不通 → 立即切退路（内部评估 + 负结论边界），不拖到最后一周。
- 产物：`experiments/results/second_dataset/{mapping_report.md, feasibility.json}`。

### WO-12 冻结确认或退路报告（2 天）

- 产物：`experiments/results/confirmation/report.md`；退路时写清"不作任何独立改善声明"。

### WO-13 模块④纠错闭环（3 天，可并行）

- 目标：`correct()`（回溯修正）+ 闭环（检测→定位→标记→修正→版本）+ 注入实验。
- 位置：`src/memory/updater.py`（现为空占位）、`src/memory/trace.py`（现为空占位）。
- 注入四类故障：答案错标、证据重复、时间戳错序、别名误折叠；**必须有未注入的阴性样本**，报检出率与误报率及区间。
- 完成判据：修正后轨迹与"从未注入"的重放在 `1e-12` 内一致；真实日志的三个案例**只作演示**，不称"纠错正确"。

## 5. 已知陷阱（都已实际踩过）

1. **`bkt_kc_decisions` 没有 `applied_count` 字段。** 它是 tracker 路径产物，只有 `kc`、`w`、`prior`、`next`、`jump`、`predicted`、`evidence_id`。要历史长度必须按日志顺序自行累加。
2. **分层有两套口径，别混。** "窗口内可用同 KC 历史数"（协议给的）与"方法实际应用的观察数"（方法行为）回答不同问题。诊断用前者，规则消融用后者。
3. **暂缓会改变分层构成。** 暂缓让 `applied_count` 停在原值，逐 KC 方法的目标会从 h=1 掉到 h=0；因此跨方法比较**必须按 event_id 配对**，不能各自分层后直接比。
4. **同一题多 KC 时取最小历史长度**，否则多 KC 题会被高估历史。
5. **右删失 33.5%。** 首次冲突中三分之一没有后续同 KC 作答；只在可观测子集上报，并单独报删失比例。
6. **测试集已被诊断读取过。** 不得用于选参、定阈值、挑锚点。任何"在测试上变好"都要先问"是不是看过它"。
7. **别名位置在日志里 `kc_decisions` 为空数组。** 它们沿用首次出现时的缓存预测，不要当成"方法没预测"。
8. **`evidence_test.py` 里的 `logged_w1` 不是独立重放**，它是 `bkt` 的别名（`predictions["logged_w1"] = predictions["bkt"]`）。要做全 `w=1` 等价性检查请用 `evidence_study.py` 的 tracker 路径。
9. **不要整体 `json.load` 决策日志**：`evidence_v1/fold4/decision_log.jsonl` 是 2.58 GB，只能流式逐行读。
10. **学生按 uid 连续出现**，切换学生时清空该学生的计数即可把内存限制在单学生范围（不需要全局字典）。
11. **空占位文件**：`src/pipeline.py`、`src/memory/updater.py`、`src/memory/trace.py`、`src/recommendation/recommender.py`、`experiments/evaluate_memory.py`、`experiments/evaluate_recommendation.py`、`tests/test_pipeline.py` 均为 0 行。`PROJECT_HANDOFF.md` 第三节的架构图把它们写成"承担某模块"，与实际不符——WO-13 会补 `updater.py` 和 `trace.py`。
12. `scripts/_init_.py` 的文件名是单下划线（应为 `__init__.py` 或删除）。
13. `experiments/results/evidence_v1/fold4/process_report.json` 约 10 万行（逐片段明细混在主报告里），读取时注意。
14. `metadata/questions.json` 的 `kc_routes` 是**中文文本路径**，不是 KC ID；题目→KC 映射要从训练事件聚合。
15. **同值门先固定目标集合。** 任何同值门必须写清目标集合定义、目标数、期望值；门失败先核对目标集合再怀疑实现。

## 6. 交接边界（不要做）

1. 不要改已验收的模块：数据层、BKT、记忆、追溯（`src/data/`、`src/knowledge/`、`src/evidence/evaluator.py` 的逻辑）。
2. 不要重构 `evidence_test.py` / `evidence_study.py`；需要新接口就新增文件并做回归比对。
3. 不要在测试集上调参、定阈值、挑锚点、选先验级别。
4. 不要把"区间跨 0"当作"不劣"或"无效"。
5. 不要为了指标好看而删层、删级、删方法；所有级别固定列报。
6. 不要用未来作答或评分目标构造学生偏置特征（会泄漏）。
7. 不要在没有预注册阈值的情况下开始 WO-09。

## 7. 每次交付的固定动作

1. 结果落 `experiments/results/<主题>/{report.json, report.md}`；
2. `README.md` 进度表加一行；`PROJECT_HANDOFF.md` 加一小节（命令、数字、结论强度）；
3. 跑全套单元测试；
4. 对照 `PROJECT_CHECKLIST.md` 勾选，只勾"判据可复跑"。

## 8. 汇报模板（交给上层时用）

```text
任务：WO-xx
命令：python -m ...
产物：路径
关键数字：ΔB = ...（95% 区间 [.., ..]），分层 ...
是否达到预注册判据：是/否
与既有结论的冲突：无 / 有（说明）
下一步：WO-yy
```
