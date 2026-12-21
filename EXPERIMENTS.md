# 实验记录与本地系统操作指南

> [返回项目首页](README.md) · 无需数据的演示请运行 `python demo.py`。
>
> 本文保留各研究阶段的操作记录。下列命令使用原实验环境，涉及的数据、学生划分、模型文件和明细日志需另备。`src.system` 的合成模式也会核验完整的冻结模型文件。

本项目研究如何依据可靠的学习行为证据，动态维护学生的知识状态，并检验动态记忆对个性化习题推荐的作用。技术路线：数据标准化 → BKT Baseline → 证据可靠性评估 → 动态记忆更新 → 证据追溯与纠错 → 个性化习题推荐。当前优先建立可运行的基础闭环，不开发 Agent 或 LLM 功能。

## 系统入口 · S1 本地版本库

从项目根目录运行 `python -B -m src.system --help`。系统命令使用 Python 3.10+ 标准库（含 SQLite），不需要安装数据库服务。保留 `experiments/results/` 下的 `splits/folds.json`、`bkt_refit/report.json`、`priors/report.json` 和 `priors/prior_table.csv`，程序会核对文件摘要。开发源另需 `data/raw/XES3G5M/question_level/train_valid_sequences_quelevel.csv`。合成源不依赖原始作答表。

### 在新库中查看和修订一条作答

下列 PowerShell 命令使用开发学生 7 做受控示例。每次从新目录开始，示例决定只写入该目录的数据库，原始作答保持只读。这里的改答仅用于演示，不能据此判定原记录有错。

```powershell
$run = "experiments/results/system/example-" + [guid]::NewGuid().ToString("N")
$db = "$run/learning.sqlite"
python -B -m src.system ingest --db $db --source xes3g5m --student 7
python -B -m src.system state --db $db --student 7 --view capped
python -B -m src.system evidence --db $db --student 7 --limit 150

$id = "question_level/train_valid_sequences_quelevel.csv:4720:151:kc:34"
python -B -m src.system correct --db $db --evidence $id --action modify --to 1 --reason "受控改答示例" --preview
python -B -m src.system correct --db $db --evidence $id --action modify --to 1 --reason "受控改答示例" --expected-version 298
python -B -m src.system state --db $db --student 7 --version 298 --view cumulative
python -B -m src.system trace --db $db --student 7 --version 299
python -B -m src.system report --db $db --student 7 --view capped --out "$run/student_7.md"
python -B -m src.system report --db $db --student 7 --view cumulative --out "$run/student_7_cumulative.md"
```

首次导入 298 条。可从 `evidence` 的 `evidence_ids` 复制完整 ID。第 4720 行第 151 个位置从 0 计数，这一题同时关联 KC 34、36，指定任一证据都修订整题。预览返回预计版本及变化，不写库。提交后只有一个新版本 299。以下示例撤销另一道题，新增版本 300。

```powershell
python -B -m src.system correct --db $db --evidence "question_level/train_valid_sequences_quelevel.csv:4721:97:kc:138" --action revoke --to revoked --reason "受控撤销示例" --expected-version 299
python -B -m src.system report --db $db --student 7 --version 299 --view capped
```

| 操作 | 约定 |
| --- | --- |
| 导入 | 省略 `--db` 时使用 `experiments/results/system/learning.sqlite`。一个库绑定一个来源、模型和合成配置。省略 `--student` 导入该来源全部开发学生，可列多个学生 ID。重复导入同一学生的相同原始序列会保留修订，输入发生变化则拒绝。按学生提交，导入中断后可用相同输入重试。 |
| 查状态 | 默认 `--view capped` 展示 **capped END**。有效作答少于 200 条时用初值，此后重放最近 199 条。`--view cumulative` 展示**累计**记忆，按原权重重放。两种视图共用同一模型。历史查询用 `--version`，省略时查看最新版本。 |
| 改答与撤销 | 需明确动作、值和非空理由。`--expected-version` 防止在预览后误写其他版本。同一事件同一内容重试返回首次修订版本，理由不参与去重。不同更正不能隐式覆盖。原有权重不重判。 |
| 报告与追溯 | `report` 省略 `--out` 时打印 Markdown，输出文件须为新文件。报告仅显示所选视图，修订对比与预览使用相同参数。`trace` 按修订版本给出累计记忆的逐 KC 重放链。 |

只试合成数据可另建库。合成源未提供可跨源核实的 KC 映射，统一回退到冻结外折 0 的全局 L0。开发源按学生所属外层评价折及 KC 取 WO-C 冻结 m0，训练未见时退回该折 L0。均固定 G=0.20、T=0.05、S=0.15。

```powershell
python -B -m src.system ingest --db experiments/results/system/synthetic.sqlite --source synthetic
python -B -m src.system report --db experiments/results/system/synthetic.sqlite --student 7
```

### S1 验收

两源对照（本地 `experiments/results/system/s1/views.json`） · 跨进程与旧版本（本地 `experiments/results/system/s1/versions/verification.json`） · capped END 报告（本地 `experiments/results/system/s1/versions/v299_capped.md`） · 累计报告（本地 `experiments/results/system/s1/versions/v299_cumulative.md`） · 隔离回归（本地 `experiments/results/system/s1/regression.json`）

以下命令将新结果写入独立运行目录。回归需要仓库原有测试依赖和开发数据，使用隔离入口保护封存集及旧产物。后面的 WO-A—C 为历史交付记录，不需要重跑。

```powershell
$check = "experiments/results/system/check-" + [guid]::NewGuid().ToString("N")
python -B -m experiments.verify_system_views --out "$check/views.json"
python -B -m experiments.verify_system_versions --out "$check/versions"
python -B -m experiments.verify_system --out "$check/regression.json"
Select-String -Path src/memory/*.py,src/knowledge/*.py,src/evidence/*.py -Pattern 'xes|questions,|concepts|selectmask'
```

## WO-A · 从原始作答到修订报告

在项目根目录选择一条命令。两条命令只改 `--source`，分别生成 开发数据报告（本地 `experiments/results/demo/report.md`） 和 [合成个案报告](experiments/results/demo/synthetic/report.md)。每次同时生成同名 JSON，保留逐 KC 重放链、完整证据 ID、输入哈希和逐请求原始计时。重复运行自动另存为 `report-2.md` 等新文件，也可用 `--out` 指定文件名。

```powershell
python -m experiments.feasibility.demo --source xes3g5m --student 7
python -m experiments.feasibility.demo --source synthetic --student 7
```

工单示例学生 8572 在本地训练验证题目表没有记录。学生 7 在两个源中均存在。未指定修订时，程序翻转距序列中点最近的多 KC 作答，若全为单 KC 则取中点。开发数据示例修改第 4720 行第 151 个位置（均从 0 起），整数好朋友数 (34) 和乘除法抵消 (36) 一次提交，版本从 298 变为 299。知识点名称来自 `data/raw/XES3G5M/metadata/kc_routes_map.json`，缺失名称时和合成源均显示原 ID。原始数据文件保持只读。

先列最近 10 条作答，再把完整事件 ID 或证据 ID 放入 `--revise`。两种 ID 均修订整题，`modify` 的新答案须与原答案不同。下列例子可以直接运行。也可把同一个 `--revise` 传给 `demo` 生成指定个案报告。

```powershell
python -m experiments.feasibility.repair --source xes3g5m --student 7 --list-evidence 10
python -m experiments.feasibility.repair --source xes3g5m --student 7 --revise "modify:question_level/train_valid_sequences_quelevel.csv:4721:97:kc:138:0"
python -m experiments.feasibility.repair --source synthetic --student 7 --revise "revoke:synthetic/seed-20261214.csv:2099:99:kc:5"
python -m experiments.feasibility.repair --source synthetic --student 7 --faults answer,duplicate,timestamp,alias --list-evidence 10
```

合成源有 10 名学生，每人 300 条作答、5 个 KC。可在合成源命令后加 `--faults answer,duplicate,timestamp,alias` 注入错标、重复、跨 KC 时间倒退和别名冲突。别名声明保留在来源台账中，原始物理记录仍可追溯。故障仅供演示、自检，不能用于估计平台错误率。

**复现口径。** 选择数据源只切换展示个案。两个报告均使用原始开发表、冻结划分、refit 参数和 18 人样本计划，各自重跑同一 108 个改答和撤销请求。每个请求计入幸存历史目标和 END 的全部观测 KC，绝对差 >1e-9 才算受影响。两次均复现 **12,690 / 4,651,146 = 0.2728%**，与全量重放最大差 **0 ≤ 1e-12**。

事件级修复耗时为 **p95 15—21 ms**（含原子版本与逐 KC 证据链开销，跨两次独立运行）。每请求热身后测 5 次取中位数，再跨请求取分位数。区间按整毫秒概述两次验收结果，精确计时保留在对应 JSON。单条 `repair` 的耗时仅供诊断。

复核 A1、A3 与隔离回归可执行以下命令。A3 输出路径需为新文件。最后一条命令将需要封存文件的 4 项旧用例拆出，用临时生成的窗口单独复检，未重验真实封存行。

```powershell
Select-String -Path src/memory/*.py,src/knowledge/*.py,src/evidence/*.py -Pattern 'xes|questions,|concepts|selectmask'
python -B -m experiments.feasibility.validate_demo --out experiments/results/demo/a3-rerun.json
python -B -m experiments.feasibility.verify_demo
```

版本语义见 [纠错协议 v2](PROTOCOL_CORRECTION.md)，历史对照见 [Phase 0 分析](research/phase_0_auditable_memory/08_experiment_analysis.md)。下文为历史研究记录，其中的封存测试命令不属于 WO-A 复现流程。

## WO-B · 复核暂缓点与校准口径

从项目根目录运行 `python -B -m experiments.audit_recommendation_churn`。命令只读冻结的 5,000 个决策点和原汇总，逐点按两份 top-5 的集合差核算换题数，生成[分组与校准明细](experiments/results/recommendation/wo_b/churn_audit.json)。解读见 [churn 报告](experiments/results/recommendation/churn/report.md)。

C 的全部暂缓、部分暂缓、无暂缓分别为 1,352、283、3,365 点，工单两项加权还原误差为 0。E 因历史重选须保留全暂缓项，三项还原误差为 0。同一 ranker 用 refit 和 C11 状态选题，统一按 refit 标尺评价时，区间匹配率分别为 100% 和 4.884%。这项指标不能用于推断学习效果。

## WO-C · 逐 KC 收缩先验

在根目录运行 `python -B -m experiments.kc_prior`，生成[一页报告](experiments/results/priors/ladder.md)、[内层曲线与折外区间](experiments/results/priors/report.json)、逐折先验表（本地 `experiments/results/priors/prior_table.csv`）和逐学生统计（本地 `experiments/results/priors/student_sufficient_stats.jsonl`）。重跑会比对已有产物，若内容不同则保留原文件并报错。

开发源折 0—3 共 11,563 名学生、3,557,113 题。按同一 capped 口径，整体 Brier 分别为 C11 **0.267636**、训练常数 **0.163226**、冻结 refit **0.161634**、逐 KC 先验 **0.157943**。相对 refit 改善 **0.003692**，学生簇配对 95% 区间为 **[0.003576, 0.003804]**，未触发 <0.001 停止线。按题数加权，最短可用历史为 0 的题目贡献了 99.56% 的净改善。

五个外折均在内层选中 α=5。只换初始状态 m0，沿用逐折 refit 的正确率换算与截断，G、T、S 不变。训练中从未出现的 KC 才退回该折全局 L0，跨折去重为 **24 / 860 个 KC**，共 34 次 KC 观察。未扩网格，未改动现有模型默认值。

## 环境与数据

- 项目根目录：`.`，在此目录运行以下命令。
- 使用 Python 3.10 或更高版本。01、02 脚本需要 `pandas`；Baseline 指标需要 `numpy`，初步实验绘图需要 `matplotlib`。
- 原始 XES3G5M 数据位于 `data/raw/XES3G5M/`。`src/paths.py` 自动定位数据集。正式训练验证使用原有五折文件；测试采用用户确定的**窗口级封存**口径，见下文。
- `data/processed/events_sample.jsonl` 只包含 Question Level 前 1000 个序列窗口，共 145,693 条事件，不是全量文件。

## 数据单位与字段

Question Level 的一条记录是一道题的一次作答；原生 KC Level 可将其展开为多个知识点观察，且两种数据的窗口截断点不同。两种粒度分别读取、转换和对账，不互相当作无损替代。BKT 可以从题目作答产生多个 KC 状态更新，但题目作答仍只计一次；由题目数据衍生的 KC 指标要与**原生 KC 文件**的指标分开报告。

| 字段 | 当前理解与处理 |
| --- | --- |
| `fold` | 训练验证文件为 0—4，原始测试文件为 -1。参数在 Fold 0—3 中选择，Fold 4 独立验证，测试只用于最终评价。 |
| `selectmask` / `position_role` | 有效记录的 1 为评价目标；-1/0 且题目 ID 有效时为真实历史；题目 ID 为 -1 是填充，不写入事件 JSONL，但在报告中计数。原始测试 Q/KC 文件没有掩码，保存为 `null` / `unspecified`。 |
| `is_repeat` | 原生 KC Level 保留原始标记：1 是同题后续知识点，不是再次作答。Question Level 不存在原生 `is_repeat`；BKT 从题目展开时生成的标记只用于该次展开。 |
| `source_file`、`source_row`、`window_index`、`position` | 保留来源文件、从 0 开始的 CSV 数据行、该学生在同一源文件中的窗口序号和窗口内位置。 |

不能仅按时间戳删除事件，也不能把窗口位置数视为去重后的真实交互数。

## 代码与脚本

- `scripts/01_explore_dataset.py`：探索目录、字段和示例序列。
- `scripts/02_check_data_quality.py`：检查前 1000 行的基础数据质量。
- `scripts/03_build_learning_events.py`：将前 1000 个 Question Level 窗口写入样本 JSONL。
- `scripts/04_validate_events.py`：验证样本 JSONL 的基本字段与计数。
- `scripts/05_analyze_full_dataset.py`：统计 Question Level，生成 `xes_dataset_profile.json`。
- `scripts/06_compare_levels.py`：对比两种数据组织形式的首行示例。
- `scripts/07_analyze_kc_level.py`：统计 KC Level，生成 `kc_level_profile.json`。
- `scripts/08_audit_kc_windows.py`：统计全部学生窗口，详细检查窗口最多的 30 名学生及学生 7601 的跨窗口相同事件组合，不修改原始 CSV。
- `scripts/09_standardize_all_events.py`：分别流式转换训练验证与原始测试的 Question/KC 数据，输出四份全量 JSONL 和统计报告；烟测写入独立目录。
- `scripts/10_validate_standardized_events.py`：四份 JSONL 分别与对应原始 CSV 逐条对账，检查填充、来源、Fold 与角色。
- `src/data/learning_event.py`、`src/data/xes_loader.py`：题目级事件和流式解析。
- `src/data/kc_observation.py`：含题目、知识点和来源的原生 KC 观察；也支持从一个 LearningEvent 派生 KC 观察，派生与原生数据不混同。
- `src/data/event_store.py`：Question/KC 的原始 CSV 与标准化 JSONL 统一流式读取接口 `iter_records`。
- `src/data/knowledge_state.py`：单个学生、单个知识点的掌握概率、观察次数、更新时间与最后证据 ID。
- `src/data/learner_memory.py`：证据记录、题目级原子更新、记忆版本、显式暂缓、冲突记录与历史状态查询。
- `src/knowledge/estimator.py`：固定参数 BKT 与按学生、知识点分别维护状态的 `BKTTracker`。
- `experiments/baselines.py`：17 组预先固定的全局 BKT 参数选择、Fold 4 验证与窗口级封存测试。
- `experiments/window_scorer.py`：按原始测试滑窗逐行评分，保留窗口来源；当前窗口目标只预测和评分。
- `experiments/evaluate_kt.py`：固定种子抽取 25 名学生，输出逐题、逐 KC 日志和状态曲线。
- `experiments/audit_test_gap.py`：核对原生 KC 测试文件与滑窗目标数的首题差额，输出独立审计 JSON。
- `src/evidence/evaluator.py`：按去重后的逻辑题目事件维护逐 KC 原始答案历史，形成首次冲突、持续冲突、返回及普通作答的可解释决策。暂缓答案也写入历史。
- `experiments/evidence_cases.py`、`experiments/audit_boundary.py`：提取25人案例和局部曲线；审计训练验证题目级相邻窗口边界别名，不修改原始数据。
- `experiments/evidence_study.py`、`experiments/analyze_evidence.py`：同口径回放原 BKT、全 `w=1` 记忆、逐 KC 暂缓、整题暂缓及保留边界对照；输出决策、校准、跳变、恢复和分层报告。
- `experiments/evidence_test.py`、`experiments/analyze_test_calibration.py`：按窗口级封存协议评价独立测试目标并绘制校准图。
- `experiments/synthetic_shift.py`、`experiments/verify_evidence.py`：运行隔离的合成状态切换实验，核验决策追溯、独立重放、幂等、别名评分及全 `w=1` 等价性。
- `experiments/diagnose_cold_start.py`：只读既有预测与日志，按窗口内同 KC 历史长度与预测分箱分层，诊断封存测试的冷启动与校准。
- `experiments/conflict_audit.py`：只读 Fold 4 决策日志，检验"两次一致后的一次反向多为噪声"这一前提，并给出匹配基线。

固定参数 BKT 先根据旧状态计算当前作答的正确概率，记录预测，再用当前答案做贝叶斯更新和学习转移。`BKTStep.predicted_correct` 是答案进入模型**之前**的值；`state` 是更新后供下一次预测使用的值。对多知识点题，先计算全部 KC 的事前预测，再统一更新。题目级预测采用 KC 概率**等权均值**，这只是简化聚合 Baseline，不是真实联合答题概率。LearnerMemory 每道题决策只增加一个版本，重复事件提交幂等；显式暂缓增加版本但不改变掌握概率。

测试窗口中只有当前窗口标为历史的真实位置可更新状态，目标答案只用于评分，不在当前窗口更新。后续窗口可以把先前作答作为它的历史；这是用户最终选定的**窗口级封存**，与跨全测试集永久封存不同，也不能把结果直接当成 [pyKT 的逐题测试流程](https://github.com/pykt-team/pykt-toolkit/blob/main/pykt/datasets/data_loader.py)的同口径指标。

17 组全局参数在 Fold 0—3 依次按题目级 AUC（主）、Brier（次）、ACC（辅助）筛选，选中 C11：`P(L0)=0.30`、`P(T)=0.05`、`P(G)=0.20`、`P(S)=0.05`。ACC 阈值固定为 0.5；单一类别时 AUC 记为不可计算。Fold 4 未参与选参，原始测试目标答案没有用于选参。测试窗口中有 4,782 个与本窗口目标具有相同题目、知识点组合和时间戳的疑似历史位置，评分时保守排除；排除依据不含目标答案。

在项目根目录运行：

```powershell
python -m scripts.08_audit_kc_windows
python -m scripts.09_standardize_all_events
python -m scripts.10_validate_standardized_events
python -m experiments.evaluate_kt
python -m experiments.baselines
python -m experiments.evaluate_kt --baseline-report experiments/results/bkt_baseline/report.json --output-dir experiments/results/pilot_25_c11
python -m experiments.audit_test_gap
python -m unittest discover -s tests -v
```

其他数据脚本可用 `python -m scripts.03_build_learning_events` 等命令运行；03 会重写现有样本文件，05、07 会重写对应统计文件。

统一读取接口 `src/data/event_store.py` 的 `iter_records(path, level=..., format=...)` 接收 Question/KC 的原始 CSV 或标准化 JSONL，逐条返回 `LearningEvent` 或 `KCObservation`；读取原始 CSV 时可用 `include_padding=True` 单独取得 `PaddingPosition`。`LearnerMemory(student_id).process_event(event, params)` 返回整题各 KC 的事前预测与更新结果，并原子增加一个版本；`defer_event(event, reason)` 留下暂缓版本，`trace_evidence(event_id)` 与 `state_at(version, kc_id)` 用于追溯。`experiments/baselines.py` 读取原始五折与测试滑窗，输出选参、验证、测试报告及目标预测 JSONL；`experiments/evaluate_kt.py` 输出25人的逐题/逐KC CSV 和曲线。以上命令会重新计算对应结果，运行前可通过各脚本的 `--help` 查看独立输出目录参数。

## 已运行的基准实验

| 数据与粒度 | 评分位置数 | AUC | ACC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Fold 4，题目级 | 889,261 | 0.6182 | 0.5608 | 0.2205 |
| Fold 4，题目衍生 KC | 1,027,520 | 0.6127 | 0.5417 | 0.2241 |
| Fold 4，原生 KC | 1,027,620 | 0.6127 | 0.5417 | 0.2241 |
| 独立测试，题目级 | 1,102,810 | 0.5529 | 0.3443 | 0.2677 |
| 独立测试，题目衍生 KC | 1,274,309 | 0.5517 | 0.3397 | 0.2683 |
| 独立测试，原生 KC 窗口 | 1,270,391 | 0.5830 | 0.4457 | 0.2457 |

原生 KC 测试窗口比原始 `kc_level/test.csv` 少 3,918 个目标位置，逐学生核对恰为 3,613 人各自首题展开后的 KC 位置数；[pyKT 的窗口生成代码](https://pykt.org/pykt-team.github.io_old/docs/_modules/pykt/preprocess/split_datasets.html)跳过首题，核验见 `experiments/results/bkt_baseline/native_kc_target_gap_audit.json`。测试题目正确率约 79.56%，恒预测正确的 ACC 为 0.7956，明显高于当前 BKT 的 0.3443。该固定全局参数 Baseline 的冷启动与校准仍需改进，不能声称它在所有指标上优于简单基线。完整选参、验证、测试报告与逐题预测在 `experiments/results/bkt_baseline/`；测试结果不用于重新选参。

## 2026-11-26 证据约束记忆实验

第一版规则固定为 `first_conflict_binary_v1`：同一学生、同一 KC 最近两次**不同逻辑题目**的原始答案一致，而当前答案相反时，首次冲突 `w=0`，该 KC 跳过贝叶斯观测和学习转移；若下一次同 KC 仍相反，则为持续冲突 `w=1`，只完整更新本次；答回原参照后结束冲突轮次。首次暂缓的答案仍进入原始历史。多 KC 题先对全部 KC 作事前预测，再逐 KC 决策，整题仅评分一次、记忆仅提交一个版本。整题对照只在**任一 KC 首次冲突**时令全部 KC 的 `w=0`；仅有持续冲突时仍完整更新。`w=1` 的记忆路径逐次等价于原 BKT。

接口调用顺序为 `EvidenceEvaluator.decide(LearningEvent) -> tuple[EvidenceDecision, ...]`、`LearnerMemory.process_decisions(event, C11, decisions) -> MemoryUpdate`、`EvidenceEvaluator.commit(event, decisions) -> None`。第一步读取历史与当前答案形成每个 KC 的阶段、权重和理由；第二步根据更新前状态记录所有 KC 的本题预测，再原子写入状态、证据和单个版本；只有第二步成功后才提交原始答案历史。`MemoryUpdate.kc_decisions` 可逐 KC 查询来源、事前/事后状态和跳变，`trace_evidence` 与 `state_at` 可按事件或版本追溯。Fold 4 回放读训练验证原始 Question CSV，测试脚本读窗口 CSV，输出路径见下方命令及结果目录。

行为证据是原始答案及来源，证据充分性记录最近一致历史的支持数，规则决策记录阶段、理由与 `w`；日志另记事前概率的 `m(1-m)` 作为**伯努利方差代理**，并非经校准的知识状态不确定性或真实证据可靠性。时间间隔只用于分层，不改变第一版权重。规则是可检验的冲突暂缓策略，不能称为真实偶然失误识别器。

从项目根目录可重跑各阶段；完整回放和日志占用较多时间及磁盘空间：

```powershell
python -m experiments.evidence_cases
python -m experiments.audit_boundary
python -m experiments.evidence_study --folds 4 --output experiments/results/evidence_v1/fold4
python -m experiments.analyze_evidence
python -m experiments.synthetic_shift --per-condition 1000
python -m experiments.evidence_test --output experiments/results/evidence_v1/test
python -m experiments.analyze_test_calibration
python -m experiments.verify_evidence
python -m unittest discover -s tests -q
```

`experiments/results/evidence_v1/` 保存案例、149 条训练验证边界别名及来源、Fold 4 逐题/逐 KC 决策日志、恢复片段、校准图、独立测试逐题预测、合成报告和验收报告。边界别名需同时匹配相邻窗口、学生、题目、KC 集合、答案与时间戳；Fold 4 的 28 条别名均为目标位置，折叠后仍以首次答案进入前缓存的预测评分。物理目标数保持 889,261，按唯一逻辑目标计分的敏感性口径为 889,233。原生 KC Level 仍单独报告，不与题目衍生 KC 混计。

| 数据与题目级方法 | 目标数 | Brier ↓ | AUC ↑ | ACC ↑ |
| --- | ---: | ---: | ---: | ---: |
| Fold 4 原 BKT / 全 `w=1` 日志 | 889,261 | 0.220533 | 0.618205 | 0.560815 |
| Fold 4 逐 KC 首次冲突暂缓 | 889,261 | 0.221834 | 0.610708 | 0.561040 |
| Fold 4 整题首次冲突暂缓 | 889,261 | 0.221661 | 0.610652 | 0.561365 |
| 独立测试原 BKT / 全 `w=1` 日志 | 1,102,810 | 0.267698 | 0.552915 | 0.344308 |
| 独立测试逐 KC 首次冲突暂缓 | 1,102,810 | 0.267958 | 0.551174 | 0.344539 |
| 独立测试整题首次冲突暂缓 | 1,102,810 | 0.267885 | 0.551223 | 0.344689 |

Fold 4 的逐 KC 暂缓为 45,950 / 1,027,490 次可更新 KC 观察（4.47%），涉及 43,783 / 889,233 道逻辑题；6,623 / 111,261 道可更新多 KC 题出现混合 `w`。在 7,418 个完整的“首次冲突及后五次同 KC 作答”片段中，逐 KC 方法的平均 `ΣJ` 从 BKT 的 1.0233 降至 0.4797，其中 `J=|本次决策后概率−读取答案前概率|`，首次暂缓的 `J` 恒为 0；另有 38,532 个观察不足片段单列。恢复以各方法首次冲突前状态为自身参照，主容差 ±0.05，±0.03/±0.10 做敏感性分析；上述是真实日志上的**模型轨迹**，没有真实掌握标签。

合成实验每个切换方向 1,000 条、切换前两次和切换后十次作答，种子及发射概率见 `synthetic_report.json`。符合切换前估计状态条件的 `1→0` 序列有 904 条，十次内检出率 BKT 99.45%、逐 KC 97.57%，已检出延迟中位数分别 1、2；`0→1` 有 964 条，分别为 100%、99.90%，中位数 2、3。首答未触发冲突组和切换前历史不一致组的数量、比例、检出延迟分别在合成报告中列出，并保留在合格分母。潜在切换标签不进入评估器；这种人为突变不等于真实学习或真实偶然失误。

抽取25名案例学生及28名实际存在边界别名的学生做验收：21,350 / 21,350 条逐 KC 决策追溯完整，100 / 100 对 `(版本,KC)` 独立重放状态一致，636 / 636 次幂等检查通过，18,352 次全 `w=1` 更新与 BKT 等价；单元测试共37项通过。独立重放使用与在线处理相同的逻辑事件、别名表和目标保留规则。以上是指定样本与检查范围的通过率，不能外推为所有可能数据均无错误。

**当前结论：**首次冲突暂缓能减少定义内的局部状态跳变，但在 Fold 4 和独立测试上均未改善主要 Brier 指标或 AUC，合成状态变化的检出有所延迟。当前结果不足以证明证据可靠性机制有效，也不能推断个性化推荐有效；后续需要分析冷启动、校准及更合适的证据机制，并另设推荐效果实验。

## 2026-11-26 冷启动诊断

诊断脚本只读已有预测与日志，不改变模型、规则、协议或原始数据。结论：测试口径下 **79.3% 的题目级目标在自身窗口内没有任何同 KC 历史**（KC 观察级 77.5%），这一层预测均值 0.4295、实际正确率 0.7858、Brier 0.2953，单独贡献总 Brier 0.2677 的 87.5%。Fold 4 的同一冷启动层占 41.8%、Brier 0.2853，与测试几乎相同，因此 0.2205 与 0.2677 的差距主要来自**冷启动目标占比**，而非模型质量。

| 分层（窗口内同 KC 历史次数） | Fold 4 占比 / Brier | 测试占比 / Brier |
| --- | ---: | ---: |
| 0 | 41.8% / 0.2853 | 79.3% / 0.2953 |
| 1 | 20.2% / 0.1944 | 6.6% / 0.1869 |
| 2 | 12.0% / 0.1836 | 4.1% / 0.1726 |
| 3—5 | 16.8% / 0.1566 | 6.3% / 0.1425 |
| 6—10 | 7.5% / 0.1494 | 3.0% / 0.1400 |
| 11+ | 1.7% / 0.1464 | 0.7% / 0.1325 |

测试 KC 级有 81.3% 的预测落在 [0.00, 0.45)、均值 0.4192，而同一批作答正确率为 0.7807，属系统性低估。仅按分层重校准（上界，使用测试标签，不可作为结果或调参依据）可把 Brier 降到 0.1623（历史长度分箱）或 0.1610（预测概率分箱），优于 Fold 4 的 0.2205。

根因是参数选择协议与评价协议不匹配：C11 的 `P(L0)=0.30` 在状态跨窗口累积的 Fold 0—3 上按 AUC 选出，预热后几乎不起作用；在每窗重置的口径下它决定了近八成目标的预测。要让冷启动预测达到 0.7858，需要 `m=(0.7858-0.20)/0.75≈0.781`；用 Fold 4 冷启动层反推是 0.767。**下一步应在 Fold 0—3 上用与测试同构的每窗重置方式重选 `P(L0)`（或按知识点基础正确率分层），Fold 4 验证后再评价测试；测试答案不参与选择。**题目难度只能从 Fold 0—3 的经验正确率估计，`metadata/questions.json` 只有题型与知识点文本路径，`kc_routes_map.json` 提供 KC 名称。完整分层、校准分箱与图见 `experiments/results/diagnostics/cold_start/`。

## 2026-11-28 首次冲突前提检验

第一版规则的前提是"同一 KC 近期两次一致、本次相反"多为噪声。本检验只读 `fold4/decision_log.jsonl`，在**原始答案**层面回答：冲突之后，下一次同 KC 作答更可能回到参照答案还是沿着冲突答案？共 45,950 次首次冲突（与 `process_report.json` 的 45,950 一致），其中 30,572 次有后续同 KC 作答、15,378 次右删失（33.5%）。

| 参照 a | 历史延续时下一次仍为 a | 出现冲突时下一次仍为 a | delta |
| --- | ---: | ---: | ---: |
| 1（先两次答对） | 0.8831 | 0.7054 | −0.1777 |
| 0（先两次答错） | 0.5690 | 0.2876 | −0.2814 |

两类冲突都压低了参照答案的重复概率，说明它们都携带信息；但**决策方向相反**：

| 冲突类型 | 次数 | 回带率（下一次 = 参照 a） | 95% 区间 | 下一次 = 冲突答案 |
| --- | ---: | ---: | --- | ---: |
| 先两次答对、本次答错 | 34,999 | 0.7104 | [0.7045, 0.7162] | 0.2896 |
| 先两次答错、本次答对 | 10,951 | 0.2961 | [0.2857, 0.3066] | 0.7039 |

- 前一类：下一次大概率仍答对（71.0%），把掌握概率维持在原有水平（暂缓）比按一次错误大幅下调更接近实际。
- 后一类：下一次大概率继续答对（70.4%），**暂缓会挡住一次真实的恢复**；应当立刻应用这次正确作答。
- 第一版对两类都设 `w=0`，收益与损失互相抵消，这正是 Fold 4 与测试上净效应接近零（Brier 差 ≤0.0013）的原因。

分层显示该不对称在各时间间隔上稳定（a=1 为 0.65—0.73，a=0 为 0.25—0.32），因此主要因素不是时间；同题重复时冲突回带率更低（0.4423 对 0.6151），可作为附加条件。后续 2 次同 KC 作答内至少回带一次的比例为 0.7891。

结论只描述原始答案的转移规律，不是性能结论，也未使用测试集。报告见 `experiments/results/evidence_audit/`。据此，下一版规则应改为**非对称**：仅对"先两次答对、本次答错"暂缓，"先两次答错、本次答对"直接应用；消融必须把两类分开报告。

**2026-11-28 补充（掩码结构，修正对冷启动的解释）**：测试窗口是**滑动窗口、步长 1**——窗口最后一个位置是目标，前 199 个是历史；学生的第一个窗口（无历史）200 个位置全部是目标。等价说法是"每个学生的每次交互恰好被评分一次，**前 200 次没有历史**"。据此 3,613×200 + (383,823−3,613) = 1,102,810，与目标数完全一致。也就是说，**65.5% 的测试目标是"前 200 次交互无历史"的结构性冷启动**，而不是知识点稀疏；在有完整历史的 380,210 个目标里，冷启动占 39.9%、预热 60.1%。同时，`train_valid_sequences_quelevel.csv` 的 `mask_counts` 只有 `"1"`（4,446,374 个位置），**开发集没有任何历史掩码**，因此在 Fold 0—3 上做同协议评价必须按同一滑动规则重建目标与历史，不能直接套用文件里的 200 长度分块。详见 `PROTOCOL.md` §1.1 与 `experiments/results/REVIEW_WO03-05.md`。

## 进度与审计记录

| 状态 | 内容 |
| --- | --- |
| 已完成并有现存统计结果 | 01—07 数据处理与统计脚本；其中 03、04 验证的是样本。 |
| 已修复并运行 | 08 窗口审计。 |
| 已完成并逐条验证 | 四份全量标准化 JSONL、统一读取接口；训练验证 Question 4,446,374 条、原生 KC 5,139,044 条；原始测试 Question 1,102,810 条、原生 KC 1,274,309 条。 |
| 已实现并测试 | KCObservation、KnowledgeState、BKT 预测更新、LearnerMemory 的版本/幂等/暂缓/追溯接口。 |
| 已完成探索性实验 | 固定种子 20261120 抽取 Fold 0—3 的 25 名学生；56 个窗口、8,080 道题、9,336 条题目数据衍生 KC 观察；C00 和选中参数 C11 分别生成逐题/KC 日志与 5 张状态曲线。 |
| 已完成并运行 | 17 候选全量参数选择、Fold 4 验证及独立测试窗口指标；`experiments/results/bkt_baseline/report.json` 状态为 `full`。 |
| 已完成并运行 | 第一版冲突证据评估、逐 KC/整题动态记忆消融、Fold 4 与独立测试、局部状态及合成切换评价、版本追溯验收；详细限制见上一节。 |
| 已完成并运行 | 封存测试冷启动诊断：79.3% 目标无窗口内同 KC 历史，冷启动层贡献 87.5% 的 Brier；结果与图在 `experiments/results/diagnostics/cold_start/`。 |
| 已完成并运行 | 首次冲突前提检验：两类冲突方向相反（回带率 0.7104 / 0.2961），第一版对称暂缓是净效应接近零的原因；报告在 `experiments/results/evidence_audit/`。 |
| 已完成并回归核对 | WO-03 每窗重置回放器：测试前 2,000 窗的 4,786 个目标与既有 C11 预测逐题、逐 KC 完全一致（最大差 0）；只用于工程回归。 |
| 已完成并可复现 | WO-04 Fold 0—3 共 11,563 名学生的外层 5 折、内层 3 折；种子 20261128，`experiments/results/splits/folds.json` 可逐字节重建。 |
| 已完成并运行 | WO-05 只用各外层训练学生的目标标签估计题目与题目衍生 KC 常数，在 3,557,113 个题目目标上作折外预测；产物在 `experiments/results/baselines/constant/`。 |
| 已完成并全量核对 | WO-03b 滑动窗口评价器：测试 383,823 窗重建零失配，1,102,810 个 C11 目标逐项概率差 0；开发集 3,557,113 个目标中前 200 次结构性无历史 2,312,600 个、有历史 1,244,513 个。`capped` 与 `full` 的首 200 次预测相同；见 `experiments/results/reset_protocol_mask_synthesis.json`。 |
| 已完成并分层核对 | WO-05b 训练学生常数基线：整体、有历史层及 0/1/2/3—5/6+ 五层的题目级与题目衍生 KC 级 Brier/AUC；学生充分统计可用于整簇 bootstrap。题目级五层加权 Brier 与整体差 `2.78e-17`，学生目标数合计 3,557,113；见 `experiments/results/baselines/constant/`。 |
| 已完成并分层核对 | WO-06a 固定 C11 的同口径回放：整体/主层/历史 0 层题目 Brier 为 0.267636/0.152330/0.295324；五层计数与常数基线逐项一致，学生级配对区间和充分统计见 `experiments/results/baselines/c11/`。这一步只建立对照，不据整体 Brier 调参。 |
| 已完成并嵌套核对 | WO-06 受约束 refit：固定 G=0.20、T=0.05，仅用内层训练/验证学生估 L0、选 S；五个外层折均选 S=0.150，主层题目 Brier 0.133433，相对训练常数的配对 ΔB=+0.007383（95% 区间 [0.006856, 0.007942]）。逐层区间、profile Brier 与学生级数据在 `experiments/results/bkt_refit/`；未触发“主层不如常数”的条件。 |
| 已完成并过三门 | WO-09 按 PROTOCOL §9 v3 做五组窗口内规则对照，WO-07 依本次指令留作附录。A 组逐目标与 WO-06 概率差 0；五组对齐 3,557,113 个目标；C 暂缓 9,789,784 / 283,783,203 次合格历史 KC 观察（3.4497%）。主层 C−A 的 Brier 增量为 0.000337，预注册预测结论「未建立」；E 的主层 Brier 低于 C，C/D 相对 A 同为负向 ΔB。另有 ΣJ 稳定性收益。详见 `experiments/results/evidence_v2/`。 |
| 已完成 Phase A 步骤 1 | `PROTOCOL.md` §9 v4 在任何 full 结果前冻结。选参链路支持 `--history-mode {capped,full}`，默认 capped；full 输出走新目录并按 full 同层重算训练常数参照。门 1：full C11 覆盖 11,563 名学生、3,557,113 个目标，前 200 次的 2,312,600 个目标逐 `event_id` 与 capped 题目及 KC 概率最大差 0。门 1b：原回归 4,786 个目标最大差 0；capped 五组新目录重跑与冻结报告的 5,140 个数值最大差 0（容差 1e-12）。62 项测试通过；full refit 与 full 五组尚未运行，结论仍为 capped「未建立」。见 `experiments/results/phase_a_step1/`、`phase_a_step1_audit/`、`phase_a_step1_capped_replay/`。 |
| 门 1c 按修正门通过 | 固定前 200 次结构性冷启动 2,312,600 个目标，两模式逐目标概率一致，Brier 0.297926154545；按 full 历史分层的历史 0 层成员另行变化。固定位置 ≥200 的 1,244,513 个目标中，full/capped C11 有 94,780 个题目预测不同，20 个 `event_id` 样本在 `experiments/results/phase_a_wiring/`。full 主层 531,633 个目标，占 14.945631%。跨协议逐层 Brier 仅并列描述，不作为方法改进。 |
| 步骤 2 同前缀门通过 | 固定每名学生前 200 次，共 2,312,600 个目标；沿用旧 refit 每折 L0/S 的 capped/full 逐 `event_id` 题目及 KC 概率最大差 0，两版前缀 Brier 均为 0.17063210322268169（容差 1e-12）。旧 capped 历史 0 层 0.168454 属不同目标集合，不作同值参照。见 `experiments/results/phase_a_step2_prefix_gate_verified/`。 |
| 已完成 Phase A 步骤 2 | full 5 外层 × 3 内层重估：五折与 15 个内折均选 S=0.150，内折极差 0；L0 按训练正确率解析反解。重估整体/主层 Brier 0.161638/0.133664；五层 0/1/2/3—5/6+ 为 0.168610/0.142592/0.141496/0.131230/0.129594，均优于 full 同层训练常数（门 2 通过）。常数整体 0.163226353716，与冻结整体一致；full 主层 531,633/3,557,113=14.945631%。未重估版在本次选中同一参数，指标相同，仅作上界参考、不用于判定。S profile Brier 曲线见 `experiments/results/phase_a_step2_audit_final/`；门 3 通过，65 项测试通过。步骤 3 尚未执行。 |
| 已完成 Phase A 步骤 3 | 在任何 full 五组结果前冻结 `PROTOCOL.md` §9 v5。门 1：A 与 full refit 的 3,557,113 个题目及 KC 预测最大差 0，整体/主层/历史 0 Brier 逐位相同。门 2：A—E 逐 `event_id` 对齐，主层 531,633 个（14.945631%；capped 为 510,506 个、14.351695%）。门 3：C 暂缓 14,702,014 / 409,307,395 次可用学生历史 KC 观察（3.591925%）；门 4：E 种子 20261128 逐目标同频，失配 0。full 主层 A−C ΔB=−0.000345170，学生簇 95% 区间 [−0.000384954, −0.000307426]；整体下界 −0.000059590 > −0.001，主层下界未过 0 或 δ=0.002，按 §7「未建立」，触发 §9 v5 研究转向。E 主层 Brier 低于 C，C/D 相对 A 的 ΔB 同为负向。capped 与 full 是不同协议，指标仅并列。完整五层、跨协议表和区间见 `experiments/results/evidence_full/`；67 项测试通过。 |
| 已完成模块⑤第一阶段 | `PROTOCOL_RECOMMENDATION.md` 冻结以 churn 为主的推荐假设、5,000 个决策点、训练题库和离线回放限制。折 0—1 题库 7,191 题；折 2—3 历史 KC 覆盖 98.46%，候选池中位 6,957 题，可行性四门通过。见 `experiments/results/recommendation/feasibility/`。 |
| 已完成模块⑤第二阶段 | 按 `WORK_ORDER_RECOMMENDATION.md` 冻结 ranker 后，100 点退化试点门 A `T_d` 中位 4（阈值 500）、门 B `1e−4` 伪扰动 churn 中位 0（阈值 0.6），均通过；五题共同 KC 22%，保留无每 KC 上限。5,000 点四档回放中 refit/C churn 为 0.069960/0.069840，相对下降仅 0.1715%，低于预注册 5% 收口线，模块⑤判「机制在推荐层亦无价值」。能力匹配四档均为 1.0，指标在此 ranker 下饱和；E−C 区间跨 0，方向优势未建立。真实后续作答受平台策略混杂，不能据此宣称推荐因果效果。见 `experiments/results/recommendation/ranker_pilot/` 与 `churn/`；91 项测试通过。 |
| 后续研究 | 按 §9 v5 不再尝试 KT 协议或规则变体；模块⑤按推荐协议的 5% 线收口，不改配方重跑。WO-07 留作附录。 |

2026-11-20 的 08 审计在相邻窗口边界发现一组重复候选。仅凭题目、知识点、答案和时间戳还不能判定成因。原始数据保留，正式实验须先明确窗口处理和划分协议。

同日验证：四份 JSONL 的原始 CSV 逐条对账均通过，填充字段异常和学生跨 Fold 数均为 0；现有样本 JSONL 未被覆盖。27 项单元测试通过。25 名学生的探索性题目级指标和学生名单、参数、日志、图见 `experiments/results/pilot_25/report.json` 与 `experiments/results/pilot_25_c11/report.json`；这不构成最终性能结论。

研究评价分两层：知识追踪与记忆质量需报告预测指标、校准、更新合理性、稳定性和追溯能力；推荐效果需与静态画像、历史记录及普通知识追踪推荐方法比较。固定参数 BKT 的功能验证结果不等于正式 Baseline 性能，更不等于推荐效果。
