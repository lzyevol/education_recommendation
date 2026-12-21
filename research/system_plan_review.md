# 系统交付周审查 · 第 0 步

2026-12-15 · 对应[系统周工单](../WORK_ORDER_SYSTEM_WEEK.md)（12 月 21—25 日） · **CONDITIONAL GO，待确认后进入 S1**

建议交付一个能在本地跨进程运行的教师复核工具。保留五项交付和轻量 SQLite。现有代码能处理一次受控修订，但还不能保证关掉进程后继续复核、保存教师决定、按版本复现报告。

**建议确认三项决定。**

1. **分开验收累计记忆与窗口状态。** 两者共用冻结的逐 KC 初值，分别对照各自的内存参照。教师默认看 capped END，历史版本与证据链可单独查。
2. **报警只生成待核记录。** 真实来源要有教师明确的动作、值和理由才能写入。无人值守演示用受控合成重复和预置裁决。四类都检测，本周教师写入先做整题改答、撤销。
3. **缩小存储与演示范围。** 全开发集做审计对账，空库现场演示用固定合成小库。只存可重建的版本、证据和当前状态，历史窗口按需计算。原估时合计 5.5 天，另有审查和逐项确认，已超 5 个工作日。

## 1. 现有资产能支撑哪些交付，缺什么

依据 [README 的 WO-A—C](../README.md)、[交接文档第 29—31 节](../PROJECT_HANDOFF.md)及下列源码和冻结结果。以下为静态审查与已有数据复核，未执行 S1—S5。

| 交付 | 可复用的入口 | 还缺什么 |
| --- | --- | --- |
| S1 统一入口与存储 | [来源工厂](../src/data/sources/__init__.py)的 `create_source`、[Source](../src/data/sources/base.py) 的 `iter_events`、[LearnerMemory](../src/data/learner_memory.py) 的 `process_event`、`process_decisions`、`state_at` | 仓库尚无 `src.system` 和 Store。缺来源隔离、冻结模型加载、按学生持久化及恢复、事务和新进程验收。README 要写明运行目录、Python 和依赖、数据及冻结文件的前置条件。 |
| S2 审计与队列 | [trace.py](../src/memory/trace.py) 的 `EvidenceDetector.observe`、[correction_study.py](../experiments/correction_study.py) 的 `_frozen_alias_claims` 与 `_clean_evaluation` 已给出检出与计数依据 | 来源接口尚未统一提供折叠声明。缺稳定的 finding ID、持久化审核状态、明细 CSV、分母和涉及学生数对账。旧实验还会选样，系统只复用检测和计数。 |
| S3 教师修订 | [repair.py](../experiments/feasibility/repair.py) 的 `evidence_rows`、`parse_revision` 可定位整题。[correct_event](../src/memory/updater.py) 已调用 `correct_evidence`，支持原子提交。[trace_event_version](../src/memory/trace.py) 可查逐 KC 重放链 | 缺 finding 到原事件、教师裁决、版本的持久关联。旧 `run_repair` 从原始流重建、热身并多次复制计时。[旧报告](../experiments/results/demo/report.md)的状态表展示修订前 END。新报告应读已提交版本，显示修订后状态与对比，不能再次修改。 |
| S4 接入契约 | [XES 适配器](../src/data/sources/xes3g5m.py)、[合成适配器](../src/data/sources/synthetic.py)已有 `describe`、`kc_names`。[LearningEvent](../src/data/learning_event.py) 和 [KCObservation](../src/data/kc_observation.py) 已校验字段、生成证据 ID | 缺两份可照填的映射、单位、顺序、缺失值和降级说明。对上游可选、对内部必需的来源定位字段要说明由谁生成。 |
| S5 演示与讲稿 | [demo.py](../experiments/feasibility/demo.py) 有名称回退和表格，[demo_workload.py](../experiments/feasibility/demo_workload.py) 有固定负载，[validate_demo.py](../experiments/feasibility/validate_demo.py) 有重放验收 | 缺跨进程空库脚本、可重复命中的案例、失败退出、各步和总耗时、讲稿。旧 demo 选择合成源也会重跑开发集 108 次修订，不能直接用作教师入口。 |

## 2. 哪些可以砍，哪些必须加

**保留日常复核所需的最小流程。** S1 先交导入、查状态与版本、按证据明确改答及报告读数。S2 再接审计，S3 接审核决定和前后对比。工单把 `audit` 同时列在 S1、S2，建议在 S2 验收实际计数，S1 不交空命令。

| 本周取舍 | 理由与替代方案 |
| --- | --- |
| 砍掉由报警直接自动纠错 | [重复来源核查](../experiments/results/correction/duplicate_audit/report.md)发现 282 对同题、同 KC、同时间但答案不同的物理记录。逻辑键不能裁定重复。答案异常也不提供正确答案。单独传 `--finding` 只能预览或执行已有的明确裁决。真实改答须提供 0/1，撤销须指明哪一条，均保留理由。 |
| 时间倒退、误折叠先支持复核和转交 | [Revision](../experiments/feasibility/revision_baselines.py) 的窗口修订只支持 modify/revoke。时间更正需要可信时间和单调校验，恢复别名需要确未提交的原事件、前驱及全部 KC 的封存权重。缺条件时列明阻断原因，保留原有底层 API 和测试。 |
| 增加来源、输入快照、模型与审核记录的绑定 | 两源都有学生 7，同种子合成源的不同故障配置还会复用事件 ID。用来源和输入快照区分，保存顺序、内容摘要、模型文件摘要和命令范围。同 ID 同内容才幂等，内容冲突拒绝。多源同库时，未指明来源且匹配不唯一就停止。 |
| 增加跨进程、写入失败和重试检查 | 原有[事件级测试](../tests/test_event_correction.py)覆盖内存回滚。还应模拟数据库写到一半失败、进程重开、修订后重复导入，以及两个 finding 指向同一事件。验证无半条版本、无重复提交、无有效更正被冲掉。 |

**建议排期**为 S1 2.5 天、S2 1 天、S3 0.75 天、S4 0.25 天、S5 0.5 天。S1 共用的定位和报告读取能减少 S3 工作量，S4 只整理已验证映射。合计 5 天，未留确认等待余量。每项仍单独停报，等待导致延期就如实调整日期。

## 3. 哪些地方会冲突

### 状态与模型

[纠错协议 v2 §7.2—7.5](../PROTOCOL_CORRECTION.md)规定整题单版本、原权重重放、累计版本链及独立 capped 视图。按下表分别验收。

| 读数 | 约定与对照 |
| --- | --- |
| 累计版本 | 原顺序、原决策权重，沿用 `correct_event`。以同输入同初值的 `LearnerMemory.state_at(version, kc)` 为准。旧记录和权重不可改，报警不能改写学习决策。 |
| 教师状态与报告 | `state` 默认与报告同取该版本 capped END，另提供显式累计查询。有效序列前 200 个目标无历史，此后至多前 199 条，排除与目标同题、同有序 KC、同时间的历史。END 没有目标键。按[独立全量重放](../experiments/feasibility/revision_baselines.py)同初值复核。撤销会令窗口补入其他事件，须检查题目之外可能受影响的 KC。 |

**逐 KC 初值还没有贯通。** [WO-C](../experiments/results/priors/ladder.md)五折均选 α=5，[评分器](../experiments/reset_protocol.py)支持 `prior`。但 `LearnerMemory.process_event/process_decisions`、`updater._prepare_replay`、`revision_baselines._target_state` 及 [B4 缓存与重放](../experiments/feasibility/repair_baselines.py)仍取标量 `params.initial_mastery`。只在报告末端替换显示值会导致修订前后用错先验。

建议 S1 先用与存储无关的可选逐 KC 初值接口，把首次写入、修订重放和窗口重置接到同一张冻结表。保留旧调用的标量默认行为。只读取[划分](../experiments/results/splits/folds.json)、[refit](../experiments/results/bkt_refit/report.json)和[先验表](../experiments/results/priors/prior_table.csv)的 `m0`，固定 G=0.20、T=0.05、S=0.15。按学生所属外层评价折查找，训练未见 KC 回退该折 L0。缺文件、缺折或文件不匹配时明确报错，不重估。

**可直接验收的例子。** 学生 7 在开发源 Fold 0，属于外层评价折 1。旧报告中零历史 KC 1 的初值为 0.91458315，冻结表为 0.86908466。多 KC 例题中的 34、36 分别从 0.95000000、0.91767648 起步。用这三个点检查是否误用了源折或全局值。合成源没有可验证的跨源 KC 映射，建议明确用冻结外折 0 的全局 L0 做演示回退，并标注无对应外折。外部数据接入前须约定模型与 KC 映射，不能按相同数字套用先验。

### 审计与修订

依据[校准记录](../experiments/results/correction/calibration/report.json)和[纠错协议 §§3—6](../PROTOCOL_CORRECTION.md)，按物理到达顺序审计，不能先按时间排序或去重。合法边界声明由[既有台账](../experiments/results/evidence_v1/boundary_audit.json)按实际来源位置关联，禁止检出器自己生成声明再证明正确。结构报警隔离出后续统计历史，不能据此自动删除作答或更改权重。

**S2 现成对账表**来自[预检 JSON](../experiments/results/correction/preflight/report.json)及[逐学生统计](../experiments/results/correction/preflight/clean_student_stats.jsonl)。已重新汇总这份明细。范围为未注入源 Fold 2—3 的 5,781 人、1,778,473 个物理事件。

| 报警类型 | 报警数 | 涉及学生 | 可适用数 | 计数单位 |
| --- | ---: | ---: | ---: | --- |
| 疑似重复 | 17,538 | 3,378 | 1,778,417 | 非别名事件 |
| 时间倒退 | 0 | 0 | 1,772,636 | 有上一条已接受逻辑事件的非别名事件 |
| 别名误折叠 | 0 | 0 | 56 | 实际折叠声明 |
| 统计异常 | 1,367 | 1,121 | 220,553 | 结构通过、同 KC 已有至少 5 条前史的单 KC 作答 |

四类合计涉及 **3,787 名不同学生**。统计异常沿用严格大于 2.302585092994046 的冻结阈值。旧[总报告](../experiments/results/correction/report.md)只在全流表列出前三类。第四类须对照 `_clean_evaluation`，不能取源 Fold 0—1 校准值 1,812 / 274,770、独立阴性 17 / 2,694 或注入检出 2 / 64。全开发源 Fold 0—3 及多 KC 扩展读数另列范围与差异。无适用证据标「不可估」。本次核对发现校准分数文件哈希相符，当前 `trace.py` 整文件哈希与校准时不同，不能仅靠文件名断言检测行为一致，S2 应逐学生对账。

## 4. 哪些验收门可能过不了

以下是风险判断。除 A1 的当前扫描和上述冻结数据复核外，本周各门均待实施后实测。

| 门 | 风险 | 主要失败方式与验收办法 |
| --- | --- | --- |
| S1 重复 ingest | 中 | 重试误增版本或修订后回灌原答案。在修订前后各导入同一输入两次，逐学生核对物理事件、版本数、修订链和当前状态。保留不同位置但内容相同的待核记录。 |
| S1 重启一致 | 高 | 存表格四舍五入值、丢失版本顺序或重启换了先验。关闭进程后重开同库，逐字段比较，掌握概率也须完全一致。保留未舍入双精度值。 |
| S1 与内存一致 | 高 | 混用累计与窗口、首个或修订后的 KC 用错初值。覆盖两源、零历史、多 KC、回退、199/200 边界和撤销补位。同口径概率最大差 ≤1e-12，计数、时间、证据 ID 完全一致。**一旦发现不一致，立即停报首个差异的来源、学生、版本、KC、两值与最大差，不调容差。** |
| S1 单版本与旧版 | 高 | 整题多 KC 部分提交，或恢复时把修订当新作答。成功仅 +1，所有旧版 `state_at` 不变。第二个 KC 或数据库写入失败时，版本、状态、链和审核决定全部回滚。 |
| S1-1 存储隔离 | 中 | 业务层直接执行 SQL。用同一组导入、查询、修订测试替换 SQLite 为内存 Store，替换时不改 `src/memory`、`src/knowledge`。 |
| S1-2 来源隔离 | 低 | **本次按原命令实扫 0 命中，含注释。** 名称、原列和来源映射留在适配层。后续每次交付复扫。 |
| S2 四类计数与 CSV | 高 | 按 KC 展开后重复计报警，或把全开发集与源折 2—3 混比。按上表同范围逐类逐学生核对。结构报警一个事件一个 finding，多 KC 明细共用 ID。CSV 保留工单全部字段、完整证据 ID、可读理由与建议，名称缺失回退 ID。按源及范围列出差值与原因。 |
| S3 重复 5 次 | 高 | 每次审计换 ID，或只按 ID 吞掉不同裁决。固定来源快照、规则类型、原事件及必要的 KC，生成稳定 ID。首次成功后跨进程再执行 5 次，均返回首次版本，状态和链不变。不同有效更正拒绝覆盖。同一版本报告的前后值、受影响 KC 和证据链可重现。 |
| S4 两源契约 | 中 | XES 用 `uid/questions/responses/timestamps/concepts`，合成用 `user/item/score/ts/skill`，均可在 `describe` 核对。标明非负整数 ID、0/1、正毫秒、非空有序且不重复的 KC、从 0 起的来源行与位置。无 KC 用平台标签或教师标注子集，其余隔离且不算掌握度，报覆盖率。用时、重试当前未接入，`is_repeat` 仅为题内 KC 展开标记。 |
| S5 空库一键 | 高 | 学生 7 不在源折 2—3，旧示例翻答也非报警。用下述受控路线，实测从建库到报告落盘的总时长，分步留日志。5 分钟为讲稿长度，工单未规定全量导入速度。 |
| 全套回归与只读边界 | 高 | [旧验证器](../experiments/feasibility/verify_demo.py)只准写入 `results/demo`，直接运行旧发现命令又有 4 项会打开封存文件。S1 先复用隔离逻辑，系统验证仅放行 `experiments/results/system/` 下的新运行目录与临时夹具，保护旧 demo 和所有冻结文件。 |

本次 A1 核对命令如下。

```powershell
Select-String -Path src/memory/*.py,src/knowledge/*.py,src/evidence/*.py -Pattern 'xes|questions,|concepts|selectmask'
```

**S5 建议演示路线。** 新建独立空库，不删除用户数据库。固定合成种子、学生 7 和 `duplicate` 注入。各命令在新进程打开同一库，走完 `ingest → audit → review → state → correct → report`，脚本从实际队列取 ID，核对注入台账后再执行预置的撤销决定。未命中就报告失败，不用台账伪造报警。合成数据每人 300 条，重复在序号 61，END 只看 101—299。撤销后应展示历史窗口首处差异和逐 KC 链，明确当前 END 未变。合成 alias 只是异常声明，原行仍在，不能当成已丢失事件再补一次。

**讲稿的三个数只引用 [WO-A 固定基准](../experiments/results/demo/report.md)。** 原全局先验下，18 人的 108 个独立受控请求，受影响格为 **12,690 / 4,651,146 = 0.2728%**，分母按请求累计幸存历史目标与 END 的全部观测 KC，以绝对差 >1e-9 计影响。与独立重放最大差 **0 ≤ 1e-12**。两次独立运行 **p95 15—21 ms**，含 B4、原子版本与逐 KC 证据链，不含本周 SQLite 落盘和进程启动。单列系统实际耗时。不得把这些数字当成新模型实测、线上时延承诺或真实故障率。

## 5. 持久化是否过度设计

**保留 SQLite。** 教师关掉进程再打开还能按原 ID 查到证据、改前状态和自己的决定，这是系统交付的直接价值。只存最后一张状态表会丢失这些信息。建议仅做以下三件事。

1. **按来源和学生顺序保存。** Store 封装输入快照、原始事件与证据定位、原始权重及必要的物理台账、版本与修订日志、最新逐 KC 状态、审核记录。按学生流式处理 11,563 人、3,557,113 题，不把全库放进内存。
2. **按版本重建。** `LearnerMemory` 构造器禁止预填历史。按需对单个学生依版本顺序调用原有接口，保留原事件与索引的对应关系，重放所有已生效修订。窗口按需计算，不保存每版本的「全历史目标 × 全 KC」矩阵。
3. **一次事务落库。** 用预期版本检查冲突。在隔离记忆中完成 `correct_event` 后，将版本、逐 KC 状态、重放链与 finding 处理结果一起提交。报告按已提交版本读取，生成失败可单独重试。暂缓通用数据库框架、后台服务、并发集群与新界面。

**交付环境还要实测一次。** [src/paths.py](../src/paths.py) 在导入时查找本地数据目录，旧窗口模块会间接引入它。合成演示应延迟加载真实来源依赖，明确所需的冻结配置，验证缺少原始 XES 表时的行为。旧 `demo.report_path` 也只允许旧 demo 结果目录，系统另用限定出口。

## 6. 现在做系统、写论文，还是先找导师

**建议确认以上范围后直接做系统。** 导师已明确验收目标。先让另一位使用者从空库复核一条记录、查看版本并复现报告。可用这条流程和样例 CSV 与导师确认谁有裁决权、平台能否给稳定作答 ID 和题目到 KC 映射。真实平台接入前再定权限与数据边界，不把未知需求变成本周额外开发。

[Phase 0 决策](phase_0_auditable_memory/10_research_decision.md)已否决把现有修订维护方案作为方法论文主线。[churn 报告](../experiments/results/recommendation/churn/report.md)也写明自身标尺能力匹配恒为 1、跨提供者 churn 不可比。WO-C 的折外 Brier 收益不能证明推荐效果或教师节省时间。本周不改模型、阈值、ranker、证据权重或既有结果。

**审查到此停止。** [上一轮回归](../experiments/results/demo/regression_wo_c.json)记录 159 项通过，其中 155 项为原输入，4 项为临时合成窗口复检。这是基线，本次未重跑。仅新增本审查文档，未编写系统代码、未打开测试集。待确认三项决定后再启动 S1。
