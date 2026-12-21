# 四模块验收与补齐清单

> 依据：`README.md`、`PROJECT_HANDOFF.md` 第十四—十六节、`experiments/results/` 现有产物，以及 2026-11-26/28 的冷启动诊断与首次冲突前提检验。
> 用途：把"模块做到什么程度算完成"落成可勾选项。每项都有 ID，可直接写进提交信息或周报。
> 投入估算按每天 4—6 小时有效工作计，仅作排序参考。

**进度（2026-11-28）**：E1 已完成。按外部审阅意见，**G1 改记为"提出了非对称候选"，不记为"机制已获验证"**——答案转移规律不能证明"丢弃这次错误"会改善预测。下一步按 `PROJECT_EXECUTION_PLAN.md` v2 的三条链执行（P1 可信基线 → P2 非对称增量 → P3 确认）。
验收判据以 `PROJECT_EXECUTION_PLAN.md` §2.1 的**预注册表**为准；本文件中带"已替换/已删除"标注的条目是被审阅指出不可检验或会诱导过拟合的旧表述。

## 0. 使用方式

- **P0**：不做则后续实验都没有可比性，必须先做。
- **P1**：模块验收的必交项。
- **P2**：增强项，做不完不影响"模块完成"，但要在结论里注明未做。
- 每项格式：`要补什么 → 怎么补 → 产物在哪 → 判定标准`。
- 勾选时机：**产物落盘且判据可复跑**之后再勾，不要"写完代码就勾"。

---

## 1. 公共基础（P0，阻塞①②③）

没有这五项，①②③的所有数字都不可比，模块一律不算完成。

- [ ] **C1 协议冻结文档**
  - 补什么：开发/验证/确认三个集合的角色、窗口重组、历史使用、目标封存、选参规则、报告口径。
  - 怎么补：新增 `PROTOCOL.md`。内容必须明确：Fold 0—3 内按**学生**划分 dev（约 70%）与 val（约 30%）；Fold 4 降级为"二次确认"（它已被诊断咨询过）；独立测试只跑**一次**并在论文中声明诊断阶段读取过。
  - 产物：`PROTOCOL.md`（新增）。
  - 判定：文档中的每个数字都能对应到某个脚本的 `--help` 或输出路径；无"视情况"式表述。

- [x] **C2 每窗重置回放器**（按 `WORK_ORDER.md` WO-03 执行；遵照明确边界，未修改 `evidence_test.py`）
  - 补什么：现在只有测试侧有重置协议（`experiments/evidence_test.py` 内联实现），fold 0—3 上无法复现。
  - 怎么补：抽成 `experiments/reset_protocol.py`，接口 `iter_reset_windows(path, student_ids, folds)` 与 `score(...)`；`evidence_test.py` 改为调用它（行为不变，先跑一次回归比对）。
  - 产物：`experiments/reset_protocol.py`；回归比对报告 `experiments/results/reset_protocol_regression.json`（新旧实现逐目标一致）。
  - 判定：在测试集前 2,000 窗口上，新旧实现的逐目标预测 `1e-12` 内一致。

- [ ] **C3 统一分层器**
  - 补什么：分层逻辑现在只写在 `experiments/diagnose_cold_start.py` 里，各脚本各写一套会漂移。
  - 怎么补：抽成 `experiments/strata.py`，提供 `history_bucket(min_h)`、`Layers`（题目级/KC 级分层累计）。
  - 产物：`experiments/strata.py`；`diagnose_cold_start.py` 改为复用。
  - 判定：重构后重跑诊断，`report.json` 的分层数字与现有文件逐项一致。

- [ ] **C4 配对统计工具**
  - 补什么：现有报告全是点估计，没有区间，也没有"多少学生变好"。
  - 怎么补：`experiments/paired_stats.py`：按学生聚类的 bootstrap（10,000 次）给出 Brier/AUC/`ΣJ` 差值的 95% 区间；输出改善/不变/恶化三态计数。
  - 产物：`experiments/paired_stats.py` + 单元测试 `tests/test_paired_stats.py`（固定种子、已知分布的小样本）。
  - 判定：单元测试覆盖区间覆盖率与三态计数；在现有 fold4 日志上跑通一次，产出区间表。

- [ ] **C5 统一报告 schema**
  - 补什么：各 `report.json` 字段命名不一致，无法自动汇总成表。
  - 怎么补：统一三段结构 `{"protocol": {...}, "methods": {...}, "strata": {...}}`，并写一个 `experiments/summarize.py` 从多个 report 生成 markdown 表。
  - 产物：`experiments/summarize.py`；`experiments/results/summary/` 下的自动汇总表。
  - 判定：论文主表由脚本生成，手改不参与。

---

## 2. 模块② 知识状态估计（工程模块，验收重点是阶梯成立）

现状：固定四参数 BKT + 17 组全局参数选择已完成，选参口径与评价口径**不一致**（累积 vs 每窗重置），无参数可辨识性报告，无先验阶梯。

- [ ] **B1 协议对齐的四参数重估**（P0，接 C1/C2）
  - 怎么补：新增 `experiments/select_params_reset.py`。外层按学生划分，内层在训练部分做学生交叉验证，**所有选择只在内层完成，外层每名学生只预测一次**。主拟合固定 `P(G)=0.20`、`P(T)=0.05`（预声明锚点），只估 `P(L0)` 与 `P(S)`；另报 `G∈{0.10,0.20,0.30}` × `T∈{0.01,0.05,0.10}` 敏感性表，**不得据表二次挑选**。损失面用 profile Brier（此前误写为 profile likelihood）。
  - **更正（2026-11-28 外部审阅指出）**：`P(S)=0.05` **不能**由"测试错误率 20.4%"否定。`p₀=G+(1−G−S)L₀` 有三个未知数，单凭总体正确率无法分别识别 `L₀、G、S`；当 `P(L0)=0.78` 时，C11 的隐含错误率约 21.5%，与观测相容。质疑 `P(S)` 的证据只能来自预热层的系统性高估（6—10 次历史层预测 0.8819 / 实际 0.8387；11+ 层 0.9164 / 0.8483）与 `ΣJ` 偏大（1.02），属条件性证据。
  - 产物：`experiments/results/bkt_refit/{report.json, selection_curve.csv, calibration.png}`。
  - 判定：报告里同时出现四条曲线（C11、常数基线、refit 全局、refit+逐 KC 先验），且按 C3 的五个历史层分列。

- [ ] **B2 参数可辨识性报告**（P1）
  - 怎么补：对 `P(L0)` 与 `P(S)` 各做 profile likelihood（固定一个、扫描另一个、记录 dev 上的 Brier）；按学生 bootstrap 重估 200 次，看选中参数的分散程度；标注是否落在平台上（`L0↔G`、`S↔T`）。
  - 产物：`experiments/results/bkt_refit/identifiability.json` + `profile_likelihood.png`。
  - 判定：报**二维 profile Brier**（不是 profile likelihood）、参数的学生重抽样范围、以及各锚点组合的外层预测；明确"一个标准误内的参数跨度"及其对应的预测差。若参数或结论随锚点翻转，写"对约束敏感"，不解释单个参数的心理学含义。（原"能回答是否平台区"无操作定义，已替换。）

- [ ] **B3 先验阶梯**（P1）
  - 怎么补：四级对照——①训练集常数正确率；②全局 `P(L0)`；③逐 KC 收缩先验（Beta 先验 + 经验贝叶斯，样本量 n 小时的收缩强度要写进公式）；④学生能力偏置（学生历史正确率作为 `P(L0)` 的偏移）。**三级和四级是 AUC 的唯一来源**，全局平移不改排序。
  - 产物：`experiments/results/priors/{ladder.json, ladder.md}`。
  - 判定：**所有级别固定列报，不因验证集输赢删级**（原"每级必须严格优于前一级"会利用验证噪声挑模型，已删除）；分别报先验收益、同一先验下证据规则的增量、以及二者交互的聚类区间；逐 KC 先验须报"有多少 KC 因样本量不足退回全局值"。

- [ ] **B4 模型阶梯总表**（P1，接 C5）
  - 怎么补：把 B1/B3 的结果与（可选的）题目条件化 IDEM-lite、DKT/AKT 参照合成一张表，按历史长度分层。
  - 产物：`experiments/results/summary/model_ladder.md`。
  - 判定：表里每一行都能追到某个脚本；最终选定模型的理由写清"稳、可挂权重、可解释"，不能只写"AUC 最高"。

- [ ] **B5 不确定性口径声明**（P2）
  - 怎么补：若声称研究不确定性，报名义 80% 预测区间的经验覆盖率；否则在 `PROTOCOL.md` 明确写"本模块只报校准，不研究不确定性"，并删除文档里"不确定性"的表述。
  - 产物：`PROTOCOL.md` 的相关段落。
  - 判定：全项目不再出现把 `m(1-m)` 称作"不确定性"或"可靠性"的表述。

---

## 3. 模块① 证据可靠性评估（研究重点之一）

现状：`first_conflict_binary_v1` 为手写二元规则，`w∈{0,1}`，只用"近两次一致"这一个特征；未做特征审计、未拟合权重、无 oracle 上界、无校准报告。

- [x] **E1 冲突前提与特征审计**（P0，最便宜的负结果实验）— **已完成（2026-11-28）**
  - 怎么补：`experiments/conflict_audit.py`：从 `fold4/decision_log.jsonl` 提取全部首次冲突，统计下一次同 KC 作答**回到参照答案**的比例（两类冲突分开：两次对后错 / 两次错后对），按历史长度与时间间隔分层；再算各候选特征（间隔、历史支持数、是否同题重复、题目难度、多 KC 数）与"该答案是否在随后 k 次内被推翻"的单变量 AUC。
  - 产物：`experiments/results/evidence_audit/{report.json, report.md, return_rate_by_gap.png}`。
  - **结果**：45,950 次首次冲突（右删失 33.5%）；a=1 回带 0.7104 [0.7045, 0.7162]，a=0 回带 0.2961 [0.2857, 0.3066]；匹配基线显示冲突把参照答案重复概率压低 0.1777（a=1）与 0.2814（a=0）。
  - **G1 判定：仅记为"提出了非对称候选"**——E1 观察到的是答案转移，不是暂缓对预测的收益；是否改善预测由 P2 的五组对照回答。
  - 未做：题目难度特征（需先在 fold 0—3 上估经验正确率）。

- [ ] **E2 连续权重实现**（P1）
  - 怎么补：`src/evidence/evaluator.py` 的 `EvidenceDecision.weight` 改 `float`；新增 `update_weighted(observation, state, params, w)` 实现回火似然（后验 ∝ 先验 × 似然^w）；`src/data/learner_memory.py` 的 `weight not in (0,1)` 校验放开到 `0<w<=1`；明确 `observation_count` 是"按 w 累加"还是"按次累加"，并把选择写进文档（会影响 `state_at` 与分层统计）。
  - 产物：改动 + `tests/test_weighted_update.py`（`w=1` 与 `update()` 等价、`w→0` 极限不退化为 w=0 的硬丢弃、单调性）。
  - 判定：`w=1` 路径与原 BKT 逐次等价（沿用现有断言）；`w=0.5` 的跳变严格介于 `w=0` 与 `w=1` 之间。

- [ ] **E3 权重拟合**（P1，依赖 E1 显示特征有信息）
  - 怎么补：`experiments/fit_weights.py`：logistic 回归，标签为"该答案在随后 k 次同 KC 作答内被推翻"，特征取自 E1；dev 拟合、val 选正则；输出 `w` 的分布与分位数，检查是否退化到 0/1 两端。
  - 产物：`experiments/results/evidence_v2/{weights.json, weight_distribution.png, fit_report.json}`。
  - 判定：以**未参与拟合的后续预测增量**验收；`w` 的分布形状只作描述，不作验收条件（原"不能双峰、ECE 优于 `w≡1`"改为报告项）。

- [ ] **E4 Oracle 上界**（P1）
  - 怎么补：用事后答案构造理想权重 `w_oracle`（评估端专用，绝不进入在线路径），在同一分层下报 Brier，给出"机制离上界距离"。
  - 产物：`experiments/results/evidence_v2/oracle_gap.json`。
  - 判定：事后参照与实测同时出现在一张表里；在线路径的代码里搜不到事后标签的任何读取。**事后权重不得称为"数学上界"**——它不保证优于任何可部署规则。

- [ ] **E5 校准报告与结论冻结**（P1）
  - 怎么补：分层可靠性图 + ECE（冷启动层、预热层分别报）；按 C4 给区间；写成"哪些条件下有效、哪些条件下无效"的结论段。
  - 产物：`experiments/results/evidence_v2/report.md` + `PROTOCOL.md` 的"结论冻结"段落。
  - 判定：结论强度与实验一一对应；若 E1 已判定特征无信息，本项结论为负结论，模块①仍算完成。

---

## 4. 模块③ 记忆更新决策（研究重点之二）

现状：只有 apply 与 defer 两类动作，没有 correct（纠错）；无消融矩阵、无帕累托前沿、无配对区间。

- [ ] **M1 决策空间补全（apply / defer / correct）**（P0）
  - 补什么：`src/data/learner_memory.py` 目前没有回溯修正能力，只有 `record_conflict` 记录冲突而不改概率。
  - 怎么补：新增 `correct(evidence_id, new_value, reason)`：定位证据 → 重算该 KC 自该事件起的状态 → 生成一个 `decision="correct"` 的版本；实现放在 `src/memory/updater.py`（现在为空文件，正好承载模块③），`LearnerMemory` 提供底层重放接口。
  - 产物：`src/memory/updater.py`、`tests/test_correction.py`。
  - 判定：修正后状态与"从未注入该错误证据"的重放轨迹在 `1e-12` 内一致；修正产生独立版本且旧版本仍可查询。

- [ ] **M2 消融矩阵**（P1）
  - 怎么补：`experiments/ablation_matrix.py`：维度 = {硬 `w=0` / 软 `L^w` / **仅 a=1 暂缓的非对称规则**} × {两次对后错 / 两次错后对} × 五个历史层；每格报配对 Brier 与 `ΣJ`。E1 已证明两类冲突方向相反，**非对称规则是与对称规则并列的必做变体**，不是附加项。
  - 产物：`experiments/results/evidence_v2/ablation_matrix.md`。
  - 判定：两类冲突分开的结果可见；能明确说出哪一类带来收益、哪一类带来损失；非对称规则与对称规则的差异有区间。

- [ ] **M3 帕累托前沿**（P1）
  - 怎么补：以 Brier、检出延迟、`ΣJ` 为三轴，标出每个机制变体（C11、全 `w=1`、硬暂缓、软权重、整题暂缓、边界保留）。
  - 产物：`experiments/results/evidence_v2/pareto.png` + `pareto.json`。
  - 判定：**非劣效不是"区间跨 0"**。事前定义 $D=\mathrm{Brier}_{新}-\mathrm{Brier}_{基线}$ 与容忍量；只有 $D$ 的 95% 区间**上界**小于容忍量才称"预测不劣"；`ΣJ` 下降另验，不能替代预测门槛。

- [ ] **M4 孤立翻转合成实验**（P1）
  - 补什么：现有 `synthetic_shift.py` 只测状态切换，不测"单次扰动"。
  - 怎么补：`experiments/synthetic_flip.py`：在稳定掌握序列中注入一次孤立反向作答，测"状态被带偏的幅度"与"回到正确轨迹所需次数"，与 `synthetic_shift` 的检出延迟并列报告。
  - 产物：`experiments/results/synthetic_flip/report.json`。
  - 判定：与 `synthetic_shift` 合成一张"抵抗扰动 × 响应变化"的权衡表。

- [ ] **M5 停止规则**（P1）
  - 怎么补：把停止规则写进 `PROTOCOL.md`：①两版机制迭代上限；③帕累托上无点同时不劣于基线即冻结。
  - 判定：文档存在且被引用过（周报里出现过"按 M5 冻结"）。

---

## 5. 模块④ 证据追溯与纠错（工程模块，验收是 100% + 闭环）

现状：追溯、版本、幂等、原子性已完成并通过（21,350/21,350、100/100、636/636、18,352/18,352）；缺自动纠错闭环、注入实验、归因、成本测量。

- [ ] **T1 验收检查脚本化**（P1）
  - 怎么补：`experiments/verify_evidence.py` 已存在，把它产出的四项检查固化成一条可复跑命令并纳入 `unittest`；报告里明确"检查的是指定样本，不外推"。
  - 产物：`experiments/results/evidence_v1/verification/report.json`（已有）+ `README.md` 命令段。
  - 判定：一条命令可复现四个 100%；`tests/` 里有对应测试。

- [ ] **T2 自动纠错闭环**（P0，与 M1 同一实现）
  - 怎么补：检测（冲突/异常更新）→ 定位证据链 → 标记可疑 → 修正 → 版本记录，串成一次完整流程；`src/memory/trace.py`（现为空）承载"定位与归因"部分。
  - 产物：`src/memory/trace.py`、`experiments/results/correction/{report.json, examples/}`。
  - 判定：三个真实案例**只作可追溯演示**（日志冲突没有真实错标标签，不能声称"纠错正确"）；正式验收用 T3 的注入实验。版本可回查、每步有可点击事件 ID。

- [ ] **T3 注入—检出—修正实验**（P1）
  - 怎么补：`experiments/inject_faults.py`：注入四类故障（答案错标、证据重复、时间戳错序、别名误折叠），报**检出率与误报率**、修正后轨迹误差。
  - 产物：`experiments/results/correction/injection.json`。
  - 判定：检出率与误报率同时报告（只报检出率不合格）；修正后误差在容差内。

- [ ] **T4 证据归因 top-k**（P2）
  - 怎么补：`LearnerMemory.explain(version, kc, top_k)`：按对状态变化的贡献排序列出证据 ID。
  - 产物：接口 + 单元测试 + 一份示例。
  - 判定：对一个已知构造的序列，归因结果与人工构造的贡献顺序一致。

- [ ] **T5 成本测量**（P2）
  - 怎么补：记录每个事件的内存与耗时，画随事件数增长曲线。
  - 产物：`experiments/results/correction/cost.json`。
  - 判定：能回答"追溯是否使单事件开销增长一个数量级"。

---

## 6. 模块⑤ 习题推荐器（只做接口预留，本清单不展开）

- [ ] **R1 上下文接口**（P1）
  - 怎么补：定义 `RecommendationContext`（学生 ID、KC 状态快照、记忆版本、证据链入口），放在 `src/recommendation/context.py`；前四个模块的验收要求是"能构造出这个上下文"。
  - 判定：不读原始 CSV 也能构造；字段与 `LearnerMemory` 的查询接口一一对应。

- [ ] **R2 题目—KC 索引**（P1，容易踩坑）
  - 注意：`metadata/questions.json` 的 `kc_routes` 是**中文文本路径**，不是 KC ID；`kc_routes_map.json` 是 1,175 个 KC 名称。题库索引应从训练事件聚合题目→KC 集合，而不是直接读元数据去匹配名称。
  - 产物：`experiments/results/item_index.json`（题目 → KC 集合、经验正确率、出现次数）。
  - 判定：索引覆盖训练集中出现过 1 次以上的题目；与 `data/processed/events_train_valid_question.jsonl` 抽样核对一致。

---

## 7. 技术债（P2/P3，做不做不影响模块验收，但影响交接）

- [ ] **D1 架构文档与代码不一致**：`src/memory/updater.py`、`src/memory/trace.py`、`src/pipeline.py`、`tests/test_pipeline.py` 为空，但 `PROJECT_HANDOFF.md` 第三节的架构图声称它们承担③④。二选一：补成薄适配层（推荐，正好配合 M1/T2），或改架构说明。
- [ ] **D2** `scripts/_init_.py` 文件名是单下划线，应为 `__init__.py` 或删除。
- [ ] **D3** `experiments/results/evidence_v1/fold4/process_report.json` 约 10 万行；新报告应把逐片段明细拆到独立文件。
- [ ] **D4** 每完成一项，更新 `README.md` 的进度表与 `PROJECT_HANDOFF.md` 的对应章节（沿用现有约定，不要另开记录文件）。

---

## 8. 执行顺序

| 波次 | 内容 | 依赖 | 出口判据 |
| --- | --- | --- | --- |
| 第 1 波 | C1—C5、E1 | 无 | 协议冻结、回放器与分层器可复用、拿到两类冲突回带率 |
| 第 2 波 | B1、B2、B3 | C1/C2/C3 | 得到协议对齐的四参数与先验阶梯；知道冷启动层与预热层各改善多少 |
| 第 3 波 | E2、E3、E4、E5 | E1 显示特征有信息 | 软权重上线、与 oracle 的差距量化、结论冻结 |
| 第 4 波 | M1、T2、T3 | 无（可与第 3 波并行） | 纠错闭环跑通 3 个真实案例 + 注入实验 |
| 第 5 波 | M2、M3、M4、B4 | 第 2/3 波 | 消融矩阵 + 帕累托前沿 + 模型阶梯总表 |
| 第 6 波 | R1、R2、D1—D3 | 第 4 波 | 推荐上下文可构造，技术债清理 |

**最小可交付集（如果时间只够做一半）：** C1、C2、C3、E1、B1、B3、M1、T2、M3。这九项做完，四个模块都能给出"有区间、有对照、有边界"的结论。

---

## 9. 验收判据速查

| 模块 | 一句话判据 | 允许的负结论 |
| --- | --- | --- |
| ① | 权重由开发集拟合、分布不退化、与 oracle 的差距已量化 | 特征无信息 → 结论为"该数据上冲突不携带可校准可靠性" |
| ② | 阶梯每级严格优于前一级，参数不落平台区，选定有理由 | 神经模型不优于 refit BKT（须同协议、同预算） |
| ③ | 帕累托前沿上存在同时不劣于基线且 `ΣJ` 更低者 | 全部变体落在"稍差/稍好"对角线 → 结论为稳定性收益 |
| ④ | 四项检查 100% + 注入闭环 + 检出率与误报率同时报告 | 无（工程模块不允许负结论） |
