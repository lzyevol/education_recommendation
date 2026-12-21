# T01 项目冻结与资产审查

日期：2026-12-11（北京时间）。本报告审查 EDU-MEM-P0-001 开始前的仓库状态。审查与后续实验只使用 Fold 0—3；未加载测试事件或测试标签。

## 冻结记录与恢复边界

项目根目录原本没有 `.git`，`git status --short --branch` 返回 `fatal: not a git repository`。因此不存在可检查的分支、提交或未提交文件，也不能执行工单所说的“恢复至冻结前 Git 状态”。按研究者允许的唯一偏离，未初始化一个会立即纳入约 19.8 GB 历史产物的 Git 仓库，而是生成了 [全量 SHA-256 清单](freeze_manifest.sha256) 和 [清单元数据](freeze_metadata.json)。清单涵盖创建本 Phase 0 目录前的 **4,543 个文件、19,844,700,923 字节**；清单自身的 SHA-256 为 `6aa25781b6de36b6e4d1ca31b0e198078dca9e1d86415e26db753f32e95d911a`。本目录的新报告、代码和实验产物不属于冻结清单。原有文件保持原位且只读。清单可逐文件检测以后是否发生改变；它不保存文件内容，若原件损坏，仍需外部备份才能重建字节。

关键冻结标识：

| 对象 | SHA-256 |
| --- | --- |
| `PROTOCOL.md` | `86cb070caa8633db2cb29fe4d700fdce1f6669b72f3555114d6f14ad4b09864c` |
| `PROTOCOL_CORRECTION.md` | `755510fe7c36b4ef9d299fd5e502d4a0f53b0ff27b4374cb25ec902db9fec708` |
| `experiments/results/splits/folds.json` | `bea32a02610ba202b6f937e55d531300d80ba3eac288434e0eeb8c7ba697c18d` |
| `experiments/results/bkt_refit/report.json` | `af4f3b154dbe06f9eb87b7b72d670f0c16fceea36c1e3341244f5519fd3e95b3` |
| `data/processed/events_train_valid_question.jsonl` | `ed5b83320fab4e9c1e78f93d55e748027cc632f8b43dc8ad85615c5b31b92635` |
| `data/processed/observations_train_valid_kc.jsonl` | `4125cd3a109cc4dc7b2288188513b25e6c64f456e2349ed3d37169a1af69c704` |

运行环境：Windows / PowerShell，Python 3.14.6、NumPy 2.5.1、pandas 3.0.5、SciPy 1.18.0、Matplotlib 3.11.1；本环境未安装 pytest 或 scikit-learn。既有测试采用 `unittest`。项目未提供根目录的 `requirements.txt` 或 `pyproject.toml`，因此以上是本次实际环境，不应冒称原实验的完整环境锁定。

## 数据与协议

`data/processed/xes_dataset_profile.json` 记载原训练验证题目序列 14,453 名学生、4,446,374 个有效序列位置，含 Fold 0—4；位置可能跨窗口复用，不能当作独立原始交互。此次开发仅取 Fold 0—3，协议 `PROTOCOL.md` §1.1 记载相应 11,563 名学生、3,557,113 个目标。`capped` 协议的每个目标从先验重新开始，学生前 200 个目标无历史，其余目标最多使用前 199 次交互；与 `full` 是不同协议，不能把两者差异解释为方法收益。旧划分文件及冻结协议保持只读。

纯 BKT 参数固定为 `P(G)=0.20`、`P(T)=0.05`、`P(S)=0.15`。**源数据 Fold 0—3** 与开发学生上的 **5 个外层折 0—4** 是两套编号；源数据 Fold 4 不参与此次实验，外层折 4 的开发学生则必须纳入。`experiments/results/bkt_refit/report.json` 的外层折 0—4 `P(L0)` 依次为 `0.9155689793343889`、`0.9145831513372646`、`0.914629895526737`、`0.9135987278092271`、`0.9152858947477807`。修订实验须按目标所属外层折取值，不能使用 `src/knowledge/estimator.py` 的默认参数，也不能走 `LearnerMemory.process_decisions` 的证据权重路径。

## 模块资产分类

| 模块 | 分类 | 依据与 Phase 0 用法 |
| --- | --- | --- |
| `src/data/` | 直接复用，局部适配 | `LearningEvent`、`KCObservation` 保留题目、KC、来源行和位置；开发数据读取需按 Fold 0—3 过滤，按 `capped` 重建目标窗口。 |
| `src/knowledge/estimator.py` | 直接复用核心 BKT 公式 | `update()` 是纯 BKT 贝叶斯更新与学习转移；必须显式传入本次固定参数。 |
| `src/memory/trace.py`、`src/data/learner_memory.py` | 需要适配 | 已有事件、状态与版本记录以及证据查询，但没有本实验所需的独立 `capped` 修订参照和完整下游依赖查询。 |
| `src/memory/updater.py` | 仅归档保留作能力参照 | 现有纠错沿已记录权重重放单 KC；不能作为本次不加权的 B1 正确性参照。 |
| `src/evidence/` | 暂时停止使用 | 原证据可靠性权重和暂缓决策不是此次研究对象。 |
| `src/recommendation/` | 仅归档保留 | 下游推荐实验有历史价值，本阶段不扩大推荐实验。 |
| `src/pipeline.py` | 仅归档保留 | 文件大小为 0 字节，不是可复用的运行管线。 |
| `experiments/` 及 `experiments/results/` | 读取配置与既有证据，结果归档保留 | 复用 `reset_protocol.py` 的窗口语义和 refit 参数；11-26 至 12-08 的既有产物只读，不覆盖。 |
| 既有研究文档 | 读取并核实 | `PROTOCOL*.md`、`README.md`、`PROJECT_HANDOFF.md` 记录协议与研究经过；结论要与数值报告交叉核对。 |

## 追溯机制的实际能力

| 能力 | 判定 | 代码证据与边界 |
| --- | --- | --- |
| 唯一事件标识 | 部分支持 | `LearningEvent.event_id` 非空；`LearnerMemory._existing()` 拒绝同一记忆内同 ID 不同内容。KC 证据 ID 用来源文件、行、位置、KC 组成。没有独立平台级作答 ID，也没有跨学生的全局唯一性证明。 |
| 原始证据查询 | 支持 | `LearnerMemory.trace_evidence()` 按题目事件 ID 取提交记录；`trace.locate_evidence()` 按 KC 证据 ID 查原始观察并拒绝歧义。 |
| 状态更新记录 | 支持 | `MemoryUpdate` 记录前后状态和 `BKTStep`。 |
| 历史版本管理 | 支持当前实现范围 | `memory_version`、`update_history` 与 `state_at(version,kc)` 提供版本查询；现有修正追加版本，原记录保留。 |
| 状态依赖查询 | 部分支持 | 可从 KC 时间线和 `CorrectionUpdate.replay` 推断受影响后缀；没有一般化的“事件→各目标状态→下游决策”依赖索引。 |
| 证据撤销 | 部分支持 | `EvidenceCorrection(kind="duplicate")` 可在既有单 KC 纠错语义下排除一条 KC 证据；没有本工单定义的整条多 KC 事件 Revoke API。 |
| 状态重新计算 | 部分支持 | `correct_evidence()` 可重放一个 KC 并提交修正版本，但依赖原有 recorded weight；不能充当此次纯 BKT、逐目标 `capped` 的独立参照。 |

## 经核实的旧结论与待验证主张

详细逐项证据见 [02_legacy_claims_matrix.md](02_legacy_claims_matrix.md)。现有 `bkt_refit` 的改善来自旧 C11 基线参数和评价协议的修复，不能计作证据加权机制的独立创新。旧证据规则在已冻结的 capped/full 对照下没有建立预注册的预测改善。推荐纠错与 churn 报告属于特定操作性实验，不能自动推出真实平台有历史证据修订需求。已有代码能做部分单 KC 修正，并不证明新研究问题已有独立学术贡献；文献空白与常规基线的上限分别留待 T02 和 T05/T06 验证。
