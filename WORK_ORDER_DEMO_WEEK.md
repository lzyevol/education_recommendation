# 本周工单：把能力做成可演示的东西（12-14 → 12-18）

> 上位依据：`10_research_decision.md`（NO-GO 的边界）、`KT_FINAL_SUMMARY.md`、`PROTOCOL_CORRECTION.md`。
> 本周不做研究，只做交付：把已经验证的能力包成一条命令 + 一页报告，并补两处口径。
> 三项任务，按顺序做，每项完成后停下汇报。

## 本周目标

一条命令，从原始表出发，输出一页人类可读的报告，包含：
**改一条历史记录会怎样**（影响了哪些状态）+ **改完多久恢复**（耗时）+ **恢复是否精确**（一致性）。

三个必须能复现的数字：**18.6 ms / 0.27% / 1e-12**。

---

## WO-A：Adapter + 修复命令 + 端到端 demo（3 天）

### A1. 数据源适配层（`src/data/sources/`）

新增三样，**不改任何既有模块的语义**：

| 文件 | 内容 |
| --- | --- |
| `base.py` | `Source` 接口：`describe()` 返回字段映射；`iter_events(**filters)` 产出 `LearningEvent` |
| `xes3g5m.py` | 包装现有的 `src/data/xes_loader.py`，**不要重写解析逻辑** |
| `synthetic.py` | 一个 10 名学生 × 300 事件 × 5 个 KC 的合成源，列名故意与 XES3G5M 不同（如 `user,item,skill,score,ts`），并支持注入四类故障（错标、重复、时序错乱、别名冲突） |

**硬门 A1**：`src/memory/`、`src/knowledge/`、`src/evidence/` 中不得出现任何具体数据源的名字或列名。
用一条命令自证：

```powershell
Select-String -Path src/memory/*.py,src/knowledge/*.py,src/evidence/*.py -Pattern 'xes|questions,|concepts|selectmask'
```

输出必须只有注释或零命中。这条门的作用是证明"换数据源不改下游"。

### A2. 修复命令（`experiments/feasibility/repair.py`）

```powershell
python -m experiments.feasibility.repair --source xes3g5m --student 8572 --revise modify:<evidence_id>:0
python -m experiments.feasibility.repair --source synthetic --student 7 --revise revoke:<evidence_id>
```

支持的修订语义（与 `PROTOCOL_CORRECTION.md` 一致）：

- `modify:<evidence_id>:0|1` — 改答案
- `revoke:<evidence_id>` — 撤销该观察

输出必须包含：

| 字段 | 说明 |
| --- | --- |
| `affected_states` / `total_states` | 受影响状态数 / 全部状态数（受影响定义：`|m_after − m_before| > 1e-9`） |
| `max_abs_difference` | 与全量重放的最大差，必须 ≤1e-12 |
| `repair_ms_median` | 连续 5 次的中位耗时，另给 p95 |
| `b1_replay_ops` / `b4_replay_ops` | 全量重放与检查点+局部重放的重放次数 |
| `consistency_pass` | 布尔 |

复用 `src/memory/updater.py` 的 `correct_evidence()`，**不要另写一套修复逻辑**。

### A3. 一页报告（`experiments/feasibility/demo.py`）

```powershell
python -m experiments.feasibility.demo --source xes3g5m --student 8572 --out experiments/results/demo/report.md
```

报告必须包含四块，纯 markdown、无交互步骤：

1. **当前状态**：该学生各 KC 的掌握概率、观察次数、最后证据 ID；
2. **证据链**：最近 10 条作答，带来源行号与窗口位置；
3. **影响预览**：对指定的一条历史记录，改前/改后的状态对比，标出受影响的 KC；
4. **三个数字**：一致性最大差、修复耗时、受影响比例。

### WO-A 验收门

| 门 | 判据 |
| --- | --- |
| A1 | 上述 `Select-String` 命令零命中（或仅注释） |
| A2 | 两个数据源都能跑通同一条命令，参数只差 `--source` |
| A3 | 在 20 组随机 `(学生, 证据)` 上，`max_abs_difference` 全部 ≤1e-12，且 `affected_states` 与独立计算一致 |
| A4 | 耗时是 5 次的中位数，且给出绝对量级（毫秒），不得只报相对值 |
| A5 | 报告可由一条命令生成，无需人工编辑 |

---

## WO-B：模块⑤ 口径收尾（0.5 天）

1. **三分法**：把"探针被暂缓"拆成 `all_deferred` / `partial` / `none`，并校验
   `overall_churn == (partial×churn_partial + none×churn_none) / total`，误差必须为 0。
   当前 `probe_deferred_point_count=1635` 与 `probe_deferred_kc_observation_count=1735` 不一致，
   就是因为缺这一步。
2. **两条指标限制**写进 `experiments/results/recommendation/churn/report.md`：
   - 能力匹配恒为 1.0 是 ranker（`−|p−0.7|`）构造出来的，非劣效门形同虚设；
   - churn 跨提供者不可比：随机与难度匹配天然为 0，C11 的 0.0218 来自预测近似常数，不代表更稳定。
3. **补一段素材**：同一 ranker 用不同状态校准，推荐质量差 16 倍——C11 的推荐题在 refit 尺度上只有
   4.9% 落在 [0.6,0.8]，refit 自身是 70%。单独成段，作为"校准错了会怎样"的证据。

---

## WO-C：逐 KC 收缩先验（1 天）

- 训练学生统计每个 KC 的正确率，折外生成（每个外层折一份）；
- 收缩：`p_kc = (c_kc + α·p̄) / (n_kc + α)`，`α ∈ {5,20,50,100,200}` 在**内层**选；
- 只作用于初始状态 `m0`，`G=0.20 / T=0.05 / S=0.15` 不变；
- 报五个历史层的 Brier 与整体，附学生簇区间；报"有多少 KC 因样本量不足退回全局值"。

**门 C**：折外整体相对 refit 的改善。若 **<0.001**，如实写"收益可忽略"并**停止调参**，不再扩大 α 网格。

---

## 禁止事项

1. 不改 `PROTOCOL*.md` 的任何阈值；不改已冻结的划分与结果目录。
2. 不用测试集；不做推荐算法；不碰证据加权机制。
3. 不在 WO-A 里实现新算法——只做封装与报告。
4. 不为了通过门而放宽 `1e-12`，不删任何一类故障或指标。
5. 合成数据里注入的故障只能用于演示与自检，**不得**写成"真实平台的错误率"。

## 汇报格式

```
任务：WO-A / WO-B / WO-C
命令：
产物：
WO-A 门：A1 零命中 / A2 两源可跑 / A3 20 组最大差 / A4 耗时中位 / A5 一条命令
WO-B：三分法加权误差 / 是否已写入两条限制 / 16 倍素材
WO-C：折外整体 Brier / 相对 refit 改善与区间 / 退回全局值的 KC 数 / 是否触发停止条件
测试总数：
卡住的地方：
下一步：
```

## 完成定义

- 一条命令能对两个数据源生成报告，且报告里的三个数字可复现；
- `Select-String` 自证下游不依赖具体数据源；
- WO-B 的加权误差为 0、两条限制已写入；
- WO-C 有折外数字（无论正负）；
- 全套测试通过，README 与 HANDOFF 已更新。
