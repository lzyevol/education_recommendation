# T02 文献与研究空白调查

检索和核实日期：2026-12-11。检索词包括 *open learner model revision / negotiated learner modelling / learner model correction / knowledge tracing historical correction / provenance / retroactive event / incremental view maintenance / xAPI voiding / knowledge tracing unlearning*。先查近三年正式发表研究，再追溯直接相关的经典工作和规范。共形成 **15 项候选**（见 [逐项矩阵](04_research_gap_matrix.csv)）；其中正式论文 10 项、预印本 0 项、标准或工程资料 5 项。对 6 篇直接相关的正式论文进行了原文段落与方法/局限深读（Zapata-Rivera 2007、Van Labeke 2007、Bull 2016、Buneman 2001、Budiu 2023、Krivich 2026），另深读 xAPI 与 Fowler 的工程规范。其余候选至少核实出版信息和相关的摘要/指定章节。矩阵逐行给出链接和可定位的原文位置。检索不是系统综述，不能以“没搜到”证明领域中不存在工作。

## 最接近问题的已发表研究

1. **Zapata-Rivera 等，2007，EI-OSM。** 原文将评价证据、学习者/教师/系统提出的评估主张组织成可检查的论证结构，教师可以基于证据覆盖判断；报告了 8 名代数教师/评估人员的可行性研究。[原文摘要和引言](https://myweb.fsu.edu/vshute/pdf/shute%202007_b.pdf#page=1)及 [结论](https://myweb.fsu.edu/vshute/pdf/shute%202007_b.pdf#page=26)直接覆盖“状态应有来源”和“用户可以修正模型中的主张”。它研究的是评估主张与人机交互，所查原文未给出固定 BKT 参数下撤销一条历史作答后所有时点状态与全量重放逐值一致的算法或成本比较。这个狭窄差异不能反推该研究没有修正能力。

2. **Van Labeke、Brna、Morales，2007，xOLM。** [原文](https://oro.open.ac.uk/34571/1/2007%20-%20Opening%20up%20the%20Interpretation%20Process%20%28IJAIED%29.pdf#page=1)展示事件证据、学习者信念与论证路径，允许学习者质疑模型解释。作者在 [Discussion: Dynamic versus Static Open Learner Model](https://oro.open.ac.uk/34571/1/2007%20-%20Opening%20up%20the%20Interpretation%20Process%20%28IJAIED%29.pdf#page=29)明确说历史轨迹可视化、前后回放和证据定位存在一致性与交互难题；这说明历史状态问题早已被提出。该段谈的是表示与交互难题，不能直接当作数值重放算法的性能缺口。

3. **Bull，2016，多源协商式学习者模型。** [原文“Negotiated and other types”](https://link.springer.com/article/10.1186/s41039-016-0035-3)列出直接编辑、补充证据和协商模型内容的已有系统。Next-TELL 保存每条证据的时间、来源、数值、权重和对各能力的贡献；LEA's Box 扩展正在以让学生纠正或讨论被认为不准确的同伴评价为目标，见 [“Negotiating learner models with multiple data sources”中的证据列表段](https://link.springer.com/article/10.1186/s41039-016-0035-3)。这是对 RQ1 和 RQ2 的强反例：不能声称教育研究尚未考虑证据追溯或修正。原文主要给出多源协商与示例，并未在本次阅读的段落中比较固定参数 BKT 的历史 Modify/Revoke 与 B1—B4 的误差、耗时、维护成本。

4. **Krivich 等，2026，KT 历史事件替换诊断。** [正式论文](https://www.mdpi.com/2079-9292/15/21/4975)在 11 个深度 KT 模型上进行时间一致性检查，并在 ASSISTments 2017 的每模型 50 段历史、33 名学习者上替换选中事件，测量后续预测变化；[§5.2、§6.2、§6.6](https://www.mdpi.com/2079-9292/15/21/4975)明确指出替换会改变后续状态且结果依赖替换策略，作者也说明替换出的历史可能不真实。它是“历史输入变更影响后续预测”已有实证工作的直接反例；其目标是解释和诊断，不是可审计的正式修订交易，也没有证明替换后状态维护比常规重放更好。此论文使用自己的测试历史，**本工单没有因此访问本仓库测试集**。

5. **Buneman、Khanna、Tan，2001，数据来源。** [ICDT 原文](https://homepages.inf.ed.ac.uk/opb/papers/ICDT2001.pdf#page=1)形式化区分“哪些输入影响输出存在”和“输出值来自何处”。它证明来源追溯的核心概念是数据库领域经典问题；适用对象为数据库查询结果，不是现成的学习者状态修复程序。声称仅提供事件到状态来源链就是新理论，需要先与这类工作比较。

6. **Budiu 等，2023，DBSP。** [PVLDB 正式论文](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf#page=1)把输入变化后的视图增量维护系统化；[Algorithm 4.6](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf#page=5)给出转换算法，含插入、删除和丰富查询算子。论文还讨论 [维护状态和重新部署的成本](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf#page=7)。这对“增量计算本身是创新”的说法是强反证。它没有以教育 BKT 事件链为案例；是否能在本项目具体状态与成本要求下直接替代 B2—B4，必须实测或给出严格映射，不能仅凭理论题名断言。

## 标准与通用工程先例

- [ADL xAPI 1.0.3 §2.3 Statement Lifecycle / Voiding](https://github.com/adlnet/xAPI-Spec/blob/1.0.3/xAPI-Data.md#232-voiding)将学习经历记录视为不可变证据，使用带原 Statement ID 的新撤销记录让旧证据失效。规范明确以错误等原因撤销已发记录；这为学习事件历史修订提供**可核实的规范级需求**，但不提供本项目的状态重放算法，也不说明 XES3G5M 或某教学平台中撤销发生的频率、人工工时或损失。
- [Fowler《Event Sourcing》](https://martinfowler.com/eaaDev/EventSourcing.html)说明完整重建、历史查询、修正事件后重放及快照。[《Retroactive Event》](https://www.martinfowler.com/eaaDev/RetroactiveEvent.html)更明确给出迟到、拒绝和错误事件的语义，并指出快照和选择性重放等优化。因此 B1—B4 的通用思想已有工程先例；只有可证实的教育特有约束和强基线未解决的瓶颈，才可能支撑进一步贡献。
- [Microsoft Azure Event Sourcing pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing)也明确列出补偿事件、失效旧事件、快照、构建和维护成本，以及物化视图的最终一致性边界。这是独立于 Fowler 的现行工程资料，但没有给教育 KT 状态的精确重放成本。
- [W3C PROV-O Recommendation](https://www.w3.org/TR/prov-o/)已有 `used`、`wasGeneratedBy`、`wasDerivedFrom`、`wasRevisionOf` 与失效关系的来源表示。它是数据交换词汇，不等于实际学习者状态计算或修正效率保证。
- [Green 等《Provenance Semirings》](https://dl.icdst.org/pdfs/files/b763fd21b18878fd8ccc39ce43053a2a.pdf#page=1)用注释代数追踪查询结果的来源；原文聚焦关系代数/Datalog。它进一步压缩“来源标记”本身的创新空间。

## 知识追踪和记忆维护的近期边界

[Abdelrahman 等 2023 KT 综述](https://doi.org/10.1145/3569576)与 [Zanellati 等 2024 混合 KT 系统综述](https://cris.unibo.it/retrieve/bc939799-71bc-4bbf-b577-58a41ed34e89/Hybrid_Models_for_Knowledge_Tracing_A_Systematic_Literature_Review.pdf#page=1)主要将任务定义为沿交互序列更新状态、预测未来表现；后者还讨论预测不稳定与跨 KC 关系。**这些综述不是历史证据修订研究的穷尽清单**，不能凭其焦点推断没有近邻工作。更近的 [He 等《UnlearnKT》2026 IEEE 出版商摘要](https://ieeexplore.ieee.org/abstract/document/11666895/)把学习者级删除和 KT 模型遗忘作为问题；这是强烈的近邻，但它针对训练参数中的个人数据影响，与本工单“参数固定、单学生历史修订后的状态重算”不是同一评价对象。由于仅核实到出版商摘要，对其全文方法和极限不作判断。

“长期记忆管理”在本次范围内指学习者状态和其历史证据的生命周期；本工单禁止引入 LLM/智能体记忆，因此未把大模型记忆论文当作直接竞争基线。已有 OLM、xAPI、event sourcing 和数据库增量维护已经覆盖其相当多的一般功能。

## 对工单六个问题的文献侧回答

| 问题 | 目前可支持的结论 |
| --- | --- |
| OLM 是否已实现历史证据修订？ | 已有模型内容编辑、证据补充、对原评估提出异议，以及面向不准确来源的修正设计（Bull、EI-OSM、xOLM）；**不能**笼统说学习者模型没有修正研究。所查 OLM 论文尚不能证明已实现本工单所指“原始历史作答事件撤销后重算全部 BKT 状态”，而 xAPI 已明确支持学习记录撤销。这不是全领域不存在的证明。 |
| KT 是否关注修订后状态一致性？ | Krivich 2026 已对历史输入替换的后续预测变化做诊断；He 2026 研究模型遗忘。所查固定参数 BKT 文献未提供本次逐状态、`1e-12` 的修订协议。此处是有限检索下的**待验证差异**。 |
| 普通事件溯源是否足够？ | 能表示追加版本、撤销/替换、全量重放、快照和选择性重放；是否在本项目成本/正确性判据下已经足够，留待 T05/T06 实测。不能仅凭“教育”二字拒绝该基线。 |
| 增量计算能否直接解决？ | 一般框架可以处理输入变化的派生结果，已是成熟研究；本次纯 BKT 逐 KC 依赖简单，通常可直接局部重放。DBSP 并未直接评估本项目，故不宣称已给出本次全部工程答案。 |
| 有何教育特有约束？ | 已见多方评价权、不同来源可信度、能力解释、对教学决策的影响；这些本身已有 OLM 工作。`capped` 首 200 无历史目标、题目多 KC 展开和事件 ID 质量是本仓库/协议约束，不自动构成普遍教育研究空白。 |
| 能否独立发表？ | **尚无足够证据。** 若 B2/B3/B4 在真实历史上低绝对成本、完全一致，且无已核实的真实修订负担，则纯 BKT 独立 KC 的“追溯+修复”更接近已知技术组合。只有新的、强基线未解决且教育上重要的约束，经外部需求与实验验证后才可再判断。 |

## 候选空白及证伪条件

唯一可继续**检验**而非已确立的狭窄空白是：在固定参数、独立 KC 的 BKT 与冻结 `capped` 目标窗口下，历史作答 Modify/Revoke 是否会产生有意义的受影响状态集合，并且即使利用事件索引、有效检查点和 KC 局部重放，仍留下可测的修复成本、维护成本或审计缺口。这个表述只限定一个实验对象，**不主张“历史修订机制首次提出”**。若 T05/T06 中 B2—B4 在 `1e-12` 内正确，且真实序列的绝对成本已经很低，或长序列优势只存在于人工构造数据，则效率创新假设在本研究范围内被否证。

## 本次调研的边界

公开 XES3G5M 及本仓库未提供平台实际修订请求、撤销发生率、教师工作流或部署时延约束。xAPI 规范和 OLM 研究说明这类问题可被合理提出，不等于本项目目标场景已存在实测需求。此次未进行系统综述式全库检索或对所有候选全文逐页核验；尤其 He 2026 仅为 IEEE 摘要核实。上述“不见某算法”的表述都严格限制于已阅读来源。更多可检索论文不会改变本次必须先以 B1—B4 实测常规技术上限的顺序。
