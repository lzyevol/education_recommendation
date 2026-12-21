# 从作答记录到个性化习题推荐

如果一道本来答对的题被记成答错，系统会怎样判断学生的掌握程度？老师更正记录之后，推荐的下一组题会变吗？

这个 Python 研究原型把每次作答和它涉及的知识点关联起来，用贝叶斯知识追踪（BKT）估计掌握概率。每次更新都保留证据和版本，便于追溯判断、修订历史作答，并比较修订前后的推荐列表。

[运行示例](demo.py) · [知识追踪结论](experiments/results/KT_FINAL_SUMMARY.md) · [纠错实验](research/phase_0_auditable_memory/08_experiment_analysis.md) · [推荐实验](experiments/results/recommendation/churn/report.md) · [实验操作指南](EXPERIMENTS.md)

## 先看一次纠错

在项目根目录用 Python 3.10 或更高版本运行。示例只用标准库，在内存中生成作答和候选题，无需下载数据集。

```bash
python demo.py
```

模拟学生做了 36 道题。程序故意把第 31 次作答从答对记成答错，再根据合成数据生成器保留的原答案更正它。对知识点 1，程序从被修订的记录开始重放两条观察。

| 累计记忆 | 知识点 1 的掌握概率 | 推荐的 5 道题，按顺序排列 |
| --- | ---: | --- |
| 修订前，版本 36 | 42.37% | 6、7、9、8、4 |
| 修订后，版本 37 | 93.87% | 1、8、9、7、6 |

题目 1 进入列表，题目 4 退出。排序器优先选择**预测答对率接近 70%** 的未做习题。掌握概率和答对率是两个量，BKT 在预测答对率时还会考虑猜对和失误的可能。这里的数字只演示程序行为。

## 项目做了什么

| 环节 | 实现 | 代码入口 |
| --- | --- | --- |
| 整理作答 | 读取 XES3G5M 或合成记录，保留来源位置，将一道题展开为一个或多个知识点（KC）观察。 | [数据源](src/data/sources/) · [预处理脚本](scripts/) |
| 估计掌握程度 | 先依据历史预测，再按本次答案更新。比较全局初值、逐知识点初值和不同历史窗口。 | [BKT](src/knowledge/estimator.py) · [逐知识点先验](experiments/kc_prior.py) |
| 检查证据 | 比较正常更新、暂缓冲突作答和随机暂缓，检验这些选择对预测的影响。 | [证据评估](src/evidence/evaluator.py) · [实验协议](PROTOCOL.md) |
| 追溯和纠错 | 按证据定位整道题，预览改答或撤销，保存新版本并保留旧版本。SQLite 命令行工具支持查询、追溯和导出教师报告。 | [记忆更新](src/memory/updater.py) · [本地系统](src/system/) · [合成报告示例](experiments/results/demo/synthetic/report.md) |
| 推荐练习 | 排除已答题，按目标答对率排序，在离线回放中比较输入变化前后的 Top-5 列表。 | [排序器](src/recommendation/recommender.py) · [推荐评估](experiments/evaluate_recommendation.py) |

## 离线实验发现

知识追踪实验使用 XES3G5M 开发集的 **11,563 名学生、3,557,113 次作答**。Brier 分数衡量预测概率与实际对错之间的均方误差，越低越好。

| 研究问题 | 结果 |
| --- | --- |
| 初始状态能否估得更准？ | 在相同窗口规则下，逐知识点设定初值后，整体 Brier 从 0.161634 降到 **0.157943**。可用历史长度为零的题目贡献了 99.56% 的净改善。[分层结果](experiments/results/priors/ladder.md) |
| 连续答对两次后遇到一次答错，是否应该暂缓更新？ | 在有至少两次同知识点历史的主评估组内，暂缓后预测误差略升。窗口和累计两种评估得到相同方向的结果。[对照实验](experiments/results/KT_FINAL_SUMMARY.md) |
| 修订后局部重放能否还原全量重算的结果？ | 在 108 次基于真实历史的人工修订和 12 次合成长序列修订中，三种替代方案与全量重放的 720 组比较全部一致，最大绝对误差为 0。[纠错分析](research/phase_0_auditable_memory/08_experiment_analysis.md) |
| 暂缓更新能让推荐更稳定吗？ | 200 名学生、5,000 个决策点上，Top-5 换题比例从 6.996% 降至 6.984%，相对降幅约 0.17%，未达到预设的 5% 目标。[推荐回放](experiments/results/recommendation/churn/report.md) |

离线结果衡量预测误差、修订一致性和列表稳定性。学生实际学习效果仍需独立验证，人工注入的错误也不能用来估计平台真实错误率。

## 测试与复现范围

以下测试不依赖数据集或第三方包，覆盖知识追踪、记忆更新、整题纠错、推荐排序、知识点初值和报告生成。

```bash
python -m unittest tests.test_bkt tests.test_memory tests.test_event_correction tests.test_recommendation_ranker tests.test_system_priors tests.test_system_report
```

仓库保留源码、脚本、测试、研究记录和汇总图表。**原始数据、预处理数据、学生划分、逐条预测、个案数据库及运行日志均留在本地。** 历史报告中指向这些文件的路径只在原实验环境中可用。

如需研究完整实验，请先安装 [实验依赖](requirements.txt)，将自行获取的 XES3G5M 解压到 `data/raw/XES3G5M/`，再按 [实验操作指南](EXPERIMENTS.md) 查看各阶段的输入与命令。`src.system` 和部分回归测试还会校验特定版本的划分与模型文件，仅有原始数据时无法直接运行。独立示例 `demo.py` 不使用这些文件。

更多资料见 [纠错协议](PROTOCOL_CORRECTION.md)、[推荐协议](PROTOCOL_RECOMMENDATION.md)、[可行性分析](research/phase_0_auditable_memory/09_feasibility_report.md) 和 [项目交接记录](PROJECT_HANDOFF.md)。
