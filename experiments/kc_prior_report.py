"""One-page report from the WO-C outer predictions and paired intervals."""

from experiments.kc_prior_stats import LAYERS


def _estimate(value, bounds, sep=" "):
    return f"{value:.6f}{sep}[{bounds[0]:.6f}, {bounds[1]:.6f}]"


def render(report):
    metrics = report["metrics"]
    overall = metrics["overall"]
    fallback = report["fallback"]
    gate = report["gate"]
    action = ("低于停止线，已停止调参。" if gate["stop"] else "未触发停止条件。")
    lines = [
        "# WO-C · 逐知识点先验的折外表现",
        "",
        f"**{gate['verdict']}。** refit 的整体 Brier 为 {overall['refit']['brier']:.6f}，"
        f"逐 KC 先验为 {overall['kc_prior']['brier']:.6f}，配对改善 "
        f"{_estimate(overall['improvement'], overall['improvement_ci95'])}。"
        f"门 C 的停止线为 {gate['threshold']}，{action}未扩大 α 网格。",
        "",
        "## 同一批题目的 Brier 与学生簇 95% 区间",
        "",
        f"开发源折 0—3，{report['students']:,} 名学生，外层按学生分 5 折。每名学生只在自己的评价折计分。"
        "每人前 200 题无历史，此后至多回看 199 题并排除同键记录。多 KC 题取预测均值，按最短可用同 KC 历史分层。",
        "",
        "| 模型或统计量 | 整体 | 0 | 1 | 2 | 3—5 | 6+ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| 题数 | " + " | ".join(f"{metrics[k]['count']:,}" for k in LAYERS) + " |",
    ]
    for key, title in (("c11", "C11"), ("constant", "训练常数"), ("refit", "冻结 refit"),
                       ("kc_prior", "逐 KC 先验")):
        cells = [metrics[layer][key] for layer in LAYERS]
        lines.append(f"| {title} | " + " | ".join(
            _estimate(c["brier"], c["ci95"], "<br>") for c in cells) + " |")
    lines.append("| 改善 | " + " | ".join(
        _estimate(metrics[k]["improvement"], metrics[k]["improvement_ci95"], "<br>") for k in LAYERS) + " |")
    zero = metrics["0"]
    if overall["improvement"] > 0:
        share = zero["count"] * zero["improvement"] / (overall["count"] * overall["improvement"])
        lines.extend([
            "",
            f"按题数加权，历史 0 层贡献了整体净改善的 **{share:.2%}**。"
            "这一层包含首 200 题，也包含后续至少一个 KC 没有可用历史的题目。",
        ])
    lines.extend([
        "",
        "改善为 refit 减逐 KC 先验，正值表示误差下降。各层按题数加权。所有模型共用相同的学生整簇抽样，"
        f"重抽 {report['bootstrap']['replicates']:,} 次，种子 {report['bootstrap']['seed']}。"
        "方括号为百分位区间，改善区间按每次重抽的配对差计算。门 C 只看整体点估计。",
        "",
        "## 先验来源与回退",
        "",
        "沿用 capped refit 的逐折 L0 和 G=0.20、T=0.05、S=0.15，只改变 m0。全局正确率 p̄ 按训练题目计，"
        "每题对各关联 KC 各记一次。用 `p_kc = (c + α·p̄) / (n + α)`，再按 refit 换算 "
        "`m0 = clip((p_kc − 0.20) / 0.65, 0.50, 0.95)`。只在训练 n=0 时回退到该折 L0。",
        "",
        "三轮内层验证各沿用 refit 抽定的 600 名学生。每轮只用内层训练学生重算 p̄、c 和 n，"
        "从 {5, 20, 50, 100, 200} 选合并题目 Brier 最小的 α，同分取较小值。"
        "选定后用外层全部训练学生重算先验。外层评价标签不参与统计或选参。",
        "",
        "| 外折 | 冻结 L0 | 内层选定 α | 训练 KC | 评价 KC | 回退 KC | 回退观察次数 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for fold in report["folds"]:
        lines.append(f"| {fold['outer_fold']} | {fold['frozen_l0']:.6f} | {fold['selected_alpha']} | "
                     f"{fold['train_kcs']} | {fold['eval_kcs']} | {len(fold['fallback_kcs'])} | "
                     f"{fold['fallback_observations']} |")
    lines.extend([
        "",
        f"评价中实际出现的 {fallback['distinct_eval_kcs']} 个 KC 中，**{fallback['distinct_kcs']} 个**"
        f"曾退回全局值。按折累计为 {fallback['fold_kcs']} / {fallback['eval_fold_kcs']:,} 个折与 KC 组合，"
        f"涉及 {fallback['observations']} 次 KC 观察。未出现的目录条目不计入。",
        "",
        "在项目根目录运行 `python -B -m experiments.kc_prior`。"
        "[内层曲线和完整精度](report.json) · [逐折先验](prior_table.csv) · "
        "[逐学生统计](student_sufficient_stats.jsonl)",
    ])
    return "\n".join(lines) + "\n"
