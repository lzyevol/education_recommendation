"""Render one committed student snapshot without loading or revising anything."""

import html
import unicodedata


_VIEWS = {
    "capped": ("capped END", "有效作答不足 200 条时使用初值，达到 200 条后只重放最近 199 条。"),
    "cumulative": ("累计", "按事件原顺序和已记录权重，重放截至本版本的全部有效历史。"),
}
_MARKUP = {ord(c): f"&#{ord(c)};" for c in "\\|`*_~[]!#$"}


def _line(value):
    # Pasted explanations can contain newlines, invisible direction controls
    # or table delimiters. Do not let them change the structure of the page.
    text = " ".join(str(value).split())
    return "".join(c for c in text if unicodedata.category(c) not in ("Cc", "Cf"))


def _text(value):
    return html.escape(_line(value)).translate(_MARKUP)


def _identifier(value):
    text = _line(value)
    if any(c in text for c in "<>&|`\\"):
        return f"<code>{_text(text)}</code>"
    return f"`{text}`"


def _kc(kc, names):
    name = _text(names.get(kc) or "")
    return f"{name} ({kc})" if name else str(kc)


def _state_rows(states, names):
    rows = [
        "| 知识点 | 掌握概率 | 观察数 | 最后证据 ID |",
        "| --- | ---: | ---: | --- |",
    ]
    for state in states:
        last = state["last_evidence_id"]
        rows.append(f"| {_kc(state['knowledge_point_id'], names)} | {state['mastery_probability']} "
                    f"| {state['observation_count']} | {_identifier(last) if last else '—'} |")
    return rows


def render_report(snapshot: dict, names: dict[int, str]) -> str:
    """Keep the selected view and full-precision values from the caller."""
    view, explanation = _VIEWS[snapshot["view"]]
    student, version = snapshot["student_id"], snapshot["version"]
    model, states = snapshot["model"], snapshot["states"]
    revision = snapshot["revision"]
    if any(s["student_id"] != student for s in states):
        raise ValueError("报告中含有其他学生的状态")
    if revision is not None and revision["version"] != version:
        raise ValueError("报告版本与修订版本不一致")
    observed = sum(s["observation_count"] > 0 for s in states)
    lines = [
        f"# 学生 {student} · {view} · 版本 {version}",
        "",
        f"来源 {_identifier(snapshot['source'])} · {len(states)} 个知识点，其中 {observed} 个有观察，"
        f"{len(states) - observed} 个沿用初值。",
        "",
        f"本页只显示 **{view}**。{explanation}状态和修订对照使用同一视图与同一套冻结参数。",
    ]
    if snapshot["source"] == "synthetic":
        faults = "、".join(_text(f) for f in snapshot["faults"]) or "无"
        lines.extend(["", f"**合成数据，仅供演示和自检。** 故障注入为 {faults}。不能据此估计真实平台错误率。"])

    priority = set()
    if revision is not None:
        action = {"modify": f"整题改答为 {revision['value']}", "revoke": "整题撤销"}[revision["action"]]
        priority.update(revision["kcs"])
        linked = "、".join(_kc(kc, names) for kc in revision["kcs"])
        lines.extend([
            "", f"## 本版本修订 · {action}", "",
            f"原事件 {_identifier(revision['event_id'])}，关联知识点为 {linked}。",
            "", f"修订理由　{_text(revision['reason'])}", "",
        ])
        if revision["changes"]:
            lines.extend([f"| 发生变化的知识点 | {view} 改前 | {view} 改后 |", "| --- | ---: | ---: |"])
            for change in revision["changes"]:
                priority.add(change["kc_id"])
                lines.append(f"| {_kc(change['kc_id'], names)} | {change['before']} | {change['after']} |")
        else:
            lines.append(f"本次已提交修订，{view} 的掌握概率未发生变化。")

    lines.extend(["", f"## 当前状态 · {view}", ""])
    ordered = sorted(states, key=lambda s: (s["knowledge_point_id"] not in priority,
                                            -(s["last_updated_ms"] or 0), s["knowledge_point_id"]))
    if ordered:
        lines.extend(_state_rows(ordered[:8], names))
        if len(ordered) > 8:
            lines.extend(["", f"<details><summary>查看其余 {len(ordered) - 8} 个知识点</summary>", "",
                          *_state_rows(ordered[8:], names), "", "</details>"])
    else:
        lines.append("本版本尚无知识点状态。")

    recent = snapshot["recent"]
    if recent:
        lines.extend(["", f"## 最近 {len(recent)} 条作答", "",
                      "来源行、窗口和位置从 0 开始。每条证据 ID 均可定位到所属整题。", "",
                      "| 行 / 窗口 / 位置 | 答案 | 事件 ID 与证据 ID |", "| --- | ---: | --- |"])
        for row in recent:
            window = row["window_index"] if row["window_index"] is not None else "—"
            ids = "<br>".join(_identifier(key) for key in (row["event_id"], *row["evidence_ids"]))
            lines.append(f"| {row['source_row']} / {window} / {row['position']} | {row['correct']} | {ids} |")

    fold, alpha = model["outer_fold"], model["alpha"]
    label = f"外层评价折 {fold}，α={alpha}。" if fold is not None else ""
    lines.extend(["", "## 冻结参数", "",
                  f"{label}{_text(model['prior_policy'])}。"
                  f"L0={model['L0']}，G={model['G']:.2f}，T={model['T']:.2f}，S={model['S']:.2f}。",
                  "", f"模型指纹 {_identifier(model['fingerprint'])}"])
    return "\n".join(lines) + "\n"
