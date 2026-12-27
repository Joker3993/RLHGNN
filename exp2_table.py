# -*- coding: utf-8 -*-
"""实验二：正文结果表（不同重复模式下的预测性能）

数据源：`exp2_repeat_groups/metrics/summary.csv`（由 prefix_group_metrics.py 生成，
均值为 5 个种子的平均，标准差为样本标准差 ddof=1，即 n-1 分母）。

产物（默认写到 metrics/ 下）：
    table_accuracy.csv     宽表：Dataset × Prefix group 为行，方法为列，单元格 "78.49 ± 0.18"
    table_macro_f1.csv     同上，Macro-F1
    exp2_table.html        论文样式表格（深蓝表头、数据集纵向合并、两组指标）

用法：
    python exp2_table.py
    python exp2_table.py --metrics-root exp2_repeat_groups/metrics --main-only
"""

from __future__ import annotations

import argparse
import csv
import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# 方法列：内部名 -> 表格列名（Basic=0 / Context-aware=1 / Pattern-aware=2 / Comprehensive=3）
METHODS = [
    ("RLHGNN", "RLHGNN"),
    ("A0_forward", "Basic"),
    ("A1_bidirect", "Context-aware"),
    ("A2_forward_complex", "Pattern-aware"),
    ("A3_bidirect_complex", "Comprehensive"),
]

# 尚未导出的对比方法：保留列位，填 "—"，与论文草稿的表格骨架一致
PENDING = ["MiTFM", "HiGPP", "MHG-Predictor"]

GROUP_ORDER = ("G1", "G2", "G3", "G4")

# 前缀数少于该阈值的分组，表格里加 † 标记（指标不稳定，论文中需说明）
SMALL_N = 50

# 数据集显示名（论文口径）+ 展示顺序
DATASET_ORDER = [
    ("bpi12_all_complete", "BPI12C"),
    ("bpi13_incidents", "BPI13I"),
    ("bpi12w_complete", "BPI12CW"),
    ("bpi13_closed_problems", "BPI13CP"),
    ("bpi13_problems", "BPI13P"),
    ("BPI2020_Prepaid", "BPI20P"),
    ("p2p", "P2P"),
    ("OTC", "OTC"),
]


def load_summary(path):
    """{(dataset, group, method): row}"""
    table = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table[(row["dataset"], row["group"], row["method"])] = row
    return table


def cell(summary, dataset, group, method, metric, scale=100.0, digits=2):
    """返回 'mean ± std'（按百分比），缺失时返回 None。"""
    row = summary.get((dataset, group, method))
    if row is None or not row.get(f"{metric}_mean"):
        return None
    mean = float(row[f"{metric}_mean"]) * scale
    std = float(row[f"{metric}_std"]) * scale
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def dataset_info(summary, dataset, group):
    """该数据集该分组的 (n_prefixes, n_cases)，缺失返回 (0, 0)。"""
    for name, _ in METHODS:
        row = summary.get((dataset, group, name))
        if row:
            return int(row["n_prefixes"]), int(row["n_cases"])
    return 0, 0


def coverage(summary):
    """按展示顺序返回 [(dataset, label, [groups])]，只含至少有一个分组的数据集。"""
    out = []
    for dataset, label in DATASET_ORDER:
        groups = [g for g in GROUP_ORDER if dataset_info(summary, dataset, g)[0] > 0]
        if groups:
            out.append((dataset, label, groups))
    return out


def write_wide_csv(path, summary, rows, metric):
    headers = ["Dataset", "Prefix group", "n_prefixes", "n_cases"] + [name for _, name in METHODS] + PENDING
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for dataset, label, groups in rows:
            for group in groups:
                n_prefix, n_case = dataset_info(summary, dataset, group)
                values = [cell(summary, dataset, group, name, metric) for name, _ in METHODS]
                writer.writerow(
                    [label, group_label(summary, dataset, group), n_prefix, n_case]
                    + [value if value else "—" for value in values]
                    + ["—"] * len(PENDING)
                )
    return path


def group_label(summary, dataset, group):
    """小样本分组加 †（n_prefixes < SMALL_N）。"""
    n_prefix, _ = dataset_info(summary, dataset, group)
    return f"{group}†" if 0 < n_prefix < SMALL_N else group


def small_groups(summary, rows):
    """列出所有被标记的小样本分组，用于表注。"""
    out = []
    for dataset, label, groups in rows:
        for group in groups:
            n_prefix, n_case = dataset_info(summary, dataset, group)
            if 0 < n_prefix < SMALL_N:
                out.append(f"{label}-{group}（n={n_prefix}，cases={n_case}）")
    return out


def markdown_table(summary, rows, metric, title):
    """纯文本表格（用于终端核对 / 贴进对话）。"""
    headers = ["Dataset", "Group"] + [name for _, name in METHODS]
    lines = [f"### {title}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for dataset, label, groups in rows:
        for index, group in enumerate(groups):
            values = [cell(summary, dataset, group, name, metric) or "—" for name, _ in METHODS]
            first = label if index == 0 else ""
            lines.append("| " + " | ".join([first, group_label(summary, dataset, group)] + values) + " |")
    return "\n".join(lines)


def html_table(summary, rows, metric, caption):
    head = (
        "<tr><th>Dataset</th><th>Prefix group</th>"
        + "".join(f"<th>{html.escape(name)}</th>" for _, name in METHODS)
        + "".join(f"<th>{html.escape(name)}</th>" for name in PENDING)
        + "</tr>"
    )
    body = []
    tint = 0
    for dataset, label, groups in rows:
        tint += 1
        shade = "tint" if tint % 2 == 0 else ""
        for index, group in enumerate(groups):
            cells_html = []
            if index == 0:
                cells_html.append(
                    f'<td class="ds {shade}" rowspan="{len(groups)}">{html.escape(label)}</td>'
                )
            cells_html.append(f'<td class="{shade}">{group_label(summary, dataset, group)}</td>')
            for name, _ in METHODS:
                value = cell(summary, dataset, group, name, metric)
                cells_html.append(f'<td class="{shade}">{value if value else "—"}</td>')
            cells_html.extend([f'<td class="{shade}">—</td>' for _ in PENDING])
            body.append("<tr>" + "".join(cells_html) + "</tr>")
    return f'<table><caption>{html.escape(caption)}</caption><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def html_sizes(summary, rows):
    body = []
    for dataset, label, groups in rows:
        for index, group in enumerate(groups):
            n_prefix, n_case = dataset_info(summary, dataset, group)
            first = f'<td class="ds" rowspan="{len(groups)}">{html.escape(label)}</td>' if index == 0 else ""
            body.append(
                f"<tr>{first}<td>{group_label(summary, dataset, group)}</td>"
                f"<td>{n_case}</td><td>{n_prefix}</td></tr>"
            )
    head = "<tr><th>Dataset</th><th>Prefix group</th><th>Cases</th><th>Prefixes</th></tr>"
    return f"<table><caption>分组样本量（fold 0 test）</caption><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>不同重复模式下的预测性能</title>
<style>
  body {{ font-family: "Times New Roman", "SimSun", serif; background: #ffffff; color: #1a1a1a;
         margin: 28px auto; max-width: 1080px; padding: 0 16px; }}
  h1 {{ font-size: 20px; text-align: center; font-weight: 700; margin: 8px 0 24px; }}
  .block {{ margin-bottom: 34px; }}
  .sub {{ font-size: 14px; font-weight: 700; margin: 0 0 8px 2px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  caption {{ caption-side: top; text-align: center; font-size: 13px; font-weight: 700; padding-bottom: 6px; }}
  th {{ background: #1f3864; color: #ffffff; font-weight: 700; padding: 7px 6px; border: 1px solid #8ea9c9;
        text-align: center; }}
  td {{ padding: 5px 6px; border: 1px solid #c9d3e0; text-align: center; }}
  td.ds {{ font-weight: 700; background: #eef2f7; }}
  td.tint {{ background: #f6f8fb; }}
  tbody tr:hover td {{ background: #e8eef7; }}
  .note {{ font-size: 12.5px; color: #333; margin-top: 8px; }}
  .pending {{ color: #888; }}
</style>
</head>
<body>
<h1>表 5&nbsp;&nbsp;不同重复模式下的预测性能</h1>
{blocks}
{note}
</body>
</html>
"""

BASE_NOTE = (
    "指标：Accuracy、Macro-F1。单元格为 <b>均值 ± 标准差</b>（5 个种子：133 / 188 / 456 / 789 / 1666），单位 %。"
    "标准差为样本标准差（ddof=1，n-1 分母），与 <code>metrics/summary.csv</code> 一致。"
    "“—” 表示该方法尚未导出或该分组无前缀。G1 无重复 / G2 仅相邻重复 / G3 仅非相邻重复 / G4 两者兼有。"
    "RLHGNN 与四个固定结构共用同一份前缀清单，分组按模型实际窗口（去左侧 padding、超过 mean_trace 截断）判定。"
)


def build(metrics_root, main_only=False, min_n=0):
    summary_path = os.path.join(metrics_root, "summary.csv")
    if not os.path.exists(summary_path):
        raise SystemExit(f"找不到 {summary_path}，先跑 prefix_group_metrics.py")
    summary = load_summary(summary_path)
    rows = coverage(summary)
    if main_only:
        rows = [row for row in rows if row[0] in ("bpi12_all_complete", "bpi13_incidents")]
    if min_n > 0:
        # 只保留前缀数 >= min_n 的分组（小样本分组统计意义有限，可另行附录说明）
        rows = [
            (dataset, label, [g for g in groups if dataset_info(summary, dataset, g)[0] >= min_n])
            for dataset, label, groups in rows
        ]
        rows = [row for row in rows if row[2]]

    accuracy_csv = write_wide_csv(os.path.join(metrics_root, "table_accuracy.csv"), summary, rows, "accuracy")
    f1_csv = write_wide_csv(os.path.join(metrics_root, "table_macro_f1.csv"), summary, rows, "macro_f1")

    blocks = []
    for sub, metric, text in (
        ("(a) Accuracy", "accuracy", "准确率（%）"),
        ("(b) Macro-F1", "macro_f1", "宏平均 F1（%）"),
    ):
        blocks.append(
            f'<div class="block"><p class="sub">{html.escape(sub)}</p>'
            f'{html_table(summary, rows, metric, "不同重复模式下的" + text)}</div>'
        )
    blocks.append(f'<div class="block">{html_sizes(summary, rows)}</div>')

    note = f'<p class="note">{BASE_NOTE}'
    flagged = small_groups(summary, rows)
    if flagged:
        note += (
            f"<br>† 分组前缀数 &lt; {SMALL_N}，指标不稳定，仅作参考："
            + "、".join(html.escape(item) for item in flagged)
            + "。"
        )
    note += "</p>"

    html_path = os.path.join(metrics_root, "exp2_table.html")
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write(HTML_TEMPLATE.format(blocks="\n".join(blocks), note=note))

    print(f"已写出：\n  {accuracy_csv}\n  {f1_csv}\n  {html_path}\n")
    print(markdown_table(summary, rows, "accuracy", "Accuracy (%)"))
    print()
    print(markdown_table(summary, rows, "macro_f1", "Macro-F1 (%)"))
    return accuracy_csv, f1_csv, html_path


def main():
    parser = argparse.ArgumentParser(description="生成实验二正文结果表")
    parser.add_argument("--metrics-root", default=os.path.join(HERE, "exp2_repeat_groups", "metrics"))
    parser.add_argument("--main-only", action="store_true", help="只输出 BPI12C / BPI13I（论文主表）")
    parser.add_argument("--min-n", type=int, default=0,
                        help="只保留前缀数 >= 该值的分组（如 50 可滤掉 BPI12CW-G3 等极小分组）")
    args = parser.parse_args()
    build(args.metrics_root, main_only=args.main_only, min_n=args.min_n)


if __name__ == "__main__":
    main()
