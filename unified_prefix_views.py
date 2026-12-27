# -*- coding: utf-8 -*-
"""把测试集抽成「前缀级 × 列级」的序列视图，供 RLHGNN / MHG / HiGPP / MiTFM 共用。

为什么需要它
------------
四个项目的**数据源是同一份 CSV**，但预处理差别很大：

- RLHGNN : 活动定长窗口（末 mean_trace 个事件，左侧补 0）
- MiTFM  : 每列一个数值视图，活动视图前置 CLS token，长度 mean_trace+1
- MHG    : 整个 split 建一张异构图，每个前缀再从图上切子图
- HiGPP  : 每个前缀建一张局部异构图（前缀内去重活动为节点）

其中「每个前缀用到哪些事件」这件事四者是共通的。本脚本把这层抽出来落盘，
只保存**原始值**（不做编码、不做分箱、不补 padding），由各仓库的构造器自行变换，
因此不会与它们原有的预处理口径冲突。

产物
----
<out>/<dataset>/fold{fold}_{split}/
    index.csv    扁平索引：prefix_id / case_id / 前缀长度 / 标签 / 两种行序的行号 / 两种分组
    views.pkl    完整视图：{prefix_id: {列名: [原始值, ...]}}，长度 = prefix_len
    meta.json    列名、类型（cat/num）、mean_trace、行序清单、分组计数

行序
----
同一批前缀在四个仓库里出现顺序不同（MHG/RLHGNN 按 case 键排序，HiGPP/MiTFM 按首次出现）：
`index.csv` 同时给出 `idx_case_sorted` 与 `idx_first_seen`，任何一方都能用自己那套行号索引到
同一个 `prefix_id`，不需要再各自 groupby 推断。

用法
----
    python unified_prefix_views.py -d bpi12_all_complete -d bpi13_incidents
    python unified_prefix_views.py -d bpi12_all_complete --columns activity timestamp
"""

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

GROUP_ORDER = ("G1", "G2", "G3", "G4")

# 与 ProcessEventlog_one_graph.ENCODING_MAP 一致
ENCODING_MAP = {"bpi13_closed_problems": "gbk"}

DEFAULT_DATASETS = [
    "bpi12_all_complete",
    "bpi13_incidents",
    "bpi13_closed_problems",
    "bpi13_problems",
    "bpi12w_complete",
    "BPI2020_Prepaid",
    "p2p",
    "OTC",
]


def norm_case_id(value):
    """groupby 的键可能是 int / str / float；统一成不带 .0 的字符串。"""
    text = str(value)
    if text.endswith(".0"):
        head = text[:-2]
        if head.lstrip("-").isdigit():
            return head
    return text


def classify(activities, mode, mean_trace):
    """复用 baseline_group_common 的判定，保证与其它脚本同一口径。"""
    from baseline_group_common import classify_activities

    return classify_activities(activities, mode=mode, mean_trace=mean_trace)["group"]


def enumerate_order(frame, columns, order, mean_trace):
    """按指定 case 顺序枚举前缀，返回有序列表。

    order="case_sorted" -> groupby('case') 默认排序（RLHGNN / MHG）
    order="first_seen"  -> groupby('case', sort=False)（HiGPP / MiTFM）
    """
    if order not in ("case_sorted", "first_seen"):
        raise ValueError(f"未知 order={order!r}")

    per_column = {name: frame[name].tolist() for name in columns}
    sort = order == "case_sorted"

    rows = []
    for case_key, group in frame.groupby("case", sort=sort):
        case_id = norm_case_id(case_key)
        case_len = len(group)
        if case_len < 2:
            continue  # 长度 1 的案例不产生前缀，与上游一致

        # group 内保持原始行序（groupby 只改组间顺序，不动组内）
        values = {name: group[name].tolist() for name in columns}
        activities = [str(value) for value in values["activity"]]
        if len(activities) != case_len:
            raise ValueError(f"case {case_id} 列长度不一致")

        for cut in range(1, case_len):
            views = {name: values[name][:cut] for name in columns}
            prefix = activities[:cut]
            rows.append(
                {
                    "case_id": case_id,
                    "prefix_end_event_index": cut - 1,
                    "prefix_len": cut,
                    "case_len": case_len,
                    "label_activity": activities[cut],
                    "group_full": classify(prefix, "full", mean_trace),
                    "group_window": classify(prefix, "window", mean_trace),
                    "views": views,
                }
            )
    return rows


def build_dataset(dataset, csv_path, mean_trace, columns=None, encoding="utf-8"):
    frame = pd.read_csv(csv_path, sep=",", header=0, index_col=False, encoding=encoding)
    for required in ("case", "activity"):
        if required not in frame.columns:
            raise ValueError(f"{csv_path} 缺少列 {required!r}")

    all_columns = [name for name in frame.columns if name != "case"]
    if columns:
        missing = [name for name in columns if name not in all_columns]
        if missing:
            raise ValueError(f"{csv_path} 缺少指定列 {missing}；实际列 {all_columns}")
        all_columns = columns

    kinds = {
        name: ("num" if pd.api.types.is_numeric_dtype(frame[name]) else "cat")
        for name in all_columns
    }

    sorted_rows = enumerate_order(frame, all_columns, "case_sorted", mean_trace)
    seen_rows = enumerate_order(frame, all_columns, "first_seen", mean_trace)

    if len(sorted_rows) != len(seen_rows):
        raise ValueError(f"{dataset} 两种行序的前缀数不同：{len(sorted_rows)} vs {len(seen_rows)}")

    expected = int((frame.groupby("case").size() - 1).clip(lower=0).sum())
    if len(sorted_rows) != expected:
        raise ValueError(f"{dataset} 前缀数 {len(sorted_rows)} != Σ(len(case)-1) = {expected}")

    # 用 (case_id, prefix_end_event_index) 作为两条顺序之间的桥
    sorted_keys = [(row["case_id"], row["prefix_end_event_index"]) for row in sorted_rows]
    seen_keys = [(row["case_id"], row["prefix_end_event_index"]) for row in seen_rows]
    if set(sorted_keys) != set(seen_keys):
        raise ValueError(f"{dataset} 两种行序的前缀集合不一致")
    if len(set(sorted_keys)) != len(sorted_keys):
        raise ValueError(f"{dataset} 前缀 (case_id, prefix_end_event_index) 不唯一")

    seen_position = {key: index for index, key in enumerate(seen_keys)}

    prefixes = {}
    index_rows = []
    for position, (row, key) in enumerate(zip(sorted_rows, sorted_keys)):
        prefix_id = f"{dataset}|{key[0]}|{key[1]}"
        prefixes[prefix_id] = {
            "case_id": row["case_id"],
            "prefix_end_event_index": row["prefix_end_event_index"],
            "prefix_len": row["prefix_len"],
            "case_len": row["case_len"],
            "label_activity": row["label_activity"],
            "group_full": row["group_full"],
            "group_window": row["group_window"],
            "views": row["views"],
        }
        index_rows.append(
            {
                "prefix_id": prefix_id,
                "case_id": row["case_id"],
                "prefix_end_event_index": row["prefix_end_event_index"],
                "prefix_len": row["prefix_len"],
                "case_len": row["case_len"],
                "label_activity": row["label_activity"],
                "group_full": row["group_full"],
                "group_window": row["group_window"],
                "idx_case_sorted": position,
                "idx_first_seen": seen_position[key],
            }
        )

    counts_full = {group: sum(1 for row in index_rows if row["group_full"] == group) for group in GROUP_ORDER}
    counts_window = {group: sum(1 for row in index_rows if row["group_window"] == group) for group in GROUP_ORDER}

    meta = {
        "dataset": dataset,
        "csv": os.path.abspath(csv_path),
        "n_cases": int(frame["case"].nunique()),
        "n_events": int(len(frame)),
        "n_prefixes": len(index_rows),
        "mean_trace": int(mean_trace),
        "columns": all_columns,
        "kinds": kinds,
        "order_case_sorted": [f"{key[0]}|{key[1]}" for key in sorted_keys],
        "order_first_seen": [f"{key[0]}|{key[1]}" for key in seen_keys],
        "group_counts_full": counts_full,
        "group_counts_window": counts_window,
        "activity_vocab": sorted({str(value) for value in frame["activity"].unique()}),
    }
    return index_rows, prefixes, meta


def main():
    parser = argparse.ArgumentParser(description="抽取统一的前缀级序列视图（原始值，不做编码）")
    parser.add_argument("-d", "--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--raw-root", default="raw_dir", help="RLHGNN 的 raw_dir")
    parser.add_argument("--csv-dir", default=None, help="改从该目录读 <dataset>_kfoldcv_<fold>_<split>.csv")
    parser.add_argument("--columns", nargs="+", default=None, help="只抽这些列（默认全部，除 case）")
    parser.add_argument("--mean-trace", type=int, default=None,
                        help="窗口长度；默认从 raw_dir 的 mean_trace.npy 读，读不到则按 train+test 案例长度均值估算")
    parser.add_argument("--out", default="exp2_repeat_groups/prefix_views")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    for dataset in args.datasets:
        if args.csv_dir:
            # 三个基线仓库的布局：<csv_dir>/<dataset>/<dataset>_kfoldcv_<fold>_<split>.csv
            csv_path = os.path.join(args.csv_dir, dataset, f"{dataset}_kfoldcv_{args.fold}_{args.split}.csv")
        else:
            csv_path = os.path.join(args.raw_root, f"{dataset}_{args.fold}", f"{dataset}_{args.split}.csv")

        mean_path = os.path.join(args.raw_root, f"{dataset}_{args.fold}", "mean_trace.npy")
        if not os.path.exists(csv_path):
            print(f"[{dataset}] 跳过：找不到 {csv_path}")
            continue

        if args.mean_trace is not None:
            mean_trace = int(args.mean_trace)
        elif os.path.exists(mean_path):
            mean_trace = int(np.load(mean_path, allow_pickle=True))
        else:
            # 复刻上游：mean_trace = round(mean(case 长度))，口径为 train + test
            train_path = csv_path.replace(f"_{args.split}.csv", "_train.csv")
            frames = [pd.read_csv(csv_path, usecols=["case"], encoding=ENCODING_MAP.get(dataset, "utf-8"))]
            if os.path.exists(train_path):
                frames.append(pd.read_csv(train_path, usecols=["case"],
                                          encoding=ENCODING_MAP.get(dataset, "utf-8")))
            lengths = pd.concat(frames)["case"].value_counts()
            mean_trace = int(round(float(lengths.mean())))
            print(f"[{dataset}] 未找到 {mean_path}，按 {'train+test' if len(frames) > 1 else 'test'} "
                  f"案例长度均值估算 mean_trace={mean_trace}")

        encoding = ENCODING_MAP.get(dataset, "utf-8")

        print(f"[{dataset}] 抽取 {csv_path} ...", flush=True)
        index_rows, prefixes, meta = build_dataset(
            dataset, csv_path, mean_trace, columns=args.columns, encoding=encoding
        )

        out_dir = os.path.join(args.out, dataset, f"fold{args.fold}_{args.split}")
        os.makedirs(out_dir, exist_ok=True)

        pd.DataFrame(index_rows).to_csv(os.path.join(out_dir, "index.csv"), index=False)
        with open(os.path.join(out_dir, "views.pkl"), "wb") as handle:
            pickle.dump({"columns": meta["columns"], "prefixes": prefixes}, handle, protocol=4)
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)

        print(
            f"  前缀 {meta['n_prefixes']}，案例 {meta['n_cases']}，列 {meta['columns']}，"
            f"mean_trace={mean_trace}"
        )
        print(f"  full   {meta['group_counts_full']}")
        print(f"  window {meta['group_counts_window']}")
        print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
