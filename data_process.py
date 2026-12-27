"""构建统一的无填充图和按案例隔离的训练数据。"""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from build_graph import build_graph
from ProcessEventlog_one_graph import ENCODING_MAP, PreProcess, prefix_arrays, save_metadata
from rl_experiment import experiment_args
from utils import progress


def save_split(root, split, frame, columns, width, build_graphs=True):
    root.mkdir(parents=True, exist_ok=True)
    print(f"[预处理] {root}/{split}", flush=True)
    arrays, labels, case_ids = prefix_arrays(frame, columns, width)
    for name, data in {**arrays, "label": labels, "case_id": case_ids}.items():
        np.save(root / f"{name}_0_{split}.npy", data)
    if not build_graphs:
        return

    import dgl
    import torch

    for action in range(4):
        graphs = []
        label = f"构图 | {root}/{split} | 方案 {action}"
        for index, prefix in enumerate(progress(arrays["activity"], label)):
            attrs = {name: arrays[name][index] for name in columns}
            graphs.append(build_graph(prefix, action, attrs, columns))
        print(f"[{label}] 正在保存 {len(graphs)} 张图", flush=True)
        dgl.save_graphs(str(root / f"Positive_graph_{split}_choice_{action}"),
                        graphs, {"labels": torch.as_tensor(labels)})


def save_dataset(dataset, parts, frames, columns, config):
    root = Path("raw_dir") / f"{dataset}_0"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "schema.txt"
    marker.write_text("building", encoding="utf8")
    save_metadata(root, columns, config)
    width = config["width"]
    for role in parts:
        print(f"{dataset} {role}: {parts[role].case.nunique()} cases")
    pd.concat([frame[["case"]].drop_duplicates().assign(role=role)
               for role, frame in parts.items()]).to_csv(root / "case_roles.csv", index=False)
    save_split(root / "part1", "train", frames["fit"], columns, width)
    save_split(root / "part1", "val", frames["stop"], columns, width)
    save_split(root / "part2", "train", frames["route"], columns, width, build_graphs=False)

    # 最终重训与固定结构对照共用完整训练区间。C、D 始终整份评估。
    for split, roles in {"train": ("fit", "stop", "route"), "val": ("val",),
                         "test": ("test",)}.items():
        raw = pd.concat([parts[role] for role in roles])
        raw.to_csv(root / f"{dataset}_{split}.csv", index=False,
                   encoding=ENCODING_MAP.get(dataset, "utf-8"))
        frame = pd.concat([frames[role] for role in roles])
        save_split(root, split, frame, columns, width)
        unknown = len(config["vocab"]["activity"]) + 1
        labels = np.load(root / f"label_0_{split}.npy")
        print(f"{split}: {len(labels)} prefixes, unknown targets: {(labels == unknown).sum()}")
    marker.write_text("case-temporal-v1", encoding="utf8")


if __name__ == '__main__':
    list_eventlog = [
        'bpi13_closed_problems',
        'bpi13_problems',
        'OTC',
        'bpi13_incidents',
        'bpi12w_complete',
        'p2p',
        'bpi12_all_complete',
        'BPI2020_Prepaid',
        # 'Sepsis_Cases',
        # 'BPI2020_International_Declarations',
    ]

    args = experiment_args(datasets=list_eventlog)
    for dataset in args.datasets:
        start = perf_counter()
        print(f"[预处理] 开始读取 {dataset}", flush=True)
        save_dataset(dataset, *PreProcess(dataset).prepare())
        print(f"[预处理] {dataset} 完成，耗时 {perf_counter() - start:.1f}s", flush=True)
