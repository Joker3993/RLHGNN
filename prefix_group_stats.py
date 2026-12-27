"""
前缀分组统计（G1–G4 分布）
====================================================================

对每个数据集的 train / val / test 前缀样本，按 prefix_groups.classify_prefix_group
统计 G1–G4 的数量与占比，用于论文中"前缀分组"部分的描述性统计。

分组定义（与 prefix_groups.py 一致）：
    G1  无重复活动                 A → B → C
    G2  仅相邻重复                 A → A → B
    G3  仅非相邻重复               A → B → A
    G4  相邻与非相邻重复同时存在   A → A → B → A

前置依赖
    只需先完成 Step 1 数据预处理（python data_process.py），读取
    raw_dir/<dataset>_0/ 下的 prefix 样本；不需要任何已训练模型。

用法
    python prefix_group_stats.py                                   # 全部数据集
    python prefix_group_stats.py --datasets p2p bpi13_problems     # 指定数据集
    python prefix_group_stats.py --folds 0                         # 指定 fold

输出
    prefix_group_stats/<dataset>_fold<fold>_group_stats.txt   每个数据集的分布明细
    prefix_group_stats/all_datasets_fold<fold>_group_stats.csv  汇总表（一行一个 dataset×split）
"""

import argparse
import csv
import os

import numpy as np

from prefix_groups import GROUP_NAMES, classify_groups
from random_control_main import DATASET_LIST, load_prefix_samples

OUTPUT_ROOT = "prefix_group_stats"


def write_dataset_stats(dataset, fold, stats, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Prefix group distribution (G1-G4)\n")
        f.write(f"dataset={dataset} fold={fold}\n")
        f.write(f"G1: no repeated activity            (A->B->C)\n")
        f.write(f"G2: adjacent repeats only           (A->A->B)\n")
        f.write(f"G3: non-adjacent repeats only       (A->B->A)\n")
        f.write(f"G4: adjacent + non-adjacent repeats (A->A->B->A)\n\n")
        for split in ["train", "val", "test"]:
            counts, total = stats[split]
            f.write(f"[{split}] n={total}\n")
            for g in [1, 2, 3, 4]:
                count = counts[g]
                pct = count / total * 100 if total > 0 else 0.0
                f.write(f"  {GROUP_NAMES[g]}: {count:6d}  ({pct:5.2f}%)\n")
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Prefix group (G1-G4) distribution statistics")
    parser.add_argument("--datasets", type=str, nargs="+", default=DATASET_LIST, help="datasets to run")
    parser.add_argument("--folds", type=int, nargs="+", default=[0], help="folds to run")
    args = parser.parse_args()

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    for fold in args.folds:
        csv_rows = []
        for dataset in args.datasets:
            print(f"[Stats] {dataset} fold={fold}")
            features_name, splits = load_prefix_samples(dataset, fold)

            stats = {}
            for split in ["train", "val", "test"]:
                groups = classify_groups(splits[split])
                total = len(groups)
                counts = {g: int(np.sum(groups == g)) for g in [1, 2, 3, 4]}
                stats[split] = (counts, total)
                csv_rows.append([dataset, fold, split, total,
                                 counts[1], counts[2], counts[3], counts[4]])
                dist = ", ".join(f"{GROUP_NAMES[g]}={counts[g]}" for g in [1, 2, 3, 4])
                print(f"  [{split}] n={total}: {dist}")

            out_path = os.path.join(OUTPUT_ROOT, f"{dataset}_fold{fold}_group_stats.txt")
            write_dataset_stats(dataset, fold, stats, out_path)
            print(f"  saved: {out_path}")

        csv_path = os.path.join(OUTPUT_ROOT, f"all_datasets_fold{fold}_group_stats.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "fold", "split", "total", "G1", "G2", "G3", "G4"])
            writer.writerows(csv_rows)
        print(f"[Stats] saved: {csv_path}")


if __name__ == "__main__":
    main()
