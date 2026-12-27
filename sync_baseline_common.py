# -*- coding: utf-8 -*-
"""把实验二所需的公共代码同步到三个基线仓库，保证只有一份源。

三个基线仓库（MHG-Predictor / HiGPP-master / MiTFM-master）都要能**独立运行**，
不需要把 RLHGNN 目录塞进 `sys.path`。为此把下面三个文件复制到各仓库根目录：

    baseline_group_common.py    行序判定 / 分组 / 逐前缀 CSV 导出 / 清单对账
    exp2_stats.py              Acc、Macro-F1、McNemar、Wilcoxon（只依赖 numpy）
    baseline_group_metrics.py  分组指标 + 统计检验 + report.md（汇总端）

用法
----
    python sync_baseline_common.py            # 写入 / 更新三份副本
    python sync_baseline_common.py --check    # 只校验，不一致则退出码 1（跑实验前用）

默认在 RLHGNN 的同级目录找三个仓库，可用 --targets 显式指定。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ("baseline_group_common.py", "exp2_stats.py", "baseline_group_metrics.py")
DEFAULT_TARGETS = ["MHG-Predictor", "HiGPP-master", "MiTFM-master"]


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


def resolve_targets(names):
    out = []
    for name in names:
        folder = name if os.path.isabs(name) else os.path.abspath(os.path.join(HERE, "..", name))
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"找不到目标仓库：{folder}")
        out.append(folder)
    return out


def main():
    parser = argparse.ArgumentParser(description="同步实验二公共代码到三个基线仓库")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS,
                        help="目标仓库路径或同级目录名")
    parser.add_argument("--check", action="store_true", help="只校验一致性，不写文件")
    args = parser.parse_args()

    sources = {}
    for name in FILES:
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少源文件：{path}")
        sources[name] = digest(path)
        print(f"源：{name}  md5={sources[name]}")

    folders = resolve_targets(args.targets)
    bad = []
    for folder in folders:
        print(f"\n[{os.path.basename(folder)}]")
        for name, md5 in sources.items():
            target = os.path.join(folder, name)
            exists = os.path.exists(target)
            same = exists and digest(target) == md5

            if args.check:
                status = "一致" if same else ("缺失" if not exists else "不一致")
                print(f"  {status:<4} {name}")
                if not same:
                    bad.append(target)
                continue

            if same:
                print(f"  跳过（已一致）{name}")
                continue
            shutil.copyfile(os.path.join(HERE, name), target)
            print(f"  写入 {name}")

    if args.check:
        if bad:
            print(f"\n有 {len(bad)} 个文件需要同步，执行：python sync_baseline_common.py")
            return 1
        print("\n三份副本与源全部一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
