# -*- coding: utf-8 -*-
"""独立校验：从 per_seed.csv 原始值重算，逐格比对 summary.csv 与 table_*.csv。"""
import csv
import re
from collections import defaultdict

RAW_DIR = "F:/PycharmProjects/RLHGNN/exp2_repeat_groups/metrics"        # per_seed.csv / summary.csv
METRICS = RAW_DIR  # 待校验的表格
TABLE_GROUPS = {"G1", "G2", "G3", "G4"}  # G3G4 = G3∪G4 并集，仅用于 DiD，不进正文表

METHOD_MAP = {  # 表格列名 -> 内部方法名
    "RLHGNN": "RLHGNN",
    "Basic": "A0_forward",
    "Context-aware": "A1_bidirect",
    "Pattern-aware": "A2_forward_complex",
    "Comprehensive": "A3_bidirect_complex",
}
DS_REVERSE = {
    "BPI12C": "bpi12_all_complete", "BPI13I": "bpi13_incidents",
    "BPI12W": "bpi12w_complete", "BPI12CW": "bpi12w_complete",
    "BPI13C": "bpi13_closed_problems", "BPI13CP": "bpi13_closed_problems",
    "BPI13P": "bpi13_problems", "BPI20P": "BPI2020_Prepaid",
    "P2P": "p2p", "OTC": "OTC",
}
PENDING = {"MiTFM", "HiGPP", "MHG-Predictor"}

errors = []
warns = []

# ---------- 1. per_seed.csv 原始数据 ----------
raw = defaultdict(dict)          # (ds,g,m) -> {seed: row}
sizes = defaultdict(set)         # (ds,g,m) -> {(n_prefixes, n_cases)}
with open(f"{RAW_DIR}/per_seed.csv", newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        key = (row["dataset"], row["group"], row["method"])
        seed = int(row["seed"])
        if seed in raw[key]:
            errors.append(f"per_seed 重复行: {key} seed={seed}")
        raw[key][seed] = row
        sizes[key].add((int(row["n_prefixes"]), int(row["n_cases"])))

# 每组应恰好 5 个种子、且各种子间样本量一致
for key, seeds in raw.items():
    if len(seeds) != 5:
        errors.append(f"{key} 种子数={len(seeds)}（应为 5）")
    if len(sizes[key]) != 1:
        errors.append(f"{key} 各种子 n_prefixes/n_cases 不一致: {sizes[key]}")

# 重算均值/样本标准差(ddof=1，与 prefix_group_metrics.py 一致)
recomputed = {}
for key, seeds in raw.items():
    for metric in ("accuracy", "macro_f1"):
        vals = [float(r[metric]) for r in seeds.values()]
        n = len(vals)
        mean = sum(vals) / n
        std = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5
        recomputed[(key, metric)] = (mean, std, n)

# per_seed 覆盖检查：8 数据集 x 5 方法 x 全部组
ds_groups = defaultdict(set)
for (ds, g, m) in raw:
    ds_groups[ds].add(g)
expected_methods = set(METHOD_MAP.values())
for ds, groups in ds_groups.items():
    for g in groups:
        got = {m for (d, gg, m) in raw if d == ds and gg == g}
        if got != expected_methods:
            errors.append(f"{ds} {g} 方法不全: 缺 {expected_methods - got}")

# ---------- 2. 比对 summary.csv ----------
n_sum = 0
with open(f"{RAW_DIR}/summary.csv", newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        key = (row["dataset"], row["group"], row["method"])
        n_sum += 1
        if int(row["n_seeds"]) != 5:
            errors.append(f"summary {key} n_seeds={row['n_seeds']}")
        np_, nc = next(iter(sizes.get(key, {(0, 0)})))
        if (int(row["n_prefixes"]), int(row["n_cases"])) != (np_, nc):
            errors.append(f"summary {key} 样本量与 per_seed 不符")
        for metric in ("accuracy", "macro_f1"):
            if key not in raw:
                errors.append(f"summary {key} 在 per_seed 中不存在")
                continue
            rm, rs, _ = recomputed[(key, metric)]
            for col, val, tol in ((f"{metric}_mean", rm, 1e-12), (f"{metric}_std", rs, 1e-12)):
                sval = float(row[col])
                if abs(sval - val) > tol:
                    errors.append(
                        f"summary {key} {col}: {sval!r} != 重算 {val!r}"
                    )
if n_sum != len(raw):
    errors.append(f"summary 行数 {n_sum} != per_seed 组数 {len(raw)}")

# ---------- 3. 比对 table_accuracy.csv / table_macro_f1.csv ----------
CELL = re.compile(r"^(\d+\.\d+) ± (\d+\.\d+)$")
for fname, metric in (("table_accuracy.csv", "accuracy"), ("table_macro_f1.csv", "macro_f1")):
    with open(f"{METRICS}/{fname}", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ds = DS_REVERSE.get(row["Dataset"])
            if ds is None:
                errors.append(f"{fname} 未知数据集 {row['Dataset']}")
                continue
            g = row["Prefix group"].rstrip("†")
            dagger = row["Prefix group"].endswith("†")
            key_np = int(row["n_prefixes"])
            # 样本量核对
            actual_np = None
            for (d, gg, m), s in sizes.items():
                if d == ds and gg == g:
                    actual_np = next(iter(s))[0]
            if actual_np is None:
                errors.append(f"{fname} {ds} {g}: per_seed 无此分组，表格却出现了")
                continue
            if actual_np != key_np:
                errors.append(f"{fname} {ds} {g} n_prefixes {key_np} != per_seed {actual_np}")
            # 小样本 † 标记核对
            if dagger != (0 < key_np < 50):
                errors.append(f"{fname} {ds} {g} †标记与 n={key_np} 不符")
            # 单元格数值核对
            for col, cell in row.items():
                if col in ("Dataset", "Prefix group", "n_prefixes", "n_cases"):
                    continue
                if cell == "—":
                    if col not in PENDING:
                        errors.append(f"{fname} {ds} {g} 列 {col} 空值但方法应已导出")
                    continue
                m = CELL.match(cell)
                if not m:
                    errors.append(f"{fname} {ds} {g} 列 {col} 格式异常: {cell!r}")
                    continue
                if col in PENDING:
                    errors.append(f"{fname} {ds} {g} 列 {col} 应为占位 — 却有值 {cell!r}")
                    continue
                internal = METHOD_MAP.get(col)
                key = (ds, g, internal)
                if key not in recomputed and (key, metric) not in recomputed:
                    errors.append(f"{fname} {ds} {g} 列 {col}: per_seed 无数据")
                    continue
                rm, rs, n = recomputed[(key, metric)]
                tm, ts = float(m.group(1)), float(m.group(2))
                if abs(round(rm * 100, 2) - tm) > 1e-9:
                    errors.append(f"{fname} {ds} {g} {col} 均值 {tm} != 重算 {round(rm*100,2)}")
                if abs(round(rs * 100, 2) - ts) > 1e-9:
                    errors.append(f"{fname} {ds} {g} {col} 标准差 {ts} != 重算 {round(rs*100,2)}")

# ---------- 4. 表格覆盖完整性：per_seed 有则表必有 ----------
present = set()
with open(f"{METRICS}/table_accuracy.csv", newline="", encoding="utf-8-sig") as fh:
    for row in csv.DictReader(fh):
        present.add((DS_REVERSE.get(row["Dataset"]), row["Prefix group"].rstrip("†")))
# 期望覆盖：G1-G4（G3G4 并集组仅用于 DiD，不应出现在正文表）
expected = {(d, g) for (d, g, m) in raw if g in TABLE_GROUPS}
missing = expected - present
if missing:
    errors.append(f"表格缺行: {sorted(missing)}")
extra = present - expected
if extra:
    errors.append(f"表格多行: {sorted(extra)}")
sneaked = present & {(d, g) for (d, g, m) in raw if g not in TABLE_GROUPS}
if sneaked:
    errors.append(f"正文表不应包含 G3G4/ALL 行: {sorted(sneaked)}")

# ---------- 5. 舍入方式抽查（银行家舍入 vs 四舍五入差异告警） ----------
half_cases = 0
for (key, metric), (rm, rs, _) in recomputed.items():
    for v, which in ((rm, "mean"), (rs, "std")):
        x = v * 100
        frac = abs(x * 100 - round(x * 100))
        # 第三位小数恰在 .005 附近的舍入敏感值
        r2 = round(x, 2)
        # python round 是银行家舍入，检查 x*1000 的尾数
        scaled = round(x * 1000)
        if scaled % 10 == 5:  # 会在不同舍入规则下产生 ±0.01 差异
            half_cases += 1
if half_cases:
    warns.append(f"有 {half_cases} 个值第三位小数恰为 .5x，银行家舍入与四舍五入可能差 0.01（展示层面）")

print(f"per_seed 组数: {len(raw)}（数据集 x 分组 x 方法）")
print(f"数据集数: {len(ds_groups)}，分组组合总数: {len(present)}")
print(f"summary 行数: {n_sum}")
if half_cases:
    print(warns[0])
if errors:
    print(f"\n发现 {len(errors)} 处错误：")
    for e in errors:
        print("  -", e)
else:
    print("\n全部校验通过：per_seed 重算值 == summary.csv == table_*.csv（含样本量、†标记、覆盖完整性）")
