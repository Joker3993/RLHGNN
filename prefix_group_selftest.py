# -*- coding: utf-8 -*-
"""prefix_group_build / prefix_group_export_preds / prefix_group_metrics 的自测（纯 CPU）。

用途：实验二的步骤 2 需要 torch+dgl+权重才能跑，本文件用**与
ProcessEventlog_one_graph.py 逐行同构**的流程先验证步骤 1 和步骤 3 的逻辑：

  A. 从 CSV 生成 activity/label npy，再由 build 重建清单，逐行比对 case、窗口、
     标签、截断、分组（分组另用 itertools.groupby 独立实现对照）；
  B. 前缀顺序必须是「按 case 键排序」后的顺序，而不是 CSV 的出现顺序；
  C. 故意打乱窗口顺序时 build 必须报错，不能静默错位；
  D. 加权 Acc / Macro-F1 与独立实现一致（含预测落在标签空间外的情形）；
  E. McNemar 精确 p：小样本对照定义，大样本（b+c=2700）不溢出；
  F. Wilcoxon 精确 p 与全符号枚举一致（5 个种子时最小 p=0.0625）；
  G. 清单 + 预测 CSV 端到端：per_seed / McNemar / 动作分布 / DiD / report.md。

运行： python prefix_group_selftest.py
"""
import itertools
import itertools
import math
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prefix_group_build as B
import prefix_group_metrics as M


# --------------------------------------------------------------------------
# 1) 上游 ProcessEventlog_one_graph 的同构复刻（只保留与顺序/窗口/标签相关的部分）
# --------------------------------------------------------------------------
def timestamp_transform(event_log):          # 与上游逐行相同
    groupProcessList = []
    for groupId, group in event_log.groupby('case'):
        group = pd.concat([group.iloc[0:1], group])
        group['timestamp'] = pd.to_datetime(group['timestamp'])
        group['start_duration'] = (group['timestamp'].sub(group['timestamp'].min(), axis=0)).dt.total_seconds()[1:]
        group['start_duration'] = group['start_duration'].values / 86400
        group['duration'] = group['timestamp'].diff().dt.total_seconds()[1:]
        group['duration'] = group['duration'].values / 86400
        group = group.shift(periods=-1)
        group = group.iloc[:-1, :]
        group['duration'] = group['duration'].fillna(1)
        groupProcessList.append(group)
    edges_raw = pd.concat(groupProcessList)
    edges_raw.index = range(len(edges_raw))
    return edges_raw


def get_sequence_label(sequence, max_trace, mean_trace):   # 与上游逐行相同
    i = 0
    list_seq = []
    list_label = []
    while i < len(sequence):
        list_temp = []
        seq = np.zeros(max_trace)
        j = 0
        while j < (len(sequence.iat[i, 0]) - 1):
            list_temp.append(sequence.iat[i, 0][0 + j])
            new_seq = np.append(seq, list_temp)
            cut = len(list_temp)
            new_seq = new_seq[cut:]
            list_seq.append(new_seq[-mean_trace:])
            list_label.append(sequence.iat[i, 0][j + 1])
            j = j + 1
        i = i + 1
    return list_seq, list_label


def encode_map(values):                     # 与 utils.encode_map 相同
    return {str(ele): index for index, ele in zip(range(1, len(values) + 1), values)}


def simulate_raw_dir(root, dataset, rows, mean_trace):
    """按上游流程落盘 raw_dir/<dataset>_0/ 下 build 需要的四个文件。"""
    path = Path(root) / f"{dataset}_0"
    path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)                 # 故意保持传入顺序（不排序）
    df.to_csv(path / f"{dataset}_test.csv", index=False)

    test_df = pd.read_csv(path / f"{dataset}_test.csv", sep=",", header=0, index_col=False)
    test_df = timestamp_transform(test_df)

    total_data = test_df
    att_encode_map = encode_map(set(total_data["activity"].values))
    test_df["activity"] = test_df["activity"].apply(lambda e: att_encode_map.get(str(e), -1))

    view = test_df.groupby("case", sort=False).agg({"activity": lambda x: list(x)})
    case_ids = [str(v) for v in view.index.tolist()]
    max_trace = int(max(len(v) for v in view["activity"]))

    view_seq, label_seq = get_sequence_label(view, max_trace, mean_trace)
    with open(path / "activity_0_test.npy", "wb") as f:
        pickle.dump(list(view_seq), f)
    with open(path / "label_0_test.npy", "wb") as f:
        pickle.dump(list(label_seq), f)
    with open(path / "mean_trace.npy", "wb") as f:
        pickle.dump(mean_trace, f)
    with open(path / "activity_info.npy", "wb") as f:
        pickle.dump(len(att_encode_map), f)

    return {
        "case_ids": case_ids,
        "sequences": [list(map(int, s)) for s in view["activity"]],
        "max_trace": max_trace,
        "n_classes": len(att_encode_map),
        "windows": [list(map(int, w)) for w in view_seq],
        "labels": [int(v) for v in label_seq],
    }


def independent_group(window):
    """独立实现：压缩连续相同后仍有重复 -> 非相邻重复。"""
    seq = [v for v in window if v != 0]
    adjacent = any(a == b for a, b in zip(seq, seq[1:]))
    compressed = [key for key, _ in itertools.groupby(seq)]
    nonadjacent = len(compressed) != len(set(compressed))
    if adjacent and nonadjacent:
        return "G4"
    if adjacent:
        return "G2"
    if nonadjacent:
        return "G3"
    return "G1"


def make_rows():
    """case 出现顺序故意打乱，且 11 与 2、100 与 3 在字典序/数值序下不同。"""
    plan = [
        ("11", ["A", "B", "C", "D", "E"], "2020-01-01 00:00:00.000"),
        ("2", ["A", "A", "B", "C", "A"], "2020-01-02 00:00:00.000"),
        ("100", ["A"], "2020-01-03 00:00:00.000"),                       # 单事件案例：0 个前缀
        ("3", ["B", "C", "B"], "2020-01-04 00:00:00.000"),
        ("7", ["A", "A", "A", "A", "A", "B"], "2020-01-05 00:00:00.000"),
        ("1", ["C", "D", "C", "D", "E"], "2020-01-06 00:00:00.000"),
    ]
    rows = []
    for case, acts, stamp in plan:
        for k, act in enumerate(acts):
            rows.append(
                {
                    "case": case,
                    "activity": act,
                    "timestamp": f"2020-01-0{(int(stamp[8:10]) % 9) + 1} 00:00:{k:02d}.000",
                }
            )
    return rows


def test_manifest(tmp):
    dataset = "toy_e2e"
    info = simulate_raw_dir(tmp, dataset, make_rows(), mean_trace=3)

    rows, report = B.build_dataset_manifest(dataset, 0, "test", raw_root=str(tmp), strict=True)

    # --- 前缀总数与逐行内容 ---
    expected = []
    for case_id, seq in zip(info["case_ids"], info["sequences"]):
        for j in range(len(seq) - 1):
            prefix_len = j + 1
            window = info["windows"][len(expected)]
            assert window == ([0] * (3 - min(prefix_len, 3)) + seq[prefix_len - min(prefix_len, 3):prefix_len]), (
                case_id, j, window, seq
            )
            expected.append(
                {
                    "case_id": case_id,
                    "prefix_end_event_index": j,
                    "label": info["labels"][len(expected)],
                    "group": independent_group(window),
                    "window_len": min(prefix_len, 3),
                    "truncated": int(prefix_len > 3),
                }
            )

    assert len(rows) == len(expected), (len(rows), len(expected))
    assert report["verification_errors"] == 0, report["mismatches"]
    for got, want in zip(rows, expected):
        # 上游 timestamp_transform 里 shift(-1) 会把 case 列变成 float，agg 后 index 是 "1.0"；
        # 本脚本从 CSV 读回的是 "1"。标识符只用于分组，按数值比较即可。
        assert float(got["case_id"]) == float(want["case_id"]), (got, want)
        assert got["prefix_end_event_index"] == want["prefix_end_event_index"]
        assert got["label"] == want["label"]
        assert got["group"] == want["group"], (got, want)
        assert got["window_len"] == want["window_len"]
        assert got["truncated"] == want["truncated"]

    assert [float(r["case_id"]) for r in rows] == [float(e["case_id"]) for e in expected]
    assert [r["prefix_index"] for r in rows] == list(range(len(rows)))
    assert len({r["prefix_id"] for r in rows}) == len(rows)
    print(f"A pass: 清单 {len(rows)} 行与上游逐行一致（含按 case 键重排、左侧 padding、截断、标签）")
    print("   分组分布:", {g: sum(1 for r in rows if r["group"] == g) for g in B.GROUP_ORDER})
    return rows


def test_ordering_trap(tmp):
    """case 顺序：CSV 里是 3,1,2，按 case 键排序后应是 1,2,3。"""
    dataset = "toy_order"
    rows = []
    for case, acts in [("3", ["A", "B", "C"]), ("1", ["C", "D", "E"]), ("2", ["E", "F", "G"])]:
        for k, act in enumerate(acts):
            rows.append({"case": case, "activity": act, "timestamp": f"2020-01-01 00:00:0{k}.000"})
    # 上游 mean_trace = round(平均案例长度) <= max_trace，窗口长度恒为 mean_trace
    info = simulate_raw_dir(tmp, dataset, rows, mean_trace=2)
    assert [float(c) for c in info["case_ids"]] == [1.0, 2.0, 3.0], info["case_ids"]

    out, _ = B.build_dataset_manifest(dataset, 0, "test", raw_root=str(tmp), strict=True)
    # 每个案例 3 个事件 -> 2 个前缀
    assert [float(r["case_id"]) for r in out] == [1, 1, 2, 2, 3, 3], [r["case_id"] for r in out]
    print("B pass: 前缀顺序 = 按 case 键排序后的顺序（不是 CSV 出现顺序）")


def test_manifest_detects_misalignment(tmp):
    """故意把窗口顺序打乱，build 必须报错而不是静默错位。"""
    dataset = "toy_e2e"
    path = Path(tmp) / f"{dataset}_0" / "activity_0_test.npy"
    original = pickle.load(open(path, "rb"))
    shuffled = list(original)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    with open(path, "wb") as f:
        pickle.dump(shuffled, f)
    try:
        B.build_dataset_manifest(dataset, 0, "test", raw_root=str(tmp), strict=True)
    except ValueError as exc:
        print("C pass: 窗口错位被检出 ->", str(exc)[:80], "...")
    else:
        raise AssertionError("错位没有被检出")
    finally:
        with open(path, "wb") as f:
            pickle.dump(original, f)


# --------------------------------------------------------------------------
# 2) 指标与统计
# --------------------------------------------------------------------------
def reference_metrics(y_true, y_pred, n_classes):
    """独立实现：Acc（越界算错）、Macro-F1（完整标签空间, zero_division=0）。"""
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    f1s = []
    for c in range(n_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        f1s.append(0.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return correct / len(y_true), sum(f1s) / len(f1s)


def test_metrics_numeric():
    rng = np.random.default_rng(0)
    for trial in range(5):
        n, k = 37, 5
        y_true = rng.integers(0, k, n)
        y_pred = rng.integers(-1, k, n)          # 含 -1（标签空间外）
        acc, f1 = M.weighted_accuracy_macro_f1(y_true, y_pred, k)
        ref_acc, ref_f1 = reference_metrics(y_true.tolist(), y_pred.tolist(), k)
        assert abs(acc - ref_acc) < 1e-12, (acc, ref_acc)
        assert abs(f1 - ref_f1) < 1e-12, (f1, ref_f1)
    # 权重全 1 时与不加权一致
    y_true = np.array([0, 1, 2, 2, 1])
    y_pred = np.array([0, 2, 2, 1, -1])
    a1, f1_1 = M.weighted_accuracy_macro_f1(y_true, y_pred, 3)
    a2, f1_2 = M.weighted_accuracy_macro_f1(y_true, y_pred, 3, np.ones(5))
    assert abs(a1 - a2) < 1e-12 and abs(f1_1 - f1_2) < 1e-12
    print("D pass: 加权 Acc/Macro-F1 与独立实现一致，含越界预测")


def test_mcnemar():
    # 小样本：与原始定义 2*P(X<=min(b,c)) 直接对照
    for b, c in [(3, 10), (0, 0), (5, 5), (0, 8), (7, 0), (200, 230)]:
        n = b + c
        k = min(b, c)
        direct = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)
        got = M.mcnemar_exact_p(b, c)
        assert abs(got - direct) < 1e-10, (b, c, got, direct)
    # 大样本：旧写法 2.0**n 会 OverflowError，新写法必须给得出合法 p
    big = M.mcnemar_exact_p(1200, 1500)
    assert 0.0 < big < 1e-6, big
    assert abs(M.mcnemar_exact_p(0, 20000) - 2.0 * 0.5 ** 20000) < 1e-300 or M.mcnemar_exact_p(0, 20000) == 0.0
    print(f"E pass: McNemar 精确 p（含 b+c=2700 不溢出，p={big:.3e}）")


def test_wilcoxon():
    def brute(a, b):
        d = [x - y for x, y in zip(a, b)]
        d = [x for x in d if abs(x) > 1e-12]      # 与 scipy 的 zero_method="wilcox" 一致：丢弃零差值
        absd = [abs(x) for x in d]
        order = sorted(range(len(d)), key=lambda i: absd[i])
        ranks = [0.0] * len(d)
        i = 0
        while i < len(d):
            j = i
            while j + 1 < len(d) and absd[order[j + 1]] == absd[order[i]]:
                j += 1
            avg = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        obs = abs(sum(r for r, x in zip(ranks, d) if x > 0) - len(d) * (len(d) + 1) / 4.0)
        hits = 0
        total = 0
        for signs in itertools.product([1, -1], repeat=len(d)):
            total += 1
            w = sum(r for r, s in zip(ranks, signs) if s > 0)
            if abs(w - len(d) * (len(d) + 1) / 4.0) >= obs - 1e-9:
                hits += 1
        return hits / total

    for a, b in [([0.9, 0.8, 0.7, 0.6, 0.55], [0.8, 0.8, 0.6, 0.6, 0.5]),
                 ([1, 2, 3], [0, 0, 0]),
                 ([0.5, 0.5, 0.5, 0.5, 0.5], [0.4, 0.4, 0.4, 0.4, 0.4]),
                 ([0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5])]:
        got = M.wilcoxon_p(a, b)
        want = 1.0 if all(abs(x - y) < 1e-12 for x, y in zip(a, b)) else brute(a, b)
        assert abs(got - want) < 1e-12, (a, b, got, want)
    print("F pass: Wilcoxon 精确 p 与全符号枚举一致（n=5 最小 p=0.0625）")


def test_pipeline_end_to_end(tmp):
    """manifest + preds CSV -> per_seed / McNemar / 动作分布，检查对齐与口径。"""
    dataset = "toy_pipe"
    index_dir = Path(tmp) / "prefix_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (Path(tmp) / "preds" / dataset).mkdir(parents=True, exist_ok=True)

    groups = ["G1", "G2", "G3", "G4", "G1", "G3"]
    cases = ["c1", "c1", "c2", "c2", "c3", "c3"]
    labels = [1, 2, 1, 3, 2, 3]
    manifest = pd.DataFrame(
        {
            "dataset": dataset,
            "prefix_index": list(range(6)),
            "prefix_id": [f"{dataset}|{c}|{i}" for i, c in enumerate(cases)],
            "case_id": cases,
            "group": groups,
            "label": labels,
            "verified": [1] * 6,
        }
    )
    manifest.to_csv(index_dir / f"{dataset}_fold0_test_manifest.csv", index=False)
    (Path(tmp) / f"{dataset}_0").mkdir(parents=True, exist_ok=True)
    with open(Path(tmp) / f"{dataset}_0" / "activity_info.npy", "wb") as f:
        pickle.dump(3, f)

    rl = [1, 2, 1, 3, 1, 3]      # 全对
    base = [1, 1, 1, 0, 1, 3]    # 一个 0（标签空间外）
    for seed in (133, 188):
        pd.DataFrame(
            {
                "prefix_index": list(range(6)),
                "prefix_id": manifest["prefix_id"],
                "y_true": labels,
                "ppo_action": [0, 1, 2, 3, 0, 0],
                "pred_RLHGNN": rl,
                "pred_fixed_0": base,
            }
        ).to_csv(Path(tmp) / "preds" / dataset / f"seed{seed}.csv", index=False)

    ctx = M.load_dataset(dataset, tmp, tmp, 0, include_all=True)
    preds = M.load_predictions(dataset, tmp, 0, [133, 188], ctx)
    assert preds[133]["present"] == ["RLHGNN", "A0_forward"], preds[133]["present"]

    rows = M.compute_per_seed(dataset, [133, 188], preds, ctx)
    got = {(r["group"], r["method"]): r for r in rows}
    for group in ("G1", "G2", "G3", "G4", "G3G4", "ALL"):
        mask = ctx["group_masks"][group]
        for method, values in (("RLHGNN", rl), ("A0_forward", base)):
            yt = ctx["y_true"][mask]
            yp = np.asarray(values)[mask] - 1
            acc, f1 = reference_metrics(yt.tolist(), yp.tolist(), 3)
            ref = got[(group, method)]
            assert abs(ref["accuracy"] - acc) < 1e-12, (group, method, ref["accuracy"], acc)
            assert abs(ref["macro_f1"] - f1) < 1e-12, (group, method, ref["macro_f1"], f1)
            assert ref["pred_out_of_space"] == int((yp < 0).sum())
    assert got[("ALL", "A0_forward")]["pred_out_of_space"] == 1
    assert got[("G3", "A0_forward")]["accuracy"] == 1.0     # G3 两条都在 c2/c3 上

    mc, wx = M.paired_tests(dataset, [133, 188], preds, ctx)
    g1 = [r for r in mc if r["group"] == "G1" and r["baseline"] == "A0_forward"]
    assert len(g1) == 2 and all(r["rl_wrong_baseline_correct"] == 0 for r in g1)
    acts = M.action_distribution(dataset, [133, 188], preds, ctx)
    g1_first = [r for r in acts if r["group"] == "G1" and r["seed"] == 133]
    assert sum(r["count"] for r in g1_first if r["action"] != "family") == 2   # groups 里 G1 有 2 条
    assert sum(r["count"] for r in g1_first if r["action"] == "family") == 2   # 两个拓扑族也覆盖这 2 条

    # DiD：点估计必须等于 [RLHGNN-基线]@Gx - [RLHGNN-基线]@G1，且区间/ p 值合法
    did = M.bootstrap_did(dataset, [133], preds, ctx, n_boot=200, rng_seed=7)
    assert did, "bootstrap_did 没有输出"
    for row in did:
        group = row["group"]
        metric = row["metric"]
        col = 0 if metric == "accuracy" else 1
        mg, mb = ctx["group_masks"][group], ctx["group_masks"]["G1"]
        rl_g = M.weighted_accuracy_macro_f1(ctx["y_true"][mg], np.asarray(rl)[mg] - 1, 3)[col]
        bs_g = M.weighted_accuracy_macro_f1(ctx["y_true"][mg], np.asarray(base)[mg] - 1, 3)[col]
        rl_1 = M.weighted_accuracy_macro_f1(ctx["y_true"][mb], np.asarray(rl)[mb] - 1, 3)[col]
        bs_1 = M.weighted_accuracy_macro_f1(ctx["y_true"][mb], np.asarray(base)[mb] - 1, 3)[col]
        assert abs(row["did"] - ((rl_g - bs_g) - (rl_1 - bs_1))) < 1e-12, row
        assert row["ci_low"] <= row["ci_high"]
        assert 0.0 <= row["p_bootstrap"] <= 1.0
    # 报告生成（含 McNemar/Wilcoxon/DiD/动作分布四张表）
    summary = M.summarise(rows)
    report_path = Path(tmp) / "report.md"
    M.write_report(report_path, [dataset], summary.to_dict("records"), mc, wx, did, acts)
    text = report_path.read_text(encoding="utf-8")
    assert dataset in text and "PPO 动作选择比例" in text and "DiD" in text
    assert "nan" not in text.lower().replace("nans", ""), "报告里出现 nan"
    print("G pass: 清单+预测端到端对齐；per_seed / McNemar / 动作分布 / DiD / report.md 均与独立计算一致")


def main():
    tmp = tempfile.mkdtemp(prefix="exp2_")
    try:
        test_manifest(tmp)
        test_ordering_trap(tmp)
        test_manifest_detects_misalignment(tmp)
        test_metrics_numeric()
        test_mcnemar()
        test_wilcoxon()
        test_pipeline_end_to_end(tmp)
        print("\n全部通过")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
