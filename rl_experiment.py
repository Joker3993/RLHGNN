"""Shared CLI and artifact locations for the three PPO pipeline stages."""
import argparse
import hashlib
import math
from itertools import groupby
from pathlib import Path

import numpy as np

from build_graph import graph_edges
from utils import calculate_entropy, calculate_longest_consecutive_subsequence

DATASETS = [
    "bpi13_closed_problems", "bpi13_problems", "OTC", "bpi13_incidents",
    "bpi12w_complete", "p2p", "bpi12_all_complete", "BPI2020_Prepaid",
]
# 新数据集可显式选择，保留主流水线原有的默认运行范围。
ADDITIONAL_DATASETS = ["Sepsis_Cases", "BPI2020_Travel_Permit", "BPI2020_International_Declarations"]
AVAILABLE_DATASETS = DATASETS + ADDITIONAL_DATASETS
ABLATION_ROOT = Path("ablation_exp") / "scratch"
ABLATION_DATASETS = ["bpi13_closed_problems", "bpi13_problems", "p2p", *ADDITIONAL_DATASETS]
SEEDS = [133, 188, 456, 789, 1666]
FULL_TRAIN_VERSIONS = ("v12",)
TOPOLOGY_VERSIONS = ("v9", *FULL_TRAIN_VERSIONS)
HISTORY_VERSIONS = ("v8", *TOPOLOGY_VERSIONS)
TUNED_VERSIONS = ("v7", *HISTORY_VERSIONS)
# V6 只在 A 上预训练，不能用作全量预训练版本的初始权重。
V6_REUSE_VERSIONS = ("v7", "v8", "v9")
FINETUNE_VERSIONS = ("v6", *TUNED_VERSIONS)
SCRATCH_VERSIONS = ("v10", "v11")
SHARED_VERSIONS = ("v5", *FINETUNE_VERSIONS)
VERSIONS = ["v0", "v1", "v2", "v3", "v4", *SHARED_VERSIONS]


def add_hgnn_arguments(parser, *, final_model):
    """共享 HGNN 与最终模型使用相同的网络默认值。"""
    parser.add_argument("--hidden-dim", type=int, default=256, help="dim of hidden")
    parser.add_argument("--dropout", type=float, default=0.1 if final_model else 0.2, help="dropout")
    parser.add_argument("--num_layers", type=int, default=3 if final_model else 2, help="num_layers")


def add_version_argument(parser, *, final_stage=False, default=None):
    # V10、V11 只重训、评估最终 HGNN，不运行新的预训练或 PPO。
    versions = [*VERSIONS, *SCRATCH_VERSIONS] if final_stage else VERSIONS
    parser.add_argument("--version", type=str.lower, choices=versions, default=default,
                        help="实验版本，默认使用当前脚本的设置")


def experiment_args(parser=None, allow_training_options=False, *, final_stage=False,
                    datasets=DATASETS, seeds=SEEDS, version=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.allow_abbrev = False
    add_version_argument(parser, final_stage=final_stage, default=version)
    parser.add_argument("--datasets", nargs="+", choices=AVAILABLE_DATASETS, default=datasets)
    parser.add_argument("--seeds", nargs="+", type=int, default=seeds)
    if allow_training_options:
        return parser.parse_known_args()
    return parser.parse_args()


def ablation_parser(*, datasets=ABLATION_DATASETS, seeds=(133, 188, 456), actions=range(4)):
    parser = argparse.ArgumentParser(description="固定图 HGNN 从零训练对照", allow_abbrev=False)
    parser.add_argument("--datasets", nargs="+", choices=AVAILABLE_DATASETS, default=datasets)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
    parser.add_argument("--actions", nargs="+", type=int, choices=range(4), default=list(actions))
    return parser


def namespace(version):
    return f"{version}/" if version else ""


def routing_metrics(correct, actions):
    """Compare routing with random reassignment preserving action frequencies."""
    correct = np.asarray(correct, dtype=bool)
    actions = np.asarray(actions, dtype=int)
    fixed = correct.mean(axis=0)
    frequencies = np.bincount(actions, minlength=4) / len(actions)
    routed = correct[np.arange(len(actions)), actions].mean()
    random_acc = frequencies @ fixed
    oracle = correct.any(axis=1).mean()
    return {
        "samples": len(actions),
        "action_share": frequencies.tolist(),
        "fixed_accuracy": fixed.tolist(),
        "routed_accuracy": float(routed),
        "random_accuracy": float(random_acc),
        "routing_gain": float(routed - random_acc),
        "oracle_accuracy": float(oracle),
        "oracle_gap": float(oracle - routed),
        "disagreement": float(oracle - correct.all(axis=1).mean()),
    }


def attach_prefix_history(samples, case_ids):
    """按 prefix_arrays 的原始顺序，逐事件累积窗口截断前的历史。"""
    if len(case_ids) != len(samples):
        raise ValueError("案例编号与前缀数量不一致")
    seen_cases = set()
    for case_id, rows in groupby(zip(case_ids, samples), key=lambda row: row[0]):
        if case_id in seen_cases:
            raise ValueError("同一案例的前缀必须连续存放")
        seen_cases.add(case_id)
        previous = None
        activities = set()
        for length, (_, sample) in enumerate(rows, start=1):
            window = np.asarray(sample["activity"])
            if window.ndim != 1 or not window.size or window[-1] == 0:
                raise ValueError("活动窗口必须以有效事件结束")
            if previous is None:
                if np.any(window[:-1]):
                    raise ValueError("案例缺少首个前缀")
            elif not np.array_equal(previous[1:], window[:-1]):
                raise ValueError("相邻前缀的活动窗口不匹配")
            activities.add(window[-1])
            # 仅保存当前时刻的统计量，案例 ID 和后续事件均不进入状态。
            sample["_history"] = (length, len(activities))
            previous = window


def load_prefix_samples(root, fold, split, features_name, version=None):
    """PPO 训练、选图、分析共用。必须先恢复历史，再打乱样本。"""
    root = Path(root)
    suffix = f"_{fold}_{split}.npy"
    arrays = {name: np.load(root / (name + suffix)) for name in features_name}
    labels = np.load(root / ("label" + suffix))
    if any(len(array) != len(labels) for array in arrays.values()):
        raise ValueError(f"{root}/{split} 的特征数量与标签数量不一致")
    samples = [{name: array[i] for name, array in arrays.items()} | {"label": label}
               for i, label in enumerate(labels)]
    if version in HISTORY_VERSIONS:
        for name in ("duration", "start_duration"):
            if name not in arrays or arrays[name].shape != arrays["activity"].shape:
                raise ValueError(f"{root}/{split} 缺少与活动窗口对齐的 {name}")
        attach_prefix_history(samples, np.load(root / ("case_id" + suffix)))
    return samples


def topology_features(activity):
    """动作 3 包含全部关系。去掉反向边即可得到动作 2，无需重复构图。"""
    edges = graph_edges(activity, 3)
    src, dst = edges[("node", "repeat_next", "node")]
    spans = np.abs(np.subtract(dst, src))
    features = [
        math.log1p(len(src)),
        float(np.mean(spans > 1)) if src else 0.,
        float(spans.max()) if src else 0.,
        float(spans.mean()) if src else 0.,
        math.log1p(np.count_nonzero(spans == 0)),
    ]
    # 对两种含重复边的图，依次统计最大入度、末节点入度、最大出度、末节点出度。
    forward = edges[("node", "forward", "node")]
    backward = edges[("node", "backward", "node")]
    for bidirectional in (False, True):
        for index, repeat in ((1, dst), (0, src)):
            nodes = forward[index] + repeat
            if bidirectional:
                nodes += backward[index]
            degree = np.bincount(nodes, minlength=len(activity))
            features.extend((degree.max(), degree[-1]))
    return features


def extract_features(sample, version=None):
    """保留定长活动窗口。V8 起要求调用方在打乱样本前附加历史统计。"""
    sequence = np.asarray(sample["activity"])
    duration = np.asarray(sample.get("duration", np.zeros_like(sequence)))
    baseline = version in (None, "v0")
    if baseline:
        activity = sequence
    else:
        valid = sequence != 0
        activity = sequence[valid]
        duration = duration[valid]

    first = activity[:3].tolist()
    last = activity[-3:].tolist()
    first += [0] * (3 - len(first))
    last = [0] * (3 - len(last)) + last
    longest = calculate_longest_consecutive_subsequence(activity)
    if not baseline and len(activity) == 1:
        longest = 1
    if not len(duration):
        duration = np.zeros(1)
    features = [
        *sequence, len(activity), len(np.unique(activity)), *first, *last,
        calculate_entropy(activity), longest,
        np.mean(duration), np.max(duration), np.min(duration),
    ]
    if not baseline and version != "v1":
        features.extend(repeat_features(activity))
    if version in HISTORY_VERSIONS:
        length, distinct = sample["_history"]
        # 时间使用预处理已有的有序箱号，保留间隔顺序和最新累计时间。
        # 对无窗口上限的历史计数取对数，减少长案例对输入尺度的影响。
        features.extend(np.where(valid, sample["duration"], 0))
        features.extend([sample["start_duration"][-1], math.log1p(length),
                         math.log1p(distinct), (length - distinct) / length])
    if version in TOPOLOGY_VERSIONS:
        features.extend(topology_features(activity))
    return features


def repeat_features(activity):
    """Distances are measured between successive occurrences of each activity."""
    previous = {}
    gaps = []
    run = 0
    for index, value in enumerate(activity):
        if value in previous:
            gaps.append(index - previous[value])
        previous[value] = index
        run = run + 1 if index and activity[index - 1] == value else 1

    adjacent = gaps.count(1)
    return [
        len(gaps) / max(len(activity), 1),
        adjacent, len(gaps) - adjacent,
        np.mean(gaps) if gaps else 0, max(gaps, default=0),
        np.count_nonzero(activity == activity[-1]) if len(activity) else 0,
        run,
    ]


def data_signature(dataset, fold=0):
    """训练切分与特征映射共同标记模型，防止使用旧的补零图权重。"""
    root = Path("raw_dir") / f"{dataset}_{fold}"
    marker = root / "schema.txt"
    if not marker.is_file() or marker.read_text(encoding="utf8") != "case-temporal-v1":
        raise RuntimeError(f"请先运行 data_process.py --datasets {dataset} 生成新版数据")
    digest = hashlib.sha256()
    for file in [marker, root / "encoding.json", root / f"{dataset}_train.csv"]:
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def final_graph_name(dataset, fold, seed, version):
    # V10、V11 的输入来自同种子 V9，输出仍使用各自的版本目录。
    source = "v9" if version in SCRATCH_VERSIONS else version
    return f"{namespace(source)}{dataset}_{fold}_seed{seed}"


def check_graph_signature(dataset, graph_name):
    signature = data_signature(dataset)
    marker = Path("graph_data") / graph_name / "signature.txt"
    if not marker.exists() or marker.read_text(encoding="utf8") != signature:
        raise ValueError(f"选图数据与当前切分不匹配，请重新运行 env_train.py ({graph_name})")
    return signature


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pretrain_path(dataset, seed, choice, fold=0, version=None):
    root = Path("Pretrain") / version if version in FINETUNE_VERSIONS else Path("Pretrain")
    return (root / f"action_{choice}_{seed}" / dataset /
            f"{dataset}_fold{fold}_model.pkl")


class CosineSchedule:
    """SB3 每次 learn 重新计算剩余比例，换算回全局步数后再衰减。"""

    initial_lr = 1e-3  # 兼容旧 PPO 权重中未保存此属性的调度器

    def __init__(self, budget, end_step, initial_lr=1e-3):
        self.initial_lr = initial_lr
        self.budget = budget
        self.end_step = end_step

    def __call__(self, remaining):
        elapsed = (1 - remaining) * self.end_step
        progress = min(1.0, max(0.0, elapsed / self.budget))
        return self.initial_lr * 0.5 * (1 + math.cos(math.pi * progress))
