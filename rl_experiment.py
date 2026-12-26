"""Shared CLI and artifact locations for the three PPO pipeline stages."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from utils import calculate_entropy, calculate_longest_consecutive_subsequence

DATASETS = [
    "bpi13_closed_problems", "bpi13_problems", "OTC", "bpi13_incidents",
    "bpi12w_complete", "p2p", "bpi12_all_complete", "BPI2020_Prepaid",
]
SEEDS = [133, 188, 456, 789, 1666]
FINETUNE_VERSIONS = ("v6", "v7")
SHARED_VERSIONS = ("v5", *FINETUNE_VERSIONS)
VERSIONS = ["v0", "v1", "v2", "v3", "v4", *SHARED_VERSIONS]


def add_hgnn_arguments(parser, *, final_model):
    """共享 HGNN 与最终模型使用相同的网络默认值。"""
    parser.add_argument("--hidden-dim", type=int, default=256, help="dim of hidden")
    parser.add_argument("--dropout", type=float, default=0.1 if final_model else 0.2, help="dropout")
    parser.add_argument("--num_layers", type=int, default=3 if final_model else 2, help="num_layers")


def add_version_argument(parser):
    parser.add_argument("--version", type=str.lower, choices=VERSIONS,
                        help="Omit to use the original paths and baseline.")


def experiment_args(parser=None, allow_training_options=False):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.allow_abbrev = False
    add_version_argument(parser)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    if allow_training_options:
        return parser.parse_known_args()
    return parser.parse_args()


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


def extract_features(sample, version=None):
    """Keep the padded sequence width fixed, mask only the statistics in v1+."""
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
