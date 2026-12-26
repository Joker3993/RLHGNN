"""Shared CLI and artifact locations for the three PPO pipeline stages."""
import argparse

import numpy as np

from utils import calculate_entropy, calculate_longest_consecutive_subsequence

DATASETS = [
    "bpi13_closed_problems", "bpi13_problems", "OTC", "bpi13_incidents",
    "bpi12w_complete", "p2p", "bpi12_all_complete", "BPI2020_Prepaid",
]
SEEDS = [133, 188, 456, 789, 1666]
VERSIONS = ["v0", "v1", "v2", "v3", "v4"]


def add_version_argument(parser):
    parser.add_argument("--version", type=str.lower, choices=VERSIONS,
                        help="Omit to use the original paths and baseline.")


def experiment_args(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    add_version_argument(parser)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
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
