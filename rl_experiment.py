"""Shared CLI and artifact locations for the three PPO pipeline stages."""
import argparse

import numpy as np

DATASETS = [
    "bpi13_closed_problems", "bpi13_problems", "OTC", "bpi13_incidents",
    "bpi12w_complete", "p2p", "bpi12_all_complete", "BPI2020_Prepaid",
]
SEEDS = [133, 188, 456, 789, 1666]
VERSIONS = ["v0"]


def experiment_args(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str.lower, choices=VERSIONS,
                        help="Omit to use the original paths and baseline.")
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
