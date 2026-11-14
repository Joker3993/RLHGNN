# -*- coding: utf-8 -*-
"""实验二的统计核：Acc/Macro-F1、McNemar 精确检验、Wilcoxon 符号秩检验。

为什么单独成文件
----------------
这三个函数原先写在 `prefix_group_metrics.py` 里，而那个模块还带着 RLHGNN 的清单/权重
逻辑，基线仓库没法直接用。把它们抽出来之后，`baseline_group_metrics.py` 只需要
`baseline_group_common.py` + 本文件，就能在任意基线仓库里独立跑（见
`sync_baseline_common.py`）；`prefix_group_metrics.py` 反过来 re-export 这里的实现，
两份口径不会分叉。

只依赖 numpy / math，不 import 任何本项目模块。
"""

from __future__ import annotations

import math

import numpy as np


def weighted_accuracy_macro_f1(y_true, y_pred, n_classes, weights=None):
    """y_true / y_pred 均为 0 基类别下标；y_pred == -1 表示落在标签空间外。

    weights 用于 case 聚类 bootstrap：同案例的前缀共享权重。
    Macro-F1 的分母是 n_classes（数据集完整标签集），某类在子集里没出现时该类的
    F1 记 0 而不是被跳过 —— 这样不同分组、不同方法之间的 Macro-F1 才可比。
    """
    if weights is None:
        weights = np.ones(len(y_true), dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if np.any(y_true < 0) or np.any(y_true >= n_classes):
        raise ValueError("真实标签越界，说明标签空间设置错了")

    valid = (y_pred >= 0) & (y_pred < n_classes)
    yp = np.where(valid, y_pred, -1)
    correct = valid & (yp == y_true)

    total_weight = float(weights.sum())
    accuracy = float(weights[correct].sum() / total_weight) if total_weight > 0 else 0.0

    tp = np.bincount(yp[correct], weights=weights[correct], minlength=n_classes)
    pred_count = np.bincount(yp[valid], weights=weights[valid], minlength=n_classes)
    true_count = np.bincount(y_true, weights=weights, minlength=n_classes)
    denom = pred_count + true_count
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    return accuracy, float(f1.mean())


def mcnemar_exact_p(b, c):
    """McNemar 精确检验（双侧二项检验，p=q=0.5），b/c 是两种不一致方向的计数。

    在对数空间逐项累加：大测试集（如 BPI12C 有 2.7 万前缀）里 b+c 常上千，
    直接算 2.0 ** n 会 OverflowError，math.comb 也会退化成上千位大整数。
    """
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))

    log_terms = np.empty(k + 1, dtype=np.float64)
    log_terms[0] = -n * math.log(2.0)  # ln C(n,0)/2^n
    if k:
        index = np.arange(1, k + 1, dtype=np.float64)
        # C(n,i)/2^n = C(n,i-1)/2^n * (n-i+1)/i
        log_terms[1:] = log_terms[0] + np.cumsum(np.log((n - index + 1.0) / index))

    peak = float(log_terms.max())
    tail = math.exp(peak) * float(np.exp(log_terms - peak).sum())
    return float(min(1.0, 2.0 * tail))


def _average_ranks(values):
    """秩（1 基），并列取平均秩，与 scipy.stats.rankdata 默认行为一致。"""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    start = 0
    while start < n:
        end = start
        while end + 1 < n and values[order[end + 1]] == values[order[start]]:
            end += 1
        if end > start:
            ranks[order[start:end + 1]] = (start + end + 2) / 2.0
        start = end + 1
    return ranks


def wilcoxon_p(a, b):
    """Wilcoxon 符号秩检验（双侧）的 p 值，零差值按 scipy 的 "wilcox" 方式丢弃。

    不依赖 scipy：本机 scipy 编译于 numpy1，import 直接失败，若退回 nan，
    报告里 p 值就全是 nan 了。m <= 16 时枚举全部 2^m 个符号组合给精确 p
    （n=5 个种子时只有 32 种组合，是真正的精确检验）；更大的 m 用带连续性
    与并列校正的正态近似。
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("wilcoxon_p 需要按种子配对的两组等长样本")

    diff = a - b
    diff = diff[np.abs(diff) > 1e-12]
    m = len(diff)
    if m == 0:
        return 1.0

    ranks = _average_ranks(np.abs(diff))
    w_plus = float(ranks[diff > 0].sum())
    center = m * (m + 1) / 4.0
    observed = abs(w_plus - center)

    if m <= 16:
        # 所有符号组合下的 W+ 值：逐个秩做"子集和"递推
        sums = np.zeros(1 << m, dtype=np.float64)
        for k in range(m):
            block = 1 << k
            sums[block:2 * block] = sums[:block] + ranks[k]
        return float(np.mean(np.abs(sums - center) >= observed - 1e-9))

    _, tie_counts = np.unique(np.abs(diff), return_counts=True)
    tie_term = float(np.sum(tie_counts.astype(np.float64) ** 3 - tie_counts))
    variance = m * (m + 1) * (2 * m + 1) / 24.0 - tie_term / 48.0
    if variance <= 0:
        return 1.0
    z = max(observed - 0.5, 0.0) / math.sqrt(variance)
    return float(min(1.0, math.erfc(z / math.sqrt(2.0))))
