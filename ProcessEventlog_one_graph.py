"""按案例时间划分样本，并只在最早的训练案例上拟合特征。"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

from utils import progress

ENCODING_MAP = {"bpi13_closed_problems": "gbk"}
TIME_FEATURES = ("duration", "start_duration")


def read_log(path, encoding):
    frame = pd.read_csv(path, encoding=encoding, dtype=str)
    if frame[["case", "activity", "timestamp"]].isna().any().any():
        raise ValueError(f"Missing case, activity or timestamp in {path}")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, format="%Y/%m/%d %H:%M:%S.%f")
    return frame.sort_values("timestamp", kind="stable")


def split_cases(train, test):
    """A 内留出早停集，B 学选图，C 验证，D 沿用独立测试 CSV。"""
    if set(train.case) & set(test.case):
        raise ValueError("Overlapping train and test cases")
    starts = train.groupby("case", sort=False).timestamp.min().sort_values(kind="stable")
    c = int(len(starts) * 0.9)
    b = c // 2
    holdout = int(b * 0.9)
    if not 0 < holdout < b < c < len(starts):
        raise ValueError("Insufficient cases for independent training and validation")
    if train.timestamp.max() >= test.timestamp.min():
        raise ValueError("Train events reach the test period. Run cut_train_test.py first.")
    # 相同时刻开始的案例归入同一段，跨界案例只保留截止时间前的事件。
    parts = {}
    lower = starts.iloc[0]
    for role, upper in zip(("fit", "stop", "route", "val"),
                           (starts.iloc[holdout], starts.iloc[b], starts.iloc[c], test.timestamp.min())):
        ids = starts.index[(starts >= lower) & (starts < upper)]
        parts[role] = train[train.case.isin(ids) & (train.timestamp < upper)].copy()
        lower = upper
    parts["test"] = test.copy()
    for role, frame in parts.items():
        if not frame.case.duplicated().any():
            raise ValueError(f"No next-event samples in {role}")
    return parts


def event_features(frame):
    frame = frame.copy()
    groups = frame.groupby("case", sort=False)
    for col in frame.columns.difference(["case", "timestamp", "activity"]):
        frame[col] = groups[col].ffill()
    frame["duration"] = groups.timestamp.diff().dt.total_seconds().fillna(0)
    frame["start_duration"] = (frame.timestamp - groups.timestamp.transform("first")).dt.total_seconds()
    return frame


def fit_transform(parts):
    frames = {role: event_features(frame) for role, frame in parts.items()}
    fit = frames["fit"]
    sizes = fit.groupby("case").size()
    width = max(2, round(sizes.mean()))
    config = {"width": width, "max_trace": int(sizes.max()), "vocab": {}, "bins": {}}
    columns = [name for name in fit if name not in ("case", "timestamp")]
    for name in columns:
        if name in TIME_FEATURES:
            # 有序箱号从 1 开始，保留 0 给补零。
            bins = KBinsDiscretizer(n_bins=width, encode="ordinal", strategy="quantile", subsample=None)
            bins.fit(fit[[name]])
            config["bins"][name] = bins.bin_edges_[0][1:-1].tolist()
            for frame in frames.values():
                frame[name] = bins.transform(frame[[name]]).ravel().astype(np.int64) + 1
        else:
            tokens = sorted(fit[name].dropna().unique())
            mapping = {token: index for index, token in enumerate(tokens, start=1)}
            config["vocab"][name] = mapping
            # 未见类别和缺失属性用独立的保留编号，不和 PAD 共用。
            for frame in frames.values():
                frame[name] = frame[name].map(mapping).fillna(len(mapping) + 1).astype(np.int64)
    return frames, columns, config


def prefix_arrays(frame, columns, width):
    count = len(frame) - frame.case.nunique()
    arrays = {name: np.zeros((count, width), dtype=np.int64) for name in columns}
    labels = np.empty(count, dtype=np.int64)
    case_ids = []
    offset = 0
    for case_id, group in progress(frame.groupby("case", sort=True), "提取前缀 | 案例"):
        length = len(group) - 1
        if not length:
            continue
        rows = slice(offset, offset + length)
        for name in columns:
            values = np.pad(group[name].to_numpy()[:-1], (width - 1, 0))
            arrays[name][rows] = np.lib.stride_tricks.sliding_window_view(values, width)
        labels[rows] = group.activity.to_numpy()[1:]
        case_ids.extend([case_id] * length)
        offset += length
    return arrays, labels, np.asarray(case_ids)


def save_metadata(path, columns, config):
    metadata = {"mean_trace": config["width"], "max_trace": config["max_trace"],
                "features_name": columns}
    for name, mapping in config["vocab"].items():
        metadata[name + "_info"] = len(mapping) + 1
    for name, edges in config["bins"].items():
        metadata[name + "_info"] = len(edges) + 1
    for key, value in metadata.items():
        with (path / f"{key}.npy").open("wb") as handle:
            pickle.dump(value, handle)
    (path / "encoding.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf8")


class PreProcess:
    def __init__(self, event_log):
        self.eventlog = event_log

    def prepare(self):
        dataset = self.eventlog
        source = Path("train_test_data") / dataset
        encoding = ENCODING_MAP.get(dataset, "utf-8")
        train, test = [read_log(source / f"{dataset}_kfoldcv_0_{split}.csv", encoding)
                       for split in ("train", "test")]
        parts = split_cases(train, test)
        frames, columns, config = fit_transform(parts)
        return parts, frames, columns, config

    def main_process(self):
        from data_process import save_dataset

        save_dataset(self.eventlog, *self.prepare())
