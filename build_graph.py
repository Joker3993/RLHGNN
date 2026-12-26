"""离线构图和 PPO 选图共用同一套节点与关系定义。"""
import numpy as np

from utils import get_index_of_duplicate_elements


def graph_edges(activity, action):
    if action not in range(4):
        raise ValueError(f"Invalid graph action: {action}")
    size = len(activity)
    if not size:
        raise ValueError("A prefix must contain at least one event")

    src = list(range(size - 1))
    dst = list(range(1, size))
    # 单事件没有时间方向，四种动作保留同一条自环。
    forward = (src, dst) if size > 1 else ([0], [0])
    repeat = ([], [])
    if action in (2, 3):
        for positions in get_index_of_duplicate_elements(activity):
            for current in positions:
                for other in positions:
                    # 连接相同活动在另一次出现时的后继，限于已观察到的事件。
                    if current != other and other + 1 < size:
                        repeat[0].append(current)
                        repeat[1].append(other + 1)
    return {
        ("node", "forward", "node"): forward,
        ("node", "backward", "node"): (dst, src) if action in (1, 3) else ([], []),
        ("node", "repeat_next", "node"): repeat,
    }


def build_graph(prefix, action, attr_label, features_name):
    import dgl
    import torch

    activity = np.asarray(prefix)
    valid = activity != 0
    events = activity[valid]
    graph = dgl.heterograph(graph_edges(events, action), num_nodes_dict={"node": len(events)})
    for name in features_name:
        values = np.asarray(attr_label[name])
        if values.shape != activity.shape:
            raise ValueError(f"Misaligned prefix attribute: {name}")
        graph.ndata[name] = torch.as_tensor(values[valid], dtype=torch.long)
    return graph
