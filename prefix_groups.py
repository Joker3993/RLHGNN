"""
前缀分组（G1–G4）定义模块（实验三共用）
====================================================================

按前缀中的"重复活动"形态把每条 trace prefix 分为四组：

    Group  定义                        示例
    G1     无重复活动                  A → B → C
    G2     仅相邻重复                  A → A → B
    G3     仅非相邻重复                A → B → A
    G4     相邻与非相邻重复同时存在    A → A → B → A

判定口径与 build_graph.py 中 repeat_next 边的构造保持一致：
值 `ignore_value`（默认 0；活动编码从 1 开始，0 只作占位、不是合法活动，
build_forward_complex_graph / build_Bidirect_complex_graph 在找重复索引时
同样跳过 0，见 utils.get_index_of_duplicate_elements）不参与重复判定。

边界口径（用户确认）：按"连续段"判定——同一活动连续出现 3 次及以上
（如 A→A→A）只算相邻重复，归入 G2；只有当同一活动的相邻出现关系之外
还存在隔位重现（如 A→A→B→A，即某活动的相邻两次出现间隔 > 1）才判 G4。
非相邻重复 = 同一活动在按出现顺序排列的位置序列中，存在相邻两次出现
位置间隔 > 1（如 A→B→A 中 A 的两次出现间隔为 2）。

结构名称 → choice 编号映射（用户确认的语义映射，与 build_graph.py 对应）：
    Basic          = 0  forward             纯前向边
    Context-aware  = 1  Bidirect            前向 + 后向（上下文）
    Pattern-aware  = 2  forward_complex     前向 + 重复活动跳连（重复模式）
    Comprehensive  = 3  Bidirect_complex    双向 + 重复活动跳连（信息最全）
"""

from collections import defaultdict

import numpy as np

# ---- 组号常量 ----
G1 = 1  # 无重复
G2 = 2  # 仅相邻重复
G3 = 3  # 仅非相邻重复
G4 = 4  # 相邻 + 非相邻重复

GROUP_NAMES = {G1: "G1", G2: "G2", G3: "G3", G4: "G4"}

# ---- 图结构 choice 常量（与 build_graph.py 的 action 编号一致） ----
NUM_ACTIONS = 4
BASIC = 0
CONTEXT_AWARE = 1
PATTERN_AWARE = 2
COMPREHENSIVE = 3

STRUCTURE_NAMES = {
    BASIC: "Basic(forward)",
    CONTEXT_AWARE: "Context-aware(Bidirect)",
    PATTERN_AWARE: "Pattern-aware(forward_complex)",
    COMPREHENSIVE: "Comprehensive(Bidirect_complex)",
}

# ---- Rule 1：重复感知规则 ----
# 无重复活动（G1）选择 Context-aware；存在重复活动（G2/G3/G4）选择 Comprehensive
RULE1_MAP = {G1: CONTEXT_AWARE, G2: COMPREHENSIVE, G3: COMPREHENSIVE, G4: COMPREHENSIVE}

# ---- Rule 2：重复模式规则 ----
# G1 选择 Basic；G2、G3 选择 Pattern-aware；G4 选择 Comprehensive
RULE2_MAP = {G1: BASIC, G2: PATTERN_AWARE, G3: PATTERN_AWARE, G4: COMPREHENSIVE}

STATIC_RULE_MAPS = {"rule1": RULE1_MAP, "rule2": RULE2_MAP}


def classify_prefix_group(activity_seq, ignore_value=0):
    """
    将一条前缀（活动 id 序列，list / np.ndarray 均可）分到 G1–G4，返回组号 1-4。

    判定逻辑：
      - 相邻重复：存在 i 使 seq[i] == seq[i+1]
      - 非相邻重复：同一活动出现在位置 i < j 且 j - i > 1
      - G1：两者皆无；G2：仅相邻；G3：仅非相邻；G4：两者皆有
    """
    positions = defaultdict(list)
    for idx, value in enumerate(activity_seq):
        v = int(value)
        if v == ignore_value:
            continue
        positions[v].append(idx)

    has_adjacent = False
    has_nonadjacent = False
    for idxs in positions.values():
        for a, b in zip(idxs[:-1], idxs[1:]):
            if b - a == 1:
                has_adjacent = True
            else:
                has_nonadjacent = True

    if not (has_adjacent or has_nonadjacent):
        return G1
    if has_adjacent and not has_nonadjacent:
        return G2
    if has_nonadjacent and not has_adjacent:
        return G3
    return G4


def classify_groups(samples, ignore_value=0):
    """对 prefix 样本列表（data_dict 含 'activity'）逐条分组，返回 np.ndarray[int]。"""
    return np.asarray(
        [classify_prefix_group(sample["activity"], ignore_value=ignore_value) for sample in samples],
        dtype=np.int64,
    )
