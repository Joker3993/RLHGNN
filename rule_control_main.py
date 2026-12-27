"""
实验三：PPO 与基于规则的图结构选择方法对比（Rule-based Selection Control）
====================================================================

实验目标
--------
验证 RLHGNN 的 PPO 是否比简单、可解释的规则选择器带来额外收益。
用三种规则选择器替代 PPO 策略为每条 prefix 选择图结构，其余流程与
RLHGNN 最终训练完全一致（同 final_main.py 配置从头训练 HGNN，同一测试集评估）。

前缀分组（见 prefix_groups.py）
    G1  无重复活动                 A → B → C
    G2  仅相邻重复                 A → A → B
    G3  仅非相邻重复               A → B → A
    G4  相邻与非相邻重复同时存在   A → A → B → A

三种规则（结构名称 → choice 的映射见 prefix_groups.py，用户确认的语义映射）：
    Rule 1 重复感知规则：
        无重复活动（G1）选择 Context-aware(1)；存在重复活动（G2/G3/G4）
        选择 Comprehensive(3)。
    Rule 2 重复模式规则：
        G1 选择 Basic(0)；G2、G3 选择 Pattern-aware(2)；G4 选择
        Comprehensive(3)。
    Rule 3 验证集最优规则（数据驱动，禁止接触测试集）：
        用四个固定结构 HGNN（消融实验模型 ablation_exp/<dataset>/action_{c}/
        seed{seed}/，与最终 HGNN 相同配置训练）在【验证集】上的预测结果，
        分别统计 G1–G4 中各结构的 Accuracy，为每组选择 Accuracy 最高的图
        结构（并列时取 choice 编号最小者）。每个数据集、每个随机种子分别
        确定映射；得到的组→结构映射同时用于训练、验证和测试集的选图。
        若某组在验证集中无样本，则退化为用该 (dataset, seed) 验证集整体
        Accuracy 最高的结构（并在输出中标注 fallback）。
        整个规则确定过程不使用任何测试集信息。

对照意义
--------
若规则方法能达到与 PPO 接近的效果，说明 PPO 的额外收益有限；
反之则说明 PPO 的动态选择机制优于可解释的静态规则。

输出（与 RLHGNN 主实验路径隔离，不会覆盖其结果）
    graph_data/<dataset>_0_seed<seed>_rule{1,2,3}/{train,val,test}_graphs
    graph_data/<dataset>_0_seed<seed>_rule{1,2,3}/actions_{split}.npy
    graph_data/<dataset>_0_seed<seed>_rule{1,2,3}/groups_{split}.npy
    graph_data/<dataset>_0_seed<seed>_rule3/rule3_mapping.txt        (仅 rule3)
    final_train_rule/rule{X}/<dataset>/seed<seed>/<dataset>_fold0_seed<seed>_model.pkl
    result_final_train_rule/rule{X}/<dataset>/seed<seed>/<dataset>_seed<seed>.txt
    result_final_train_rule/rule{X}/<dataset>/<dataset>_rule{X}_summary.txt (5 seed mean±SD)
    result_final_train_rule/<dataset>_rule_vs_ppo_summary.txt  (三种规则 vs RLHGNN 汇总)

前置依赖
    - Step 1 数据预处理（raw_dir/<dataset>_0/ 的 prefix 样本与按 choice 保存的图）
    - Rule 3 额外需要消融模型：python ablation_main.py
      （ablation_exp/<dataset>/action_{c}/seed{seed}/…_model.pkl，choice 0–3 × 5 seeds）
    - Rule 1 / Rule 2 不需要任何已训练模型。
    - RLHGNN 对比汇总需要 result_final_train/<dataset>/<dataset>_summary.txt
      （metrics_final.py 产物）；缺失时汇总中 RLHGNN 一栏标注 N/A。

用法
    python rule_control_main.py                                    # 全部数据集 × 5 seeds × 3 规则
    python rule_control_main.py --datasets p2p --seeds 133         # 快速验证
    python rule_control_main.py --rules rule1 rule2                # 只跑部分规则
    python rule_control_main.py --skip-existing                    # 断点续跑
    python rule_control_main.py --rebuild-graphs                   # 强制重建图数据集
"""

import argparse
import copy
import os
import re
import time
import warnings

import dgl
import numpy as np
import torch
from dgl.dataloading import GraphDataLoader
from imblearn.metrics import geometric_mean_score
from sklearn.metrics import precision_recall_fscore_support
from utils import macro_ranking_scores
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from MyDataset_ablation import MyDataset as AblationMyDataset
from MyDataset_final import MyDataset
from build_graph import build_graph
from model.model import HeteroSAGE
from prefix_groups import (GROUP_NAMES, NUM_ACTIONS, STATIC_RULE_MAPS, STRUCTURE_NAMES,
                           classify_groups)

warnings.filterwarnings("ignore", category=UserWarning)

# ====================== 实验配置 ======================
RULE_LIST = ["rule1", "rule2", "rule3"]

GRAPH_ROOT = "graph_data"
MODEL_ROOT = "final_train_rule"
RESULT_ROOT = "result_final_train_rule"

# RLHGNN 主实验的汇总文件（metrics_final.py 产物），用于对比汇总
RLHGNN_SUMMARY_TEMPLATE = "result_final_train/{dataset}/{dataset}_summary.txt"

SEED_LIST = [133, 188, 456, 789, 1666]
DATASET_LIST = [
    # 'bpi13_closed_problems',
    # 'bpi13_problems',
    # 'OTC',
    # 'bpi13_incidents',
    'bpi12w_complete',
    # 'p2p',
    # 'bpi12_all_complete',
    # 'BPI2020_Prepaid',
]


def get_device(gpu):
    if torch.cuda.is_available() and gpu < torch.cuda.device_count():
        return torch.device(f'cuda:{gpu}')
    else:
        return torch.device('cpu')


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ====================== Rule 3：验证集最优规则 ======================

def load_fixed_choice_model(ablation_root, dataset, fold, choice, seed, device):
    model_path = os.path.join(
        ablation_root, dataset, f"action_{choice}", f"seed{seed}",
        f"{dataset}_fold{fold}_seed{seed}_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing ablation checkpoint: {model_path}\n"
            f"Rule 3 requires ablation models — run `python ablation_main.py` first, "
            f"or use --rules rule1 rule2.")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()
    return model


def predict_fixed_choice(model, loader, device):
    """固定结构模型在给定 loader 上的逐样本预测（与 ablation_oracle_ceiling.predict_one_choice 一致）。"""
    all_labels = []
    all_preds = []
    with torch.inference_mode():
        for batch in loader:
            batch = [item.to(device) for item in batch]
            positive_graph, labels = batch
            if device.type == "cuda":
                with autocast():
                    logits = model(positive_graph)
            else:
                logits = model(positive_graph)
            all_labels.extend(labels.detach().cpu().tolist())
            all_preds.extend(logits.argmax(1).detach().cpu().tolist())
    return np.asarray(all_labels, dtype=np.int64), np.asarray(all_preds, dtype=np.int64)


def _argmax_choice_first_tie(acc_by_choice):
    """在 choice 0..3 中选 Accuracy 最高者；并列时取 choice 编号最小者（确定性）。"""
    best_choice, best_acc = 0, -1.0
    for choice in range(NUM_ACTIONS):
        if acc_by_choice[choice] > best_acc:
            best_acc = acc_by_choice[choice]
            best_choice = choice
    return best_choice, best_acc


def compute_rule3_mapping(args, dataset, seed, fold, device, val_groups, val_samples):
    """
    用四个固定结构（消融）HGNN 在验证集上的预测，为 G1–G4 各选 Accuracy 最高的结构。

    val_samples 为 load_prefix_samples 返回的 val 样本列表，其 'label' 字段
    即建图时写入 dgl 图的标签来源——直接从内存取用，与 Positive_graph_val_choice_*
    的标签天然同源同序，避免重复读 raw_dir 下 label npy（该文件在不同机器上
    np.load 出来的类型可能是 ndarray 也可能是 list，不可依赖）。

    返回 (mapping, info)：
        mapping : {group(1-4): choice(0-3)}
        info    : {'acc_table': {(group, choice): acc},
                   'val_overall': (best_choice, best_acc),
                   'fallback_groups': [group, ...]}  （验证集中无样本而退化到整体最优的组）
    """
    num_workers = 0 if os.name == 'nt' else min(args.num_workers, os.cpu_count() or 1)

    # 验证集原始标签（load_prefix_samples 的样本顺序即图数据的索引顺序）
    raw_val_labels = np.asarray([sample['label'] for sample in val_samples],
                                dtype=np.int64).reshape(-1)

    acc_table = {}
    for choice in range(NUM_ACTIONS):
        val_set = AblationMyDataset(name=f"{dataset}_{fold}", type="val", choice=choice)
        loader = GraphDataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=num_workers)
        model = load_fixed_choice_model(args.ablation_root, dataset, fold, choice, seed, device)
        labels, preds = predict_fixed_choice(model, loader, device)

        if len(labels) != len(raw_val_labels) or not np.array_equal(labels, raw_val_labels):
            raise ValueError(
                f"Label order mismatch for {dataset} seed={seed} choice={choice}: "
                f"raw_dir val labels vs Positive_graph_val_choice_{choice} labels")
        if len(labels) != len(val_groups):
            raise ValueError(
                f"Val length mismatch for {dataset} seed={seed}: "
                f"{len(labels)} graphs vs {len(val_groups)} prefix samples")

        correct = (preds == labels)
        for g in [1, 2, 3, 4]:
            mask = (val_groups == g)
            acc_table[(g, choice)] = float(correct[mask].mean()) if mask.any() else None
        del model

    # 验证集整体 Accuracy 最优结构（fallback 用；组内 accuracy 按组样本数加权
    # 即等价于验证集全样本 accuracy）
    def overall_val_acc(choice):
        num, den = 0.0, 0
        for g in [1, 2, 3, 4]:
            acc = acc_table[(g, choice)]
            if acc is not None:
                n_g = int(np.sum(val_groups == g))
                num += acc * n_g
                den += n_g
        return num / den if den else 0.0

    overall_best, overall_acc = _argmax_choice_first_tie(
        {choice: overall_val_acc(choice) for choice in range(NUM_ACTIONS)})

    # 每组验证集 Accuracy 最高的结构（并列取最小 choice）；
    # 验证集中无样本的组退化为整体最优结构
    mapping = {}
    fallback_groups = []
    for g in [1, 2, 3, 4]:
        acc_by_choice = [acc_table[(g, c)] for c in range(NUM_ACTIONS)]
        if all(a is None for a in acc_by_choice):
            fallback_groups.append(g)
            mapping[g] = overall_best
        else:
            best_choice, _ = _argmax_choice_first_tie(
                [a if a is not None else -1.0 for a in acc_by_choice])
            mapping[g] = best_choice

    info = {"acc_table": acc_table, "val_overall": (overall_best, overall_acc),
            "fallback_groups": fallback_groups}
    return mapping, info


def write_rule3_mapping(dataset, fold, seed, graph_root, mapping, info):
    """把 Rule 3 的组→结构映射和验证集 Accuracy 表写到图数据集目录，供论文核对。"""
    path = os.path.join(graph_root, "rule3_mapping.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("Rule 3 (validation-best) group -> structure mapping\n")
        f.write(f"dataset={dataset} fold={fold} seed={seed}\n")
        f.write("Determined ONLY from validation-set Accuracy of the four fixed-structure "
                "HGNNs (ablation models); test set never consulted.\n\n")
        f.write("Validation accuracy per (group, structure):\n")
        for g in [1, 2, 3, 4]:
            row = []
            for c in range(NUM_ACTIONS):
                acc = info["acc_table"][(g, c)]
                row.append("n/a" if acc is None else f"{acc:.4f}")
            f.write(f"  {GROUP_NAMES[g]}: " + "  ".join(
                f"{STRUCTURE_NAMES[c].split('(')[0]}={row[c]}" for c in range(NUM_ACTIONS)) + "\n")
        f.write(f"\nValidation overall best: {STRUCTURE_NAMES[info['val_overall'][0]]} "
                f"(acc={info['val_overall'][1]:.4f})\n")
        if info["fallback_groups"]:
            f.write(f"Fallback groups (no val samples in group -> overall best): "
                    f"{[GROUP_NAMES[g] for g in info['fallback_groups']]}\n")
        f.write("\nFinal mapping:\n")
        for g in [1, 2, 3, 4]:
            f.write(f"  {GROUP_NAMES[g]} -> choice {mapping[g]} "
                    f"({STRUCTURE_NAMES[mapping[g]]})\n")
    print(f"  [Rule3] mapping saved: {path}")
    for g in [1, 2, 3, 4]:
        print(f"    {GROUP_NAMES[g]} -> {STRUCTURE_NAMES[mapping[g]]}")


# ====================== 按规则选图并构建混合图数据集 ======================

def rule_action_for_groups(rule, groups, rule3_mapping=None):
    """给定每条 prefix 的组号，返回每条 prefix 的图结构 choice。"""
    if rule in STATIC_RULE_MAPS:
        rule_map = STATIC_RULE_MAPS[rule]
        return np.asarray([rule_map[int(g)] for g in groups], dtype=np.int64)
    elif rule == "rule3":
        if rule3_mapping is None:
            raise ValueError("rule3 requires a precomputed mapping")
        return np.asarray([rule3_mapping[int(g)] for g in groups], dtype=np.int64)
    else:
        raise ValueError(f"Unknown rule: {rule}")


def generate_rule_graph_dataset(dataset, fold, seed, rule, features_name, splits,
                                args, device):
    """
    按规则为 train/val/test 的每条 prefix 选择图结构并构建混合图数据集，
    保存到 graph_data/<dataset>_<fold>_seed<seed>_<rule>/。
    """
    graph_root = f"./{GRAPH_ROOT}/{dataset}_{fold}_seed{seed}_{rule}"
    os.makedirs(graph_root, exist_ok=True)

    print(f"  [{rule}] 图结构选择：{dataset} (seed={seed})")

    rule3_mapping = None
    if rule == "rule3":
        val_samples = splits["val"]
        val_groups = classify_groups(val_samples)
        rule3_mapping, info = compute_rule3_mapping(args, dataset, seed, fold, device,
                                                    val_groups, val_samples)
        write_rule3_mapping(dataset, fold, seed, graph_root, rule3_mapping, info)

    for split in ["train", "val", "test"]:
        samples = splits[split]
        groups = classify_groups(samples)
        actions = rule_action_for_groups(rule, groups, rule3_mapping)

        graphs = []
        labels = []
        for sample, action in tqdm(zip(samples, actions), total=len(samples),
                                   desc=f"  building {rule} graphs ({split})", leave=False):
            graphs.append(build_graph(sample['activity'], int(action), sample, features_name))
            labels.append(sample['label'])

        dgl.save_graphs(f"{graph_root}/{split}_graphs", graphs,
                        {"label": torch.tensor(labels)})
        np.save(f"{graph_root}/actions_{split}.npy", actions)
        np.save(f"{graph_root}/groups_{split}.npy", groups)

        total = len(actions)
        print(f"    [{split}] n={total}, group / action distribution:")
        for g in [1, 2, 3, 4]:
            mask = groups == g
            g_count = int(mask.sum())
            if g_count:
                # 按组规则选图：同一组内的 action 唯一
                g_action = int(actions[mask][0])
                print(f"      {GROUP_NAMES[g]}: {g_count} ({g_count / total * 100:.1f}%)"
                      f" -> Action {g_action}")
        action_line = ", ".join(
            f"Action {a}={int(np.sum(actions == a))}" for a in range(NUM_ACTIONS))
        print(f"      actions: {action_line}")

    print(f"  [OK] {rule} graph dataset saved: {graph_root}")
    return graph_root


# ====================== 训练 final HGNN（与 final_main.py 同配置） ======================
# 说明：以下 train / validate / evaluate_test 与 random_control_main.py（即 final_main.py
#       的对照版本）逐行一致，以保证规则对照实验与 RLHGNN 主实验的唯一差异只有
#       "图结构的选择机制"。

def train(model, train_loader, loss_func, optimizer, device, data_length, scaler=None, clip_grad_norm=2.0):
    model.train()

    total_loss = 0
    total_accuracy = 0
    total_step = 0

    for batch in train_loader:
        batch = [item.to(device) for item in batch]

        Positive_graph, labels = batch

        if scaler is not None:
            with autocast():
                logits = model(Positive_graph)
                logits = logits.to(device)
                loss = loss_func(logits, labels)
        else:
            logits = model(Positive_graph)
            logits = logits.to(device)
            loss = loss_func(logits, labels)

        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            optimizer.step()

        total_loss += loss.item()
        total_accuracy += (logits.argmax(1) == labels).sum().item()
        total_step += 1

    return total_loss / total_step, total_accuracy / data_length


def validate(model, loss_func, val_loader, device, data_length):
    model.eval()

    total_loss = 0
    total_accuracy = 0
    total_test_step = 0
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for batch in val_loader:
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            if device.type == 'cuda':
                with autocast():
                    logits = model(Positive_graph)
                    logits = logits.to(device)
                    loss = loss_func(logits, labels)
            else:
                logits = model(Positive_graph)
                logits = logits.to(device)
                loss = loss_func(logits, labels)

            total_loss += loss.item()
            total_accuracy += (logits.argmax(1) == labels).sum().item()
            total_test_step += 1

            all_labels.append(labels)
            all_preds.append(logits.argmax(1))

    y_true = torch.cat(all_labels, 0).to('cpu')
    y_pred = torch.cat(all_preds, 0).to('cpu')
    _, _, val_f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', pos_label=None,
                                                      zero_division=0)

    return total_loss / total_test_step, total_accuracy / data_length, val_f1


def evaluate_test(model, test_loader, device, data_length):
    """
    测试集评估：指标计算方式与 metrics_final.py 完全一致
    （不启用 autocast，避免 fp16 推理在类别边界上带来与论文指标脚本的差异）。
    """
    model.eval()

    total_loss = 0
    total_accuracy = 0
    all_labels = []
    all_preds = []
    scores = []

    loss_func = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for batch in test_loader:
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            logits = model(Positive_graph)
            scores.append(logits.softmax(dim=1).cpu())
            loss = loss_func(logits, labels)

            total_loss += loss.item()
            total_accuracy += (logits.argmax(1) == labels).sum().item()

            all_labels.append(labels)
            all_preds.append(logits.argmax(1))

    Y_test_int = torch.cat(all_labels, 0).to('cpu')
    preds_a = torch.cat(all_preds, 0).to('cpu')

    accuracy = total_accuracy / data_length
    _, _, fscore, _ = precision_recall_fscore_support(Y_test_int, preds_a, average='macro',
                                                      pos_label=None, zero_division=0)

    auc_score_macro, prauc_score_macro, ap_macro = macro_ranking_scores(
        Y_test_int, torch.cat(scores))
    g_mean = geometric_mean_score(Y_test_int, preds_a, average="macro")

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(fscore),
        "auc_macro": float(auc_score_macro),
        "prauc_macro": float(prauc_score_macro),
        "ap_macro": float(ap_macro),
        "g_mean": float(g_mean),
        "test_loss": float(total_loss / max(len(test_loader), 1)),
    }


def train_final_model(args, dataset, seed, rule, fold=0):
    """在规则选择的混合图数据集上从头训练 final HGNN（与 RLHGNN 最终 HGNN 同配置），并评估测试集。"""
    device = get_device(args.gpu)

    dataset_name = f"{dataset}_{fold}_seed{seed}_{rule}"

    print(f"\n{'=' * 70}")
    print(f"[Rule Control] dataset={dataset}  seed={seed}  rule={rule}  graphs={dataset_name}")
    print(f"{'=' * 70}")
    print(f"hidden_dim: {args.hidden_dim}, num_epochs: {args.num_epochs}, lr: {args.lr}, "
          f"batch_size: {args.batch_size}, dropout: {args.dropout}, num_layers: {args.num_layers}")
    print(f"label_smoothing: {args.label_smoothing}, weight_decay: {args.weight_decay}, "
          f"clip_grad_norm: {args.clip_grad_norm}, patience: {args.early_stop_patience}")

    dataset_train = MyDataset(name=dataset_name, type="train")
    dataset_val = MyDataset(name=dataset_name, type="val")
    dataset_test = MyDataset(name=dataset_name, type="test")

    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = HeteroSAGE(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        dataname=dataset,
        fold=fold,
        num_layers=args.num_layers
    )

    num_workers = 0 if os.name == 'nt' else min(args.num_workers, os.cpu_count() or 1)
    train_loader = GraphDataLoader(dataset_train, batch_size=args.batch_size, shuffle=True,
                                   num_workers=num_workers)
    val_loader = GraphDataLoader(dataset_val, batch_size=args.batch_size, num_workers=num_workers)
    test_loader = GraphDataLoader(dataset_test, batch_size=args.batch_size, num_workers=num_workers)

    model.to(device)

    loss_func = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = torch.optim.NAdam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay
    )

    scaler = GradScaler() if device.type == 'cuda' else None
    if scaler is not None:
        print("AMP (Automatic Mixed Precision) is enabled.")

    # 学习率调度：预热 + 余弦退火（与 final_main.py 一致）
    warmup_epochs = min(5, max(1, args.num_epochs - 1))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs),
            CosineAnnealingLR(optimizer, T_max=args.num_epochs - warmup_epochs, eta_min=1e-6)
        ],
        milestones=[warmup_epochs]
    )

    patience = args.early_stop_patience

    no_improvement_count = 0
    best_epoch = 0
    best_state = None
    best_val_score = float('-inf')

    for epoch in range(args.num_epochs):
        train_loss, train_accuracy = train(
            model,
            train_loader,
            loss_func,
            optimizer,
            device,
            len(dataset_train),
            scaler,
            clip_grad_norm=args.clip_grad_norm,
        )
        val_loss, val_accuracy, val_f1 = validate(model, loss_func, val_loader, device, len(dataset_val))
        val_score = val_accuracy
        current_lr = scheduler.get_last_lr()[0]
        print(
            f'Epoch [{epoch + 1}/{args.num_epochs}], '
            f'Train Loss: {train_loss:.3f},'
            f'Train Acc: {train_accuracy:.3f},'
            f' Val Loss: {val_loss:.3f},'
            f' Val Acc: {val_accuracy:.3f},'
            f' Val F1: {val_f1:.3f},'
            f' Val Score: {val_score:.3f},'
            f' LR: {current_lr:.6f}')

        if round(val_score, 4) >= round(best_val_score, 4):
            best_val_score = val_score
            best_epoch = epoch + 1
            no_improvement_count = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_improvement_count += 1
            if no_improvement_count >= patience:
                print("Early stopping: Validation score has not improved for {} epochs.".format(patience))
                break

        scheduler.step()

    # ---- 保存最优模型 ----
    save_dir = os.path.join(MODEL_ROOT, rule, dataset, f"seed{seed}")
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f'{dataset}_fold{fold}_seed{seed}_model.pkl')

    model.load_state_dict(best_state)
    torch.save(model, model_path)

    check_model = torch.load(model_path, weights_only=False)
    check_model.to(device)
    val_loss, val_accuracy, val_f1 = validate(check_model, loss_func, val_loader, device, len(dataset_val))
    print('-' * 89)
    print(f'Best_Epoch [{best_epoch:d}/{args.num_epochs}]. In best model: '
          f'Validation Loss: {val_loss:.3f}, Val Acc: {val_accuracy:.3f}, Val F1: {val_f1:.3f}')

    # ---- 测试集评估 ----
    metrics = evaluate_test(check_model, test_loader, device, len(dataset_test))
    print(f'Best_Epoch [{best_epoch:d}/{args.num_epochs}]. Test -> '
          f"loss={metrics['test_loss']:.3f} accuracy={metrics['accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} "
          f"AUC={metrics['auc_macro']:.4f} PRAUC={metrics['prauc_macro']:.4f} AP={metrics['ap_macro']:.4f} "
          f"Gmean={metrics['g_mean']:.4f}")
    print('-' * 89)

    metrics['best_epoch'] = best_epoch
    metrics['model_path'] = model_path
    return metrics


# ====================== 结果写出 ======================

def write_seed_result(dataset, seed, rule, metrics):
    result_dir = os.path.join(RESULT_ROOT, rule, dataset, f"seed{seed}")
    os.makedirs(result_dir, exist_ok=True)

    result_summary = (
        f"Result -> test_loss={metrics['test_loss']:.4f} "
        f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"AUC={metrics['auc_macro']:.4f} PRAUC={metrics['prauc_macro']:.4f} AP={metrics['ap_macro']:.4f} "
        f"Gmean={metrics['g_mean']:.4f}"
    )
    with open(os.path.join(result_dir, f"{dataset}_seed{seed}.txt"), 'a') as outfile:
        outfile.write(f"# Rule-based Graph-Structure Selection ({rule}, best_epoch={metrics['best_epoch']})\n")
        outfile.write(result_summary)
        outfile.write('\n\n')


def write_dataset_summary(dataset, rule, seeds, metrics_list):
    result_dir = os.path.join(RESULT_ROOT, rule, dataset)
    os.makedirs(result_dir, exist_ok=True)
    summary_path = os.path.join(result_dir, f"{dataset}_{rule}_summary.txt")

    accuracies = [m['accuracy'] for m in metrics_list]
    macro_f1s = [m['macro_f1'] for m in metrics_list]
    ddof = 1 if len(accuracies) > 1 else 0  # 单 seed 时 ddof=1 会得到 nan

    with open(summary_path, 'w') as summary_file:
        summary_file.write(f"Rule-based Graph-Structure Selection ({rule})\n")
        summary_file.write(f"Dataset: {dataset}\n")
        summary_file.write(f"Seeds: {seeds}\n\n")
        for seed, m in zip(seeds, metrics_list):
            summary_file.write(
                f"seed={seed} accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                f"AUC={m['auc_macro']:.4f} PRAUC={m['prauc_macro']:.4f} AP={m['ap_macro']:.4f} "
                f"Gmean={m['g_mean']:.4f} test_loss={m['test_loss']:.4f} "
                f"best_epoch={m['best_epoch']}\n")

        summary_file.write(f"\naccuracy_mean={float(np.mean(accuracies)):.4f}\n")
        summary_file.write(f"accuracy_std={float(np.std(accuracies, ddof=ddof)):.4f}\n")
        summary_file.write(f"macro_f1_mean={float(np.mean(macro_f1s)):.4f}\n")
        summary_file.write(f"macro_f1_std={float(np.std(macro_f1s, ddof=ddof)):.4f}\n")

    print(f"\n[Summary] {dataset} {rule}: "
          f"accuracy={np.mean(accuracies):.4f}±{np.std(accuracies, ddof=ddof):.4f}, "
          f"macro_f1={np.mean(macro_f1s):.4f}±{np.std(macro_f1s, ddof=ddof):.4f}")
    print(f"[Summary] saved: {summary_path}")


def parse_rlhgnn_summary(dataset):
    """
    解析 RLHGNN 主实验的汇总文件 result_final_train/<dataset>/<dataset>_summary.txt
    （metrics_final.py 产物，行格式：seed=133 accuracy=0.8328 macro_f1=0.7023）。
    返回 {seed(int): (accuracy, macro_f1)}；文件缺失时返回空 dict。
    """
    path = RLHGNN_SUMMARY_TEMPLATE.format(dataset=dataset)
    if not os.path.exists(path):
        return {}
    pattern = re.compile(r"seed=(\d+)\s+accuracy=([\d.]+)\s+macro_f1=([\d.]+)")
    results = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                results[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return results


def _mean_std_str(values):
    ddof = 1 if len(values) > 1 else 0
    return f"{np.mean(values):.4f}±{np.std(values, ddof=ddof):.4f}"


def write_rule_vs_ppo_summary(dataset, rule_metrics_by_seed):
    """
    汇总三种规则方法与 RLHGNN 在同一测试集上的 Accuracy / Macro-F1（Mean ± SD）。

    rule_metrics_by_seed: {rule: {seed: metrics_dict}}
    """
    os.makedirs(RESULT_ROOT, exist_ok=True)
    summary_path = os.path.join(RESULT_ROOT, f"{dataset}_rule_vs_ppo_summary.txt")

    rlhgnn = parse_rlhgnn_summary(dataset)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Experiment 3: PPO vs rule-based graph-structure selection\n")
        f.write(f"Dataset: {dataset}\n\n")

        all_seeds = sorted({s for m in rule_metrics_by_seed.values() for s in m})

        header = f"{'method':<12}{'seeds':<28}{'accuracy (mean±SD)':<24}{'macro_f1 (mean±SD)'}\n"
        f.write(header)
        f.write("-" * len(header) + "\n")

        for rule in RULE_LIST:
            metrics = rule_metrics_by_seed.get(rule, {})
            if not metrics:
                f.write(f"{rule:<12}{'(no run in this session)':<28}{'N/A':<24}{'N/A'}\n")
                continue
            accs = [metrics[s]['accuracy'] for s in sorted(metrics)]
            f1s = [metrics[s]['macro_f1'] for s in sorted(metrics)]
            seeds_str = ",".join(str(s) for s in sorted(metrics))
            f.write(f"{rule:<12}{seeds_str:<28}{_mean_std_str(accs):<24}{_mean_std_str(f1s)}\n")

        if rlhgnn:
            seeds_in_common = [s for s in all_seeds if s in rlhgnn]
            seeds_use = seeds_in_common if seeds_in_common else sorted(rlhgnn)
            accs = [rlhgnn[s][0] for s in seeds_use]
            f1s = [rlhgnn[s][1] for s in seeds_use]
            seeds_str = ",".join(str(s) for s in seeds_use)
            f.write(f"{'RLHGNN(PPO)':<12}{seeds_str:<28}{_mean_std_str(accs):<24}{_mean_std_str(f1s)}\n")
        else:
            f.write(f"{'RLHGNN(PPO)':<12}{'(summary txt missing)':<28}{'N/A':<24}{'N/A'}\n")

        f.write("\nPer-seed accuracy delta (rule - RLHGNN):\n")
        if rlhgnn:
            for rule in RULE_LIST:
                metrics = rule_metrics_by_seed.get(rule, {})
                for seed in sorted(metrics):
                    if seed in rlhgnn:
                        d_acc = metrics[seed]['accuracy'] - rlhgnn[seed][0]
                        d_f1 = metrics[seed]['macro_f1'] - rlhgnn[seed][1]
                        f.write(f"  {rule} seed={seed}: d_accuracy={d_acc:+.4f} "
                                f"d_macro_f1={d_f1:+.4f}\n")
        else:
            f.write("  (RLHGNN summary not available — run metrics_final.py first)\n")

    print(f"[Summary] rule-vs-PPO comparison saved: {summary_path}")
    return summary_path


# ====================== 主流程 ======================

def load_prefix_samples_wrapper(dataset, fold):
    # 复用 random_control_main 的读取实现（与 final_policy.py 读取方式一致）
    from random_control_main import load_prefix_samples
    return load_prefix_samples(dataset, fold)


def main():
    parser = argparse.ArgumentParser(description='Experiment 3: PPO vs rule-based selection')

    parser.add_argument("--datasets", type=str, nargs='+', default=DATASET_LIST,
                        help="datasets to run")
    parser.add_argument("--seeds", type=int, nargs='+', default=SEED_LIST,
                        help="random seeds")
    parser.add_argument("--rules", type=str, nargs='+', default=RULE_LIST,
                        choices=RULE_LIST, help="which rules to run")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip (dataset, seed, rule) whose final model already exists")
    parser.add_argument("--rebuild-graphs", action="store_true",
                        help="rebuild rule graph datasets even if they already exist")
    parser.add_argument("--ablation-root", type=str, default="ablation_exp",
                        help="root directory of fixed-structure ablation models (needed by rule3)")
    parser.add_argument("--folds", type=int, default=0, help="fold index")

    parser.add_argument("--hidden-dim", type=int, default=256, help="dim of hidden")
    parser.add_argument("--num-epochs", type=int, default=50, help="number of epoch")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size")
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
    parser.add_argument("--num_layers", type=int, default=3, help="num_layers")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="label smoothing")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--clip-grad-norm", type=float, default=2, help="gradient clipping norm")
    parser.add_argument("--early-stop-patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--num-workers", type=int, default=4, help="number of dataloader workers")
    parser.add_argument("--gpu", type=int, default=0, help="gpu")

    args = parser.parse_args()
    fold = args.folds

    for dataset in args.datasets:
        print(f"\n{'#' * 70}")
        print(f"# Rule Control — dataset: {dataset}")
        print(f"{'#' * 70}")

        features_name, splits = load_prefix_samples_wrapper(dataset, fold)
        print(f"  feature name: {features_name}")

        rule_metrics_by_seed = {rule: {} for rule in args.rules}

        for seed in args.seeds:
            for rule in args.rules:
                set_seed(seed)

                model_path = os.path.join(MODEL_ROOT, rule, dataset, f"seed{seed}",
                                          f'{dataset}_fold{fold}_seed{seed}_model.pkl')
                if args.skip_existing and os.path.exists(model_path):
                    print(f"[Skip] existing model for {dataset} seed={seed} {rule}")
                    continue

                start_total = time.perf_counter()

                # ---- 1) 按规则选图并构建混合图数据集 ----
                graph_root = f"./{GRAPH_ROOT}/{dataset}_{fold}_seed{seed}_{rule}"
                graphs_ready = all(
                    os.path.exists(f"{graph_root}/{split}_graphs")
                    for split in ["train", "val", "test"]
                )
                if args.rebuild_graphs or not graphs_ready:
                    generate_rule_graph_dataset(dataset, fold, seed, rule, features_name,
                                                splits, args, get_device(args.gpu))
                else:
                    print(f"[Skip] existing {rule} graph dataset: {graph_root}")

                # ---- 2) 从头训练 final HGNN 并评估 ----
                metrics = train_final_model(args, dataset, seed, rule, fold=fold)

                write_seed_result(dataset, seed, rule, metrics)
                rule_metrics_by_seed[rule][seed] = metrics

                elapsed_hours = (time.perf_counter() - start_total) / 3600
                print(f"[Time] {dataset} seed={seed} {rule}: {elapsed_hours:.3f} hours")

        # ---- 3) 汇总 ----
        for rule in args.rules:
            metrics = rule_metrics_by_seed[rule]
            if metrics:
                seeds = sorted(metrics)
                write_dataset_summary(dataset, rule, seeds, [metrics[s] for s in seeds])
            else:
                print(f"[Warn] no run recorded for {dataset} {rule} "
                      f"(all seeds skipped by --skip-existing?)")

        write_rule_vs_ppo_summary(dataset, rule_metrics_by_seed)

    print("\n[Done] Rule-based Graph-Structure Selection Control finished.")


if __name__ == '__main__':
    main()
