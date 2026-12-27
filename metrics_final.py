from rl_experiment import (
    FINETUNE_VERSIONS, SCRATCH_VERSIONS, check_graph_signature, experiment_args, final_graph_name, namespace,
)

import argparse
import json
from pathlib import Path
import os
import random
import time

import numpy as np
import torch
from dgl.dataloading import GraphDataLoader
from imblearn.metrics import geometric_mean_score
from sklearn.metrics import classification_report, precision_recall_fscore_support
from utils import macro_ranking_scores
from tqdm import tqdm

from MyDataset_final import MyDataset


EVAL_BATCH_SIZE = 1024


def get_device(gpu):
    if torch.cuda.is_available() and gpu < torch.cuda.device_count():
        return torch.device(f'cuda:{gpu}')
    else:
        return torch.device('cpu')


def Final_test(args, seed):
    print("start testing...")
    print(f"dataset: {args.dataset}")
    print(f"seed: {seed}")
    print(f"batch_size: {args.batch_size}")
    print(f"gpu: {args.gpu}")

    fold = 0

    prefix = namespace(getattr(args, "version", None))
    result_path = f"result_final_train/{prefix}{args.dataset}/seed{seed}"

    if not os.path.exists(result_path):
        os.makedirs(result_path)

    result_file = os.path.join(result_path, f"{args.dataset}_seed{seed}.txt")

    path = f"final_train/{prefix}{args.dataset}/seed{seed}"
    graph_name = final_graph_name(args.dataset, fold, seed, getattr(args, "version", None))
    signature = check_graph_signature(args.dataset, graph_name)
    device = get_device(args.gpu)
    model_path = path + '/' + str(args.dataset) + f'_fold{fold}_seed{seed}' + '_model.pkl'

    model = torch.load(model_path, map_location=device, weights_only=False)
    if getattr(model, "data_signature", None) != signature:
        raise ValueError("最终权重与图数据的训练切分不一致")
    if getattr(args, "version", None) in SCRATCH_VERSIONS:
        # 直接读取已评估过的 V9 测试图，避免重新选图或改写 V9 文件。
        root = Path("graph_data") / graph_name
        routing = json.loads((root / "routing.json").read_text(encoding="utf8"))
        if model.policy_digest != routing["policy_digest"]:
            raise ValueError(f"V9 选图策略已变化，请使用训练 {args.version.upper()} 时对应的同一批选图数据。")
        if not (root / "test_graphs").is_file():
            raise FileNotFoundError(f"缺少 V9 测试图，请恢复对应的 {root / 'test_graphs'}")
    elif getattr(args, "version", None) in FINETUNE_VERSIONS:
        from final_policy import final_policy
        # 使用与 A+B、C 完全相同的 PPO 权重，首次对独立测试集做选图。
        final_policy(args.dataset, fold, output_suffix=f"seed{seed}", version=args.version).main(
            expected_policy_digest=model.policy_digest)
    dataset_test = MyDataset(name=graph_name, type="test")
    return evaluate_hgnn(model, dataset_test, device, args.batch_size, result_file)


def evaluate_hgnn(model, dataset_test, device, batch_size, result_file):
    """固定图与动态选图使用相同的测试批次、指标和结果格式。"""
    test_loader = GraphDataLoader(
        dataset_test, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == 'cuda',
    )
    model.to(device)

    model.eval()

    total_correct = 0
    Y_labels = []
    Y_preds = []
    scores = []

    with torch.inference_mode():

        for batch in test_loader:
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            logits = model(Positive_graph)
            scores.append(logits.softmax(dim=1).cpu())

            total_correct += (logits.argmax(1) == labels).sum()

            Y_labels.append(labels)
            Y_preds.append(logits.argmax(1))

    Y_test_int = torch.cat(Y_labels, 0).to('cpu')

    preds_a = torch.cat(Y_preds, 0).to('cpu')

    accuracy = (total_correct / len(dataset_test)).item()
    _, _, fscore, _ = precision_recall_fscore_support(
        Y_test_int, preds_a, average='macro', zero_division=0)

    auc_score_macro, prauc_score_macro, ap_macro = macro_ranking_scores(
        Y_test_int, torch.cat(scores))

    g_mean = geometric_mean_score(Y_test_int, preds_a, average="macro")

    result_summary = (
        f"Result -> accuracy={accuracy:.4f} macro_f1={fscore:.4f} "
        f"AUC={auc_score_macro:.4f} PRAUC={prauc_score_macro:.4f} AP={ap_macro:.4f} Gmean={g_mean:.4f}"
    )
    print(result_summary)
    report = classification_report(Y_test_int, preds_a, digits=3, zero_division=0)
    print(report)

    with open(result_file, "w", encoding="utf8") as output:
        print(result_summary, file=output)
        output.write(report)

    return {
        "accuracy": accuracy,
        "macro_f1": fscore,
        "auc_macro": auc_score_macro,
        "prauc_macro": prauc_score_macro,
        "ap_macro": ap_macro,
        "g_mean": g_mean,
    }


def method_name(start_time, end_time, fold, seed):
    total_training_time_seconds = end_time - start_time

    time_file_path = f'pred_time/{namespace(ARGS.version)}{eventlog}/predict_time_{fold}_seed{seed}.txt'
    os.makedirs(f'pred_time/{namespace(ARGS.version)}{eventlog}', exist_ok=True)

    with open(time_file_path, 'w') as time_file:
        time_file.write(f"predict_time: {total_training_time_seconds:.3f} s\n")

    print("-" * 90)
    print("\n")

    print(f"{fold} fold---Total predict_time: {total_training_time_seconds:.3f} s")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    # seed_list = [133, 188, 456, 789, 1666]
    seed_list = [133, 188, 456]

    list_eventlog = [
        # 'bpi13_closed_problems',
        # 'bpi13_problems',
        # 'OTC',
        # 'bpi13_incidents',
        # 'bpi12w_complete',
        # 'p2p',
        # 'bpi12_all_complete',
        # 'BPI2020_Prepaid',
        'Sepsis_Cases',
        # 'BPI2020_International_Declarations',
    ]
    version = 'v12'

    ARGS = experiment_args(datasets=list_eventlog, seeds=seed_list, version=version, final_stage=True)
    seed_list = ARGS.seeds

    fold=0
    for eventlog in tqdm(ARGS.datasets):
        accuracies = []
        macro_f1s = []

        for seed in seed_list:
            set_seed(seed)
            start_total = time.perf_counter()

            parser = argparse.ArgumentParser(description='BPIC')

            parser.add_argument("-d", "--dataset", type=str, default=eventlog, help="dataset to use")

            parser.add_argument("--batch_size", type=int, default=EVAL_BATCH_SIZE, help="batch_size")

            parser.add_argument("--gpu", type=int, default=0, help="gpu")

            args = parser.parse_args([])
            args.version = ARGS.version

            metrics = Final_test(args, seed)
            accuracies.append(metrics["accuracy"])
            macro_f1s.append(metrics["macro_f1"])

            end_total = time.perf_counter()
            method_name(start_total, end_total, fold, seed)

        summary_dir = os.path.join("result_final_train", namespace(ARGS.version), eventlog)
        os.makedirs(summary_dir, exist_ok=True)
        summary_path = os.path.join(summary_dir, f"{eventlog}_summary.txt")

        with open(summary_path, 'w') as summary_file:
            summary_file.write(f"Dataset: {eventlog}\n")
            for seed, (acc, f1) in zip(seed_list, zip(accuracies, macro_f1s)):
                summary_file.write(f"seed={seed} accuracy={acc:.4f} macro_f1={f1:.4f}\n")

            acc_mean = float(np.mean(accuracies))
            acc_std = float(np.std(accuracies, ddof=int(len(seed_list) > 1)))
            f1_mean = float(np.mean(macro_f1s))
            f1_std = float(np.std(macro_f1s, ddof=int(len(seed_list) > 1)))

            summary_file.write(f"accuracy_mean={acc_mean:.4f}\n")
            summary_file.write(f"accuracy_std={acc_std:.4f}\n")
            summary_file.write(f"macro_f1_mean={f1_mean:.4f}\n")
            summary_file.write(f"macro_f1_std={f1_std:.4f}\n")

        print(f"Summary saved to: {summary_path}")
        print(f"Accuracy mean/std: {acc_mean:.4f} / {acc_std:.4f}")
        print(f"Macro-F1 mean/std: {f1_mean:.4f} / {f1_std:.4f}")
