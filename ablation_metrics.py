import argparse
import os
import pickle
import random
import time

import numpy as np
import torch
from dgl.dataloading import GraphDataLoader
from imblearn.metrics import geometric_mean_score
from sklearn.metrics import classification_report, precision_recall_fscore_support
from utils import macro_ranking_scores
from torch import nn
from tqdm import tqdm

from MyDataset_ablation import MyDataset
from rl_experiment import ABLATION_ROOT, ablation_parser


def get_device(gpu):
    if torch.cuda.is_available() and gpu < torch.cuda.device_count():
        return torch.device(f'cuda:{gpu}')
    else:
        return torch.device('cpu')


def Final_test(args, seed, choice):
    print("start testing...")
    print(f"dataset: {args.dataset}")
    print(f"choice: {choice}")
    print(f"seed: {seed}")
    print(f"batch_size: {args.batch_size}")
    print(f"gpu: {args.gpu}")

    fold = 0

    result_path = f"{ABLATION_ROOT}/result_ablation/{args.dataset}/action_{choice}/seed{seed}"

    if not os.path.exists(result_path):
        os.makedirs(result_path)

    outfile2 = open(result_path + "/" + args.dataset + f"_choice{choice}_seed{seed}.txt", 'a')

    path = f"{ABLATION_ROOT}/{args.dataset}/action_{choice}/seed{seed}"
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

    dataset_test = MyDataset(name=args.dataset + "_" + str(fold), type="test", choice=choice)

    test_loader = GraphDataLoader(dataset_test, batch_size=args.batch_size, shuffle=False)

    device = get_device(args.gpu)

    model_path = path + '/' + str(args.dataset) + f'_fold{fold}_seed{seed}' + '_model.pkl'

    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)

    model.eval()
    loss_func = nn.CrossEntropyLoss()

    total_loss = 0
    total_accuracy = 0
    total_step = 0
    Y_labels = []
    Y_preds = []
    scores = []

    with torch.no_grad():

        for batch in test_loader:
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            logits = model(Positive_graph)
            scores.append(logits.softmax(dim=1).cpu())

            loss = loss_func(logits, labels)

            total_loss += loss.item()
            total_accuracy += (logits.argmax(1) == labels).sum().item()

            y_pred = logits.argmax(1)

            Y_labels.append(labels)
            Y_preds.append(y_pred)

    Y_test_int = torch.cat(Y_labels, 0).to('cpu')

    preds_a = torch.cat(Y_preds, 0).to('cpu')

    accuracy = total_accuracy / len(dataset_test)
    precision, recall, fscore, _ = precision_recall_fscore_support(Y_test_int, preds_a, average='macro',
                                                                   pos_label=None)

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

    outfile2.write(result_summary)
    outfile2.write('\n')
    outfile2.write(report)
    outfile2.write('\n')
    outfile2.flush()
    outfile2.close()

    return {
        "accuracy": accuracy,
        "macro_f1": fscore,
        "auc_macro": auc_score_macro,
        "prauc_macro": prauc_score_macro,
        "ap_macro": ap_macro,
        "g_mean": g_mean,
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    seed_list = [133, 188, 456, 789, 1666]
    # seed_list = [789, 1666]

    list_eventlog = [
        'bpi13_closed_problems',
        'bpi13_problems',
        # 'OTC',
        # 'bpi13_incidents',
        # 'bpi12w_complete',
        'p2p',
        # 'bpi12_all_complete',
        # 'BPI2020_Prepaid',
        # 'Sepsis_Cases',
        # 'BPI2020_International_Declarations',
    ]
    action_list = [0, 1, 2, 3]

    selection, evaluation_options = ablation_parser(
        datasets=list_eventlog, seeds=seed_list, actions=action_list
    ).parse_known_args()
    seed_list = selection.seeds

    for eventlog in tqdm(selection.datasets):
        for choice in selection.actions:
            accuracies = []
            macro_f1s = []

            for seed in seed_list:
                print(f"-------------seed:{seed}------{eventlog}------action:{choice}------")
                set_seed(seed)
                start_total = time.perf_counter()

                parser = argparse.ArgumentParser(description='BPIC')

                parser.add_argument("-d", "--dataset", type=str, default=eventlog, help="dataset to use")

                parser.add_argument("--batch-size", "--batch_size", type=int, default=1024, help="batch_size")

                parser.add_argument("--gpu", type=int, default=0, help="gpu")

                args = parser.parse_args(evaluation_options)

                metrics = Final_test(args, seed, choice)
                accuracies.append(metrics["accuracy"])
                macro_f1s.append(metrics["macro_f1"])

                end_total = time.perf_counter()
                print(f"action {choice} seed {seed} finished in {end_total - start_total:.2f}s")

            summary_dir = os.path.join(ABLATION_ROOT, "result_ablation", eventlog, f"action_{choice}")
            os.makedirs(summary_dir, exist_ok=True)
            summary_path = os.path.join(summary_dir, f"{eventlog}_action_{choice}_summary.txt")

            with open(summary_path, 'w') as summary_file:
                summary_file.write(f"Dataset: {eventlog}\n")
                summary_file.write(f"Action: {choice}\n")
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
            print(f"Action {choice} accuracy mean/std: {acc_mean:.4f} / {acc_std:.4f}")
            print(f"Action {choice} macro-F1 mean/std: {f1_mean:.4f} / {f1_std:.4f}")
