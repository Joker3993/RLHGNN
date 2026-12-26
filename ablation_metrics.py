"""在独立测试集评估从零训练的固定图 HGNN。"""
import time

import numpy as np
import torch
from tqdm import tqdm

from metrics_final import EVAL_BATCH_SIZE, evaluate_hgnn, get_device, set_seed
from MyDataset_ablation import MyDataset
from rl_experiment import ABLATION_ROOT, ablation_parser, data_signature


def Final_test(args, seed, choice):
    fold = 0
    root = ABLATION_ROOT
    run = root / args.dataset / f"action_{choice}" / f"seed{seed}"
    device = get_device(args.gpu)
    model_path = run / f"{args.dataset}_fold{fold}_seed{seed}_model.pkl"
    model = torch.load(model_path, map_location=device, weights_only=False)
    if getattr(model, "fixed_action", None) != choice:
        raise ValueError(f"模型与固定图动作不匹配：{model_path}")
    if model.data_signature != data_signature(args.dataset, fold):
        raise ValueError("固定图权重与当前数据切分不一致")

    dataset_test = MyDataset(name=f"{args.dataset}_{fold}", type="test", choice=choice)
    result_path = root / "result_ablation" / args.dataset / f"action_{choice}" / f"seed{seed}"
    result_path.mkdir(parents=True, exist_ok=True)
    outfile = result_path / f"{args.dataset}_choice{choice}_seed{seed}.txt"
    return evaluate_hgnn(model, dataset_test, device, args.batch_size, outfile)


if __name__ == "__main__":
    parser = ablation_parser()
    parser.add_argument("--batch-size", "--batch_size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    seed_list = args.seeds
    for eventlog in tqdm(args.datasets):
        args.dataset = eventlog
        for choice in args.actions:
            accuracies = []
            macro_f1s = []
            for seed in seed_list:
                print(f"-------------seed:{seed}------{eventlog}------action:{choice}------")
                set_seed(seed)
                start_total = time.perf_counter()
                metrics = Final_test(args, seed, choice)
                accuracies.append(metrics["accuracy"])
                macro_f1s.append(metrics["macro_f1"])

                end_total = time.perf_counter()
                print(f"action {choice} seed {seed} finished in {end_total - start_total:.2f}s")

            summary_dir = ABLATION_ROOT / "result_ablation" / eventlog / f"action_{choice}"
            summary_path = summary_dir / f"{eventlog}_action_{choice}_summary.txt"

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


