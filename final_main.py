from rl_experiment import (
    FINETUNE_VERSIONS, SCRATCH_VERSIONS, V6_REUSE_VERSIONS, add_hgnn_arguments, check_graph_signature,
    experiment_args, file_digest, final_graph_name, namespace, pretrain_path,
)
from utils import progress
from pathlib import Path
import json

import argparse
import copy
import os
import random
import time

import numpy as np
import torch

from dgl.dataloading import GraphDataLoader
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR

import warnings
from torch.amp import autocast
from torch.cuda.amp import GradScaler

from MyDataset_final import MyDataset
from model.model import HeteroSAGE

warnings.filterwarnings("ignore", category=UserWarning)


def get_device(gpu):
    if torch.cuda.is_available() and gpu < torch.cuda.device_count():
        return torch.device(f'cuda:{gpu}')
    else:
        return torch.device('cpu')


def train(model, train_loader, loss_func, optimizer, device, data_length, scaler=None, clip_grad_norm=2.0):
    model.train()

    total_loss = 0

    total_accuracy = 0
    total_step = 0

    for batch in progress(train_loader, "最终 HGNN 训练 | 批次"):
        batch = [item.to(device) for item in batch]

        Positive_graph, labels = batch

        if scaler is not None:
            with autocast('cuda'):
                logits = model(Positive_graph)
                loss = loss_func(logits, labels)
        else:
            logits = model(Positive_graph)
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

        total_loss += loss.detach()
        total_accuracy += (logits.argmax(1) == labels).sum()
        total_step += 1

    return (total_loss / total_step).item(), (total_accuracy / data_length).item()


def validate(model, loss_func, val_loader, device, data_length):
    model.eval()

    total_loss = 0
    total_accuracy = 0
    total_test_step = 0
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for batch in progress(val_loader, "最终 HGNN 验证 | 批次"):
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            if device.type == 'cuda':
                with autocast('cuda'):
                    logits = model(Positive_graph)
                    loss = loss_func(logits, labels)
            else:
                logits = model(Positive_graph)
                loss = loss_func(logits, labels)

            total_loss += loss.detach()
            total_accuracy += (logits.argmax(1) == labels).sum()
            total_test_step += 1

            all_labels.append(labels)
            all_preds.append(logits.argmax(1))

    y_true = torch.cat(all_labels, 0).to('cpu')
    y_pred = torch.cat(all_preds, 0).to('cpu')
    _, _, val_f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', pos_label=None)

    return (total_loss / total_test_step).item(), (total_accuracy / data_length).item(), val_f1


def test(model, loss_func, val_loader, device, data_length):
    model.eval()

    total_loss = 0
    total_accuracy = 0

    total_step = 0
    all_preds = []
    all_labels = []

    with torch.inference_mode():
        for batch in val_loader:
            batch = [item.to(device) for item in batch]

            Positive_graph, labels = batch

            if device.type == 'cuda':
                with autocast('cuda'):
                    logits = model(Positive_graph)
                    loss = loss_func(logits, labels)
            else:
                logits = model(Positive_graph)
                loss = loss_func(logits, labels)

            total_loss += loss.detach()
            total_accuracy += (logits.argmax(1) == labels).sum()

            total_step += 1

            y_pred = logits.argmax(1)
            all_labels.append(labels)
            all_preds.append(y_pred)

    average_loss = (total_loss / total_step).item()
    average_accuracy = (total_accuracy / data_length).item()

    Y_test_int = torch.cat(all_labels, 0).to('cpu')

    preds_a = torch.cat(all_preds, 0).to('cpu')

    precision, recall, fscore, _ = precision_recall_fscore_support(Y_test_int, preds_a, average='macro',
                                                                   pos_label=None)

    print(f"precision:{precision:.3f} recall:{recall:.3f} F1-score: {fscore:.3f}")

    return average_loss, average_accuracy


def add_training_arguments(parser, *, default_lr=1e-4):
    """新一轮固定图消融与 V6–V9 共用训练默认值。"""
    parser.add_argument("--num-epochs", type=int, default=50, help="number of epoch")

    parser.add_argument("--lr", type=float, default=default_lr,
                        help="learning rate")

    parser.add_argument("--batch-size", type=int, default=64, help="batch size")

    parser.add_argument("--label-smoothing", type=float, default=0.1, help="label smoothing")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--clip-grad-norm", type=float, default=2, help="gradient clipping norm")
    parser.add_argument("--early-stop-patience", type=int, default=10, help="early stopping patience")
    parser.add_argument("--num-workers", type=int, default=4, help="number of dataloader workers")
    parser.add_argument("--gpu", type=int, default=0, help="gpu")


def training_device(gpu):
    device = get_device(gpu)

    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def train_val(args, seed):
    print("start training...")
    print("Training with the following arguments:")
    print(f"dataset: {args.dataset}")
    print(f"num_epochs: {args.num_epochs}")
    print(f"lr: {args.lr}")
    print(f"batch_size: {args.batch_size}")
    print(f"label_smoothing: {args.label_smoothing}")
    print(f"weight_decay: {args.weight_decay}")
    print(f"clip_grad_norm: {args.clip_grad_norm}")
    print(f"gpu: {args.gpu}")

    fold = 0
    version = getattr(args, "version", None)
    dataset_name = final_graph_name(args.dataset, fold, seed, version)

    print(
        f"--------------------------------------第{fold}折开始 -------------------------------------------")

    signature = check_graph_signature(args.dataset, dataset_name)
    dataset_train = MyDataset(name=dataset_name, type="train")
    dataset_val = MyDataset(name=dataset_name, type="val")
    finetune = version in FINETUNE_VERSIONS
    dataset_test = None
    if not finetune and version not in SCRATCH_VERSIONS:
        dataset_test = MyDataset(name=dataset_name, type="test")

    device = training_device(args.gpu)

    if finetune:
        # 恢复 PPO 计算奖励时使用的同一份共享模型，重新启用全部参数的梯度。
        metadata = json.loads((Path("graph_data") / dataset_name / "routing.json").read_text(encoding="utf8"))
        source_version = metadata.get("pretrain_version", args.version)
        if source_version != args.version and not (args.version in V6_REUSE_VERSIONS and source_version == "v6"):
            raise ValueError("选图记录中的预训练版本不匹配。")
        checkpoint = pretrain_path(args.dataset, seed, "shared", fold, source_version)
        if file_digest(checkpoint) != metadata["pretrain_digest"]:
            raise ValueError("预训练权重已变化，请用当前权重重新运行 env_train.py。")
        model = torch.load(checkpoint, map_location=device, weights_only=False)
        if getattr(model, "data_signature", None) != signature:
            raise ValueError("共享 HGNN 与微调数据不匹配。")
        model.requires_grad_(True)
        model.policy_digest = metadata["policy_digest"]
        print(f"[{args.version.upper()} 微调] 继承 {checkpoint} | A+B={len(dataset_train)} | C={len(dataset_val)}", flush=True)
    else:
        model = HeteroSAGE(
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            dataname=args.dataset,
            fold=fold,
            num_layers=args.num_layers
        )
        if version in SCRATCH_VERSIONS:
            routing = Path("graph_data") / dataset_name / "routing.json"
            model.policy_digest = json.loads(routing.read_text(encoding="utf8"))["policy_digest"]
            print(f"[{version.upper()}] 复用 {dataset_name} 的选图，从零训练 HGNN | A+B={len(dataset_train)} | C={len(dataset_val)}", flush=True)
    print(f"hidden_dim: {model.hidden_dim}, dropout: {model.dropout.p}, num_layers: {model.num_layers}")

    path = Path("final_train") / namespace(getattr(args, "version", None)) / args.dataset / f"seed{seed}"
    fit_hgnn(args, seed, model, dataset_train, dataset_val, device, path, signature, dataset_test=dataset_test)


def fit_hgnn(args, seed, model, dataset_train, dataset_val, device, path, signature, *, dataset_test=None):
    """沿用同一训练器。V6–V12 仅用验证集选优，测试留给独立评估脚本。"""
    fold = 0
    separate_test = dataset_test is None
    fixed_action = getattr(model, "fixed_action", None)
    if separate_test:
        if fixed_action is not None:
            stage_name = f"固定图 {fixed_action} 从零训练"
        elif args.version in SCRATCH_VERSIONS:
            stage_name = f"{args.version.upper()} 从零训练"
        else:
            stage_name = f"{args.version.upper()} 微调"
    num_workers = 0 if os.name == 'nt' else min(args.num_workers, os.cpu_count() or 1)
    loader_kwargs = dict(num_workers=num_workers, pin_memory=device.type == 'cuda')
    if num_workers > 0:
        loader_kwargs.update(prefetch_factor=3)
    train_loader = GraphDataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = GraphDataLoader(dataset_val, batch_size=args.batch_size, **loader_kwargs)
    if not separate_test:
        test_loader = GraphDataLoader(dataset_test, batch_size=args.batch_size, **loader_kwargs)

    model.to(device)

    loss_func = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = torch.optim.NAdam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay
    )

    # AMP: GradScaler for mixed precision training
    scaler = GradScaler() if device.type == 'cuda' else None
    if scaler is not None:
        print("AMP (Automatic Mixed Precision) is enabled.")

    # 学习率调度：预热 + 余弦退火（无重启，最终收敛更平稳）
    warmup_epochs = min(5, max(1, args.num_epochs - 1))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs),
            CosineAnnealingLR(optimizer, T_max=max(1, args.num_epochs - warmup_epochs), eta_min=1e-6)
        ],
        milestones=[warmup_epochs]
    )

    patience = args.early_stop_patience

    no_improvement_count = 0
    best_epoch = 0
    best_state = None
    best_val_score = float('-inf')
    best_val_loss = float('inf')
    if separate_test:
        _, initial_acc, initial_f1 = validate(model, loss_func, val_loader, device, len(dataset_val))
        print(f"[{stage_name}前] Val Acc={initial_acc:.4f}, Macro-F1={initial_f1:.4f}", flush=True)

    for epoch in range(args.num_epochs):
        print(f"------第{epoch + 1}轮训练开始-----")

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

        # 仅在实际更新过的轮次中选优。准确率相同时优先选择验证损失更低的轮次。
        if separate_test:
            improved = (val_score, -val_loss) > (best_val_score, -best_val_loss)
        else:
            improved = round(val_score, 4) >= round(best_val_score, 4)
        if improved:
            best_val_loss = val_loss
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

    path.mkdir(parents=True, exist_ok=True)
    model_path = path / f"{args.dataset}_fold{fold}_seed{seed}_model.pkl"

    # 加载最优权重后以完整模型形式保存（保持与下游 torch.load 兼容）
    model.load_state_dict(best_state)
    model.data_signature = signature
    torch.save(model, model_path)

    check_model = torch.load(model_path, map_location=device, weights_only=False)
    val_loss, val_accuracy, val_f1 = validate(check_model, loss_func, val_loader, device, len(dataset_val))
    print('-' * 89)
    print(f'Best_Epoch [{best_epoch:d}/{args.num_epochs}].In best model: Validation Loss: {val_loss:.3f}')
    print(
        f'Best_Epoch [{best_epoch:d}/{args.num_epochs}].In best model: Validation Acc: {val_accuracy:.3f}, '
        f'Validation F1: {val_f1:.3f}, Validation Score: {val_accuracy:.3f}')

    print('-' * 89)
    if separate_test:
        summary = {"dataset": args.dataset, "seed": seed, "train_samples": len(dataset_train),
                   "val_samples": len(dataset_val), "best_epoch": best_epoch,
                   "before": {"accuracy": initial_acc, "macro_f1": float(initial_f1)},
                   "after": {"accuracy": val_accuracy, "macro_f1": float(val_f1)}}
        summary["training"] = {key: getattr(args, key) for key in (
            "lr", "batch_size", "num_epochs", "label_smoothing", "weight_decay",
            "clip_grad_norm", "early_stop_patience")}
        summary["network"] = {"hidden_dim": model.hidden_dim, "num_layers": model.num_layers,
                              "dropout": model.dropout.p}
        if fixed_action is not None:
            summary.update(fixed_action=fixed_action, initialization="scratch")
        elif args.version in SCRATCH_VERSIONS:
            summary.update(initialization="scratch", graph_version="v9", policy_digest=model.policy_digest)
        summary_file = "training.json" if "initialization" in summary else "finetune.json"
        (path / summary_file).write_text(json.dumps(summary, indent=2), encoding="utf8")
        evaluation = "metrics_final.py" if fixed_action is None else "ablation_metrics.py"
        print(f"[{stage_name}后] Val Acc={val_accuracy:.4f}, Macro-F1={val_f1:.4f}, "
              f"准确率变化={val_accuracy - initial_acc:+.4f}，测试留给 {evaluation}")
        return
    test_loss, test_accuracy = test(check_model, loss_func, test_loader, device, len(dataset_test))
    print(f'Best_Epoch [{best_epoch:d}/{args.num_epochs}].In best model: Test Loss: {test_loss:.3f}')
    print(
        f'Best_Epoch [{best_epoch:d}/{args.num_epochs}].In best model: Test average Accuracy:{test_accuracy:.3f}')

    print('-' * 89)
    print('Training finished.')


def method_name(start_time, end_time, fold, seed):
    total_training_time_seconds = end_time - start_time

    total_training_time_hours = total_training_time_seconds / 3600

    time_file_path = f'train_time/{namespace(ARGS.version)}{eventlog}/third_training_time_{fold}_seed{seed}.txt'
    os.makedirs(f'train_time/{namespace(ARGS.version)}{eventlog}', exist_ok=True)

    with open(time_file_path, 'w') as time_file:
        time_file.write(f"training time: {total_training_time_hours:.3f} hours\n")

    print("-" * 90)
    print("\n")

    print(f"{fold} fold---Total training time: {total_training_time_hours:.3f} hours")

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

    ARGS, training_options = experiment_args(
        datasets=list_eventlog, seeds=seed_list, version=version, allow_training_options=True, final_stage=True
    )
    if ARGS.version == "v5":
        print("V5 使用 PPO 评估时冻结的共享 HGNN，跳过最终重训。")
        raise SystemExit(0)

    for eventlog in ARGS.datasets:
        for seed in ARGS.seeds:
            set_seed(seed)
            print(f"seed:  {seed}--------------开始-记录时间------------")

            start_total = time.perf_counter()

            parser = argparse.ArgumentParser(description='BPIC')

            parser.add_argument("-d", "--dataset", type=str, default=eventlog, help="dataset to use")

            if ARGS.version in FINETUNE_VERSIONS:
                add_training_arguments(parser)
            else:
                add_hgnn_arguments(parser, final_model=True)
                add_training_arguments(parser, default_lr=1e-3)
                if ARGS.version == "v11":
                    parser.set_defaults(hidden_dim=128, num_layers=2, dropout=0.2, lr=5e-4)
            args = parser.parse_args(training_options)
            if args.num_epochs < 1 or args.lr <= 0:
                parser.error("num-epochs and lr must be positive")
            args.version = ARGS.version

            train_val(args, seed)

            end_total = time.perf_counter()
            method_name(start_total, end_total,0, seed)
            print(f"--------------结束-记录时间------------")
