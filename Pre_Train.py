import argparse
import copy
import os

import torch
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from dgl.dataloading import GraphDataLoader
from torch import nn, optim

import warnings

from sklearn.metrics import precision_recall_fscore_support
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR

from MyDataset import MyDataset
from utils import progress
from rl_experiment import FULL_TRAIN_VERSIONS, add_hgnn_arguments, data_signature, pretrain_path

from model.model import HeteroSAGE

warnings.filterwarnings("ignore", category=UserWarning)


class Tran:
    def __init__(self, eventlog, choice, seed, version=None):
        self._version = version
        self._evenlog = eventlog
        self._fold = 0
        self._choice = choice
        self._seed = seed

    def get_device(self, gpu):

        if torch.cuda.is_available() and gpu < torch.cuda.device_count():
            return torch.device(f'cuda:{gpu}')
        else:
            return torch.device('cpu')

    def train(self, model, train_loader, loss_func, optimizer, device, data_length, scaler=None, clip_grad_norm=1.0):

        model.train()

        total_loss = 0

        total_accuracy = 0
        total_step = 0

        for batch in progress(train_loader, "HGNN 训练 | 批次"):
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

    def validate(self, model, loss_func, val_loader, device, data_length):

        model.eval()

        total_loss = 0
        total_accuracy = 0
        total_test_step = 0

        with torch.inference_mode():
            for batch in progress(val_loader, "HGNN 验证 | 批次"):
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

        return (total_loss / total_test_step).item(), (total_accuracy / data_length).item()

    def test(self, model, loss_func, val_loader, device, data_length):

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

    def train_val(self, args):
        print(f"[HGNN 预训练] {args.dataset} | seed={self._seed} | 方案 {self._choice}", flush=True)
        print("Training with the following arguments:")
        print(f"dataset: {args.dataset}")
        print(f"hidden_dim: {args.hidden_dim}")
        print(f"num_epochs: {args.num_epochs}")
        print(f"lr: {args.lr}")
        print(f"batch_size: {args.batch_size}")
        print(f"dropout: {args.dropout}")
        print(f"num_layers: {args.num_layers}")
        print(f"label_smoothing: {args.label_smoothing}")
        print(f"weight_decay: {args.weight_decay}")
        print(f"clip_grad_norm: {args.clip_grad_norm}")

        print(f"gpu: {args.gpu}")

        fold = 0

        self._fold = fold

        print(
            f"--------------------------------------第{self._fold}折开始 ， 方案 : {self._choice}-------------------------------------------")

        signature = data_signature(args.dataset)
        full_train = self._version in FULL_TRAIN_VERSIONS

        def load_split(split):
            print(f"[HGNN] 正在加载 {split} 图数据", flush=True)
            name = f"{args.dataset}_{fold}"
            if self._choice == "shared":
                # 每个前缀的四张图各出现一次，训练时统一打乱，验证时均衡评估。
                return torch.utils.data.ConcatDataset([
                    MyDataset(name=name, type=split, choice=choice, full_train=full_train)
                    for choice in range(4)
                ])
            return MyDataset(name=name, type=split, choice=self._choice)

        dataset_train = load_split("train")
        dataset_val = load_split("val")
        if full_train:
            print(f"[V12 共享预训练] A+B={len(dataset_train) // 4} 个前缀 × 4 张图，"
                  f"C={len(dataset_val) // 4} 个前缀 × 4 张图", flush=True)
        device = self.get_device(args.gpu)

        if device.type == 'cuda':
            torch.set_float32_matmul_precision('high')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        model = HeteroSAGE(
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            dataname=self._evenlog,
            fold=self._fold,
            num_layers=args.num_layers
        )

        num_workers = 0 if os.name == 'nt' else min(args.num_workers, os.cpu_count() or 1)
        loader_kwargs = dict(num_workers=num_workers, pin_memory=device.type == 'cuda')
        if num_workers > 0:
            loader_kwargs.update(prefetch_factor=3)
        train_loader = GraphDataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
        val_loader = GraphDataLoader(dataset_val, batch_size=args.batch_size, **loader_kwargs)

        model.to(device)

        loss_func = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        scaler = GradScaler() if device.type == 'cuda' else None
        if scaler is not None:
            print("AMP (Automatic Mixed Precision) is enabled.")

        optimizer = optim.NAdam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay
        )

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
        best_model = None
        best_val_acc = 0

        for epoch in range(args.num_epochs):
            print(f"[HGNN] {args.dataset} | seed={self._seed} | 第 {epoch + 1}/{args.num_epochs} 轮", flush=True)

            train_loss, train_accuracy = self.train(model, train_loader, loss_func, optimizer, device,
                                                    len(dataset_train), scaler,
                                                    clip_grad_norm=args.clip_grad_norm)
            val_loss, val_accuracy = self.validate(model, loss_func, val_loader, device, len(dataset_val))
            current_lr = scheduler.get_last_lr()[0]
            print(
                f'Epoch [{epoch + 1}/{args.num_epochs}], '
                f'Train Loss: {train_loss:.3f},'
                f'Train Acc: {train_accuracy:.3f},'
                f' Val Loss: {val_loss:.3f},'
                f' Val Acc: {val_accuracy:.3f},'
                f' LR: {current_lr:.6f}')

            if val_accuracy >= best_val_acc:
                best_val_acc = val_accuracy
                best_epoch = epoch + 1
                no_improvement_count = 0
                best_model = copy.deepcopy(model)
            else:
                no_improvement_count += 1
                if no_improvement_count >= patience:
                    print("Early stopping: Validation accuracy has not improved for {} epochs.".format(patience))
                    break

            scheduler.step()

        model_path = pretrain_path(args.dataset, self._seed, self._choice, version=self._version)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        best_model.data_signature = signature
        if full_train:
            best_model.pretrain_prefixes = len(dataset_train) // 4
        torch.save(best_model, model_path)
        print(f"Best epoch {best_epoch}, validation accuracy {best_val_acc:.4f}")

    def tran_main(self, argv=None):

        parser = argparse.ArgumentParser(description='BPIC')

        parser.add_argument("-d", "--dataset", type=str, default=self._evenlog, help="dataset to use")

        add_hgnn_arguments(parser, final_model=self._choice == "shared")

        parser.add_argument("--num-epochs", type=int, default=50, help="number of epoch")

        parser.add_argument("--lr", type=float, default=0.001, help="learning rate")

        parser.add_argument("--batch-size", type=int, default=64, help="batch size")

        parser.add_argument("--label-smoothing", type=float, default=0.01, help="label smoothing")
        parser.add_argument("--weight-decay", type=float, default=1e-5, help="weight decay")
        parser.add_argument("--clip-grad-norm", type=float, default=1, help="gradient clipping norm")
        parser.add_argument("--early-stop-patience", type=int, default=10, help="early stopping patience")
        parser.add_argument("--num-workers", type=int, default=4, help="number of dataloader workers")

        parser.add_argument("--gpu", type=int, default=0, help="gpu")

        args = parser.parse_args(argv)

        self.train_val(args)
