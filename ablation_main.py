"""每个固定图独立初始化 HGNN，在完整训练集上从零训练。"""
import time

from MyDataset_ablation import MyDataset
from final_main import add_training_arguments, fit_hgnn, set_seed, training_device
from model.model import HeteroSAGE
from rl_experiment import ABLATION_ROOT, ablation_parser, add_hgnn_arguments, data_signature


def train_val(args, seed, choice):
    fold = 0
    signature = data_signature(args.dataset, fold)
    name = f"{args.dataset}_{fold}"
    dataset_train = MyDataset(name=name, type="train", choice=choice)
    dataset_val = MyDataset(name=name, type="val", choice=choice)
    device = training_device(args.gpu)

    # 在创建网络前重新设种子，同一 seed 下四张图的初始参数完全一致。
    set_seed(seed)
    model = HeteroSAGE(
        hidden_dim=args.hidden_dim, dropout=args.dropout, dataname=args.dataset,
        fold=fold, num_layers=args.num_layers,
    )
    model.fixed_action = choice
    print(f"[从零训练] hidden_dim={args.hidden_dim} dropout={args.dropout} layers={args.num_layers} "
          f"lr={args.lr} batch={args.batch_size} epochs={args.num_epochs}", flush=True)
    path = ABLATION_ROOT / args.dataset / f"action_{choice}" / f"seed{seed}"
    fit_hgnn(args, seed, model, dataset_train, dataset_val, device, path, signature)


if __name__ == "__main__":
    parser = ablation_parser()
    add_hgnn_arguments(parser, final_model=True)
    add_training_arguments(parser)
    args = parser.parse_args()
    if args.num_epochs < 1 or args.lr <= 0:
        parser.error("num-epochs and lr must be positive")

    for eventlog in args.datasets:
        args.dataset = eventlog
        for seed in args.seeds:
            for choice in args.actions:
                start = time.perf_counter()
                print(f"[固定图] {eventlog} | seed={seed} | action={choice}", flush=True)
                train_val(args, seed, choice)
                print(f"[固定图] 完成，耗时 {time.perf_counter() - start:.1f}s", flush=True)
