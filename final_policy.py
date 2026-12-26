import json
import os
from pathlib import Path
import pickle
import numpy as np
from stable_baselines3 import PPO
import dgl
import torch
from tqdm import tqdm
from build_graph import build_graph
from rl_experiment import FINETUNE_VERSIONS, data_signature, extract_features, file_digest, namespace


class final_policy:
    def __init__(self, dataset, fold, model_path=None, output_suffix=None, version=None):
        self.version = version
        self.eventlog = dataset
        self.fold = fold
        self.model_path = model_path
        self.output_suffix = output_suffix

    def get_device(self, gpu):

        if torch.cuda.is_available() and gpu < torch.cuda.device_count():
            return torch.device(f'cuda:{gpu}')
        else:
            return torch.device('cpu')

    def extract_features(self, current_prefix_all_attr):
        return extract_features(current_prefix_all_attr, self.version)

    def generate_optimal_graphs(self, dataset, features_name, rl_model, device):

        optimal_graphs = []
        labels = []
        action_counts = [0] * 4

        saved_version = getattr(rl_model, "experiment_version", None)
        if saved_version and saved_version != (self.version or "v0"):
            raise ValueError(f"Expected {self.version or 'v0'} policy, got {saved_version}")
        rl_model.policy.eval()

        with torch.no_grad():
            for sample in tqdm(dataset, desc='PPO 选图', mininterval=5):
                obs = self.extract_features(sample)

                action, _ = rl_model.predict(obs, deterministic=True)
                action = int(action)
                action_counts[action] += 1

                current_prefix = sample['activity']
                P_graph = build_graph(current_prefix, action, sample, features_name)

                optimal_graphs.append(P_graph)
                labels.append(sample['label'])

        return optimal_graphs, labels, action_counts

    def main(self, *, expected_policy_digest=None):
        eventlog = self.eventlog
        fold = self.fold
        path = Path("raw_dir") / f"{eventlog}_{fold}"
        with (path / "features_name.npy").open("rb") as file:
            self.features_name = pickle.load(file)

        testing = expected_policy_digest is not None
        if self.version in FINETUNE_VERSIONS:
            splits = ["test"] if testing else ["train", "val"]
        else:
            splits = ["test"] if self.version == "v5" else ["train", "val", "test"]
        self.device = self.get_device(0)

        if self.model_path is None:
            if self.version:
                if not self.output_suffix:
                    raise ValueError("Versioned inference requires model_path or a seed suffix")
                self.model_path = (
                    f"./RL_model/{self.version}/{eventlog}/"
                    f"PPO_best_model_fold{fold}_{self.output_suffix}"
                )
            else:
                self.model_path = f"./RL_model/{eventlog}/PPO_best_model_{fold}"
        if self.version in FINETUNE_VERSIONS:
            policy_file = Path(self.model_path).with_suffix(".zip")
            policy_digest = file_digest(policy_file)
            if testing and policy_digest != expected_policy_digest:
                raise ValueError("当前 PPO 与微调时的选图策略不一致，请检查同一轮实验的权重。")
        rl_model = PPO.load(self.model_path, device=self.device)

        signature = data_signature(eventlog, fold)
        if getattr(rl_model, "data_signature", None) != signature:
            raise ValueError("策略权重与当前数据不匹配，请重新训练 PPO。")
        graph_root = f"./graph_data/{namespace(self.version)}{eventlog}_{fold}"
        if self.output_suffix is not None:
            graph_root = f"{graph_root}_{self.output_suffix}"
        os.makedirs(graph_root, exist_ok=True)

        root = Path(graph_root)
        marker = root / "signature.txt"
        if not testing:
            marker.write_text("building", encoding="utf8")
        for split in splits:
            print(f"[PPO 选图] {eventlog} | {self.output_suffix} | {split}", flush=True)
            features = {name: np.load(path / f"{name}_{fold}_{split}.npy")
                        for name in self.features_name}
            targets = np.load(path / f"label_{fold}_{split}.npy")
            samples = [{name: data[i] for name, data in features.items()} | {"label": label}
                       for i, label in enumerate(targets)]
            graphs, labels, counts = self.generate_optimal_graphs(
                samples, self.features_name, rl_model, self.device)
            print(f"{split} action counts: {counts}")
            dgl.save_graphs(str(root / f"{split}_graphs"), graphs, {"label": torch.tensor(labels)})
            del graphs, samples
        if not testing:
            if self.version in FINETUNE_VERSIONS:
                metadata = {"pretrain_digest": rl_model.pretrain_digest, "policy_digest": policy_digest}
                metadata["pretrain_version"] = getattr(rl_model, "pretrain_version", self.version)
                (root / "routing.json").write_text(json.dumps(metadata), encoding="utf8")
            marker.write_text(signature, encoding="utf8")
