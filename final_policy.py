import os
import pickle
import numpy as np
from stable_baselines3 import PPO
import dgl
import torch
from tqdm import tqdm
from build_graph import build_graph
from rl_experiment import data_signature, extract_features, namespace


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
            for sample in tqdm(dataset):
                obs = self.extract_features(sample)

                action, _ = rl_model.predict(obs, deterministic=True)
                action = int(action)
                action_counts[action] += 1

                current_prefix = sample['activity']
                P_graph = build_graph(current_prefix, action, sample, features_name)

                optimal_graphs.append(P_graph)
                labels.append(sample['label'])

        return optimal_graphs, labels, action_counts

    def main(self):
        eventlog = self.eventlog
        fold = self.fold

        path = "./raw_dir/" + eventlog + "_" + str(fold)

        features_name_path = path + "/" + "features_name" + ".npy"
        with open(features_name_path, 'rb') as file:
            self.features_name = pickle.load(file)

        self.vocab_sizes = [np.load(path + "/" + features + "_info.npy",
                                    allow_pickle=True)
                            for features in self.features_name]

        print(f"feature name:{self.features_name}")

        train_data = []
        val_data = []
        test_data = []

        splits = ["test"] if self.version == "v5" else ["train", "val", "test"]
        for type in splits:

            node_feature = {}
            for name in self.features_name:
                feature_path = os.path.join(path, name + '_' + str(fold) + f"_{type}.npy")
                att_list = np.load(feature_path, allow_pickle=True)
                node_feature[name] = att_list

            label_path = os.path.join(path, 'label' + '_' + str(fold) + f"_{type}.npy")
            labels = np.load(label_path, allow_pickle=True)

            for i in range(len(labels)):
                data_dict = {}
                for name in self.features_name:
                    data_dict[name] = node_feature[name][i]

                data_dict['label'] = labels[i]
                if type == 'train':
                    train_data.append(data_dict)
                elif type == 'val':
                    val_data.append(data_dict)
                elif type == 'test':
                    test_data.append(data_dict)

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
        rl_model = PPO.load(self.model_path, device=self.device)

        signature = data_signature(eventlog, fold)
        if getattr(rl_model, "data_signature", None) != signature:
            raise ValueError("策略权重与当前数据不匹配，请重新训练 PPO。")
        graph_root = f"./graph_data/{namespace(self.version)}{eventlog}_{fold}"
        if self.output_suffix is not None:
            graph_root = f"{graph_root}_{self.output_suffix}"
        os.makedirs(graph_root, exist_ok=True)

        marker = os.path.join(graph_root, "signature.txt")
        with open(marker, "w") as out:
            out.write("building")
        datasets = {"train": train_data, "val": val_data, "test": test_data}
        for split in splits:
            graphs, labels, counts = self.generate_optimal_graphs(
                datasets[split], self.features_name, rl_model, self.device)
            print(f"{split} action counts: {counts}")
            dgl.save_graphs(f"{graph_root}/{split}_graphs", graphs, {"label": torch.tensor(labels)})
        with open(marker, "w") as out:
            out.write(signature)
