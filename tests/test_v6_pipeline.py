"""在临时目录用小型事件日志验证 V6 至 V9。运行 python -m unittest discover -s tests。"""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from env_train import PrefixGraphEnv
from reward_table import RewardTable
from rl_experiment import (
    CosineSchedule, attach_prefix_history, extract_features, file_digest, pretrain_path, topology_features,
)


ROOT = Path(__file__).resolve().parents[1]


def stage(script, *options, version="v6"):
    version_args = ["--version", version] if version else []
    argv = [script, *version_args, "--datasets", "p2p", "--seeds", "133", *options]
    with patch.object(sys, "argv", argv):
        runpy.run_path(str(ROOT / f"{script}.py"), run_name="__main__")


class TestV6(unittest.TestCase):
    def test_ppo_observations_and_schedule(self):
        sample = {"activity": [0, 2, 6], "duration": [0, 1, 2], "resource": [0, 7, 8]}
        other = dict(sample, resource=[0, 1, 3])
        self.assertEqual(extract_features(sample, "v6"), extract_features(other, "v7"))
        self.assertAlmostEqual(CosineSchedule(100, 100)(1), 0.001)
        schedule = CosineSchedule(100, 100, 0.0003)
        self.assertAlmostEqual(schedule(1), 0.0003)
        self.assertAlmostEqual(schedule(0.5), 0.00015)
        self.assertAlmostEqual(schedule(0), 0)

    def test_history_before_cropping(self):
        windows = [[0, 3], [3, 1], [1, 2], [2, 1], [1, 2], [0, 1], [1, 2]]
        samples = [dict(activity=row, duration=[1, 2], start_duration=[1, 3]) for row in windows]
        attach_prefix_history(samples, ["A"] * 5 + ["B"] * 2)
        self.assertEqual([s["_history"] for s in samples],
                         [(1, 1), (2, 2), (3, 3), (4, 3), (5, 3), (1, 1), (2, 2)])
        a, b = samples[4], samples[6]
        self.assertEqual(extract_features(a, "v7"), extract_features(b, "v7"))
        v8 = extract_features(a, "v8")
        self.assertNotEqual(v8, extract_features(b, "v8"))
        np.testing.assert_allclose(v8[-6:], [1, 2, 3, np.log1p(5), np.log1p(3), 0.4])
        self.assertEqual(extract_features(samples[0], "v8")[-6:-4], [0, 2])
        self.assertEqual(v8[:-6], extract_features(a, "v7"))
        self.assertEqual(v8, extract_features(a, "v9")[:-13])
        self.assertEqual(v8, extract_features(dict(a, label=999, resource=[9, 8]), "v8"))
        swapped = dict(a, duration=[2, 1])
        self.assertEqual(extract_features(a, "v7"), extract_features(swapped, "v7"))
        self.assertNotEqual(v8, extract_features(swapped, "v8"))
        with self.assertRaises(ValueError):
            attach_prefix_history(samples, ["A"])
        with self.assertRaises(ValueError):
            attach_prefix_history(samples[:1] + [b], ["A", "A"])
        with self.assertRaises(ValueError):
            attach_prefix_history([samples[0], samples[5], samples[0]], ["A", "B", "A"])

    def test_graph_topology(self):
        # 0→3、2→1 两条重复边，跨度分别为 3 和 1。
        np.testing.assert_allclose(topology_features([1, 2, 1, 3]),
                                   [np.log1p(2), 0.5, 3, 2, 0, 2, 2, 2, 0, 3, 2, 3, 1])
        np.testing.assert_allclose(topology_features([1, 1])[:5],
                                   [np.log1p(1), 0, 0, 0, np.log1p(1)])
        single = [0] * 5 + [1] * 8
        self.assertEqual(topology_features([1]), single)
        sample = dict(activity=[0, 0, 1], duration=[0, 0, 1], start_duration=[0, 0, 1], _history=(1, 1))
        self.assertEqual(extract_features(sample, "v9")[-13:], single)

    def test_prefix_reward(self):
        losses = np.array([[1., 2., 3., 4.]], dtype=np.float32)
        table = RewardTable(losses, losses == 1, np.zeros_like(losses, dtype=int))
        sample = {"activity": np.array([0, 1, 2]), "label": 1, "_version": "v6", "_tid": 0}
        env = PrefixGraphEnv([sample], table=table)
        env.reset()
        _, reward, done, _, _ = env.step(0)
        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.5)

    def prepare_log(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        os.chdir(tmp.name)
        base = Path("train_test_data/p2p")
        base.mkdir(parents=True)
        for split, days in [("train", range(1, 21)), ("test", range(21, 24))]:
            rows = ["case,activity,timestamp"]
            for day in days:
                for i, event in enumerate("ABAC" if day % 2 else "ACAB"):
                    rows.append(f"{day},{event},2020/01/{day:02d} 00:00:0{i}.000")
            (base / f"p2p_kfoldcv_0_{split}.csv").write_text("\n".join(rows), encoding="utf8")

        stage("data_process")

    @patch("torch.cuda.is_available", return_value=False)
    def test_fixed_graph_from_scratch(self, _cuda):
        from final_main import fit_hgnn
        self.prepare_log()
        raw = Path("raw_dir/p2p_0")
        held_out = []
        for action in range(4):
            test = raw / f"Positive_graph_test_choice_{action}"
            held_out.append((test.rename(test.with_suffix(".heldout")), test))

        # 训练前记录四次初始化的参数。目录里没有预训练模型、PPO 和测试图。
        initial = []

        def capture(args, seed, model, *inputs):
            initial.append({key: value.clone() for key, value in model.state_dict().items()})
            return fit_hgnn(args, seed, model, *inputs)

        with patch("final_main.fit_hgnn", side_effect=capture):
            stage("ablation_main", "--num-workers", "0", "--num-epochs", "2",
                  "--hidden-dim", "16", version=None)
        self.assertEqual(len(initial), 4)
        self.assertFalse(Path("Pretrain").exists())
        root = Path("ablation_exp/scratch")
        self.assertFalse((root / "result_ablation").exists())
        for action in range(4):
            run = root / f"p2p/action_{action}/seed133"
            info = json.loads((run / "training.json").read_text())
            self.assertEqual(info["fixed_action"], action)
            self.assertEqual(info["training"]["lr"], 1e-4)
            self.assertEqual((info["train_samples"], info["val_samples"]), (54, 6))
            model = torch.load(run / "p2p_fold0_seed133_model.pkl", map_location="cpu", weights_only=False)
            self.assertEqual((model.fixed_action, model.num_layers, model.dropout.p), (action, 3, 0.1))
            self.assertFalse(hasattr(model, "policy_digest"))
            for key, tensor in initial[0].items():
                self.assertTrue(torch.equal(tensor, initial[action][key]), key)
            self.assertTrue(any(not torch.equal(value, initial[action][key])
                                for key, value in model.state_dict().items()))

        for source, target in held_out:
            source.rename(target)
        stage("ablation_metrics", version=None)
        for action in range(4):
            result = root / f"result_ablation/p2p/action_{action}/p2p_action_{action}_summary.txt"
            self.assertIn("accuracy_std=0.0000", result.read_text())

    @patch("torch.cuda.is_available", return_value=False)
    def test_finetune_and_test_isolation(self, _cuda):
        self.prepare_log()
        raw = Path("raw_dir/p2p_0")
        test_labels = raw / "label_0_test.npy"
        held_out = test_labels.rename(raw / "heldout.npy")
        train_options = ("--num-workers", "0", "--num-epochs", "1")
        stage("pre_main", "--hidden-dim", "16", *train_options)
        checkpoint = pretrain_path("p2p", 133, "shared", version="v6")
        initial_digest = file_digest(checkpoint)
        stage("env_train", "--iterations", "1", "--steps", "1024")
        policy = Path("RL_model/v6/p2p/PPO_best_model_fold0_seed133.zip")
        graphs = Path("graph_data/v6/p2p_0_seed133")
        metadata = json.loads((graphs / "routing.json").read_text())
        self.assertEqual(metadata["policy_digest"], file_digest(policy))
        self.assertEqual(metadata["pretrain_digest"], initial_digest)
        self.assertFalse(list(Path("reward_cache").glob("*_test_*.npz")))
        stage("final_main", *train_options)
        self.assertFalse((graphs / "test_graphs").exists())
        self.assertEqual(file_digest(checkpoint), initial_digest)
        final = Path("final_train/v6/p2p/seed133")
        summary = json.loads((final / "finetune.json").read_text())
        # 20 个案例中 9 个 A、9 个 B、2 个 C，每个案例 3 个前缀。
        self.assertEqual((summary["train_samples"], summary["val_samples"]), (54, 6))
        before = torch.load(checkpoint, map_location="cpu", weights_only=False)
        after = torch.load(final / "p2p_fold0_seed133_model.pkl", map_location="cpu", weights_only=False)
        self.assertEqual(after.hidden_dim, 16)
        self.assertEqual(after.policy_digest, file_digest(policy))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before.parameters(), after.parameters())))

        # 同一预训练权重、同一套 PPO 超参数，只有观测发生变化。
        for version, dimension in (("v7", 24), ("v8", 32), ("v9", 45)):
            with self.subTest(version=version):
                stage("env_train", "--reuse-v6-pre", "--iterations", "2", "--steps", "1024", version=version)
                report = json.loads(Path(f"RL_model/{version}/p2p/routing_seed133.json").read_text())
                self.assertEqual(report["ppo_config"], {"net_arch": [64, 64], "initial_lr": 0.0003,
                                                        "batch_size": 64, "n_epochs": 5, "ent_coef": 0.005})
                self.assertEqual(report["train_states"]["state_dim"], dimension)
                self.assertNotIn("test", report)
                folder = Path(f"graph_data/{version}/p2p_0_seed133")
                route = json.loads((folder / "routing.json").read_text())
                self.assertEqual(route["pretrain_version"], "v6")
                self.assertEqual(route["pretrain_digest"], initial_digest)
                stage("final_main", *train_options, version=version)
                self.assertFalse((folder / "test_graphs").exists())
                self.assertEqual(file_digest(checkpoint), initial_digest)
                self.assertEqual(file_digest(policy), metadata["policy_digest"])

        held_out.rename(test_labels)
        for version in ("v7", "v8", "v9"):
            stage("metrics_final", version=version)
            self.assertTrue(Path(f"result_final_train/{version}/p2p/p2p_summary.txt").is_file())
        stage("metrics_final")
        self.assertTrue((graphs / "test_graphs").is_file())
        self.assertTrue(Path("result_final_train/v6/p2p/p2p_summary.txt").is_file())

        # 重新跑过上游阶段时，拒绝将旧模型与新权重混用。
        with checkpoint.open("ab") as out:
            out.write(b"changed")
        with self.assertRaisesRegex(ValueError, "预训练权重已变化"):
            stage("final_main", *train_options)
        with policy.open("ab") as out:
            out.write(b"changed")
        with self.assertRaisesRegex(ValueError, "选图策略不一致"):
            stage("metrics_final")
