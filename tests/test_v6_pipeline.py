"""在临时目录用小型事件日志验证 V6 和 V7。运行 python -m unittest discover -s tests。"""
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
from rl_experiment import CosineSchedule, extract_features, file_digest, pretrain_path


ROOT = Path(__file__).resolve().parents[1]


def stage(script, *options, version="v6"):
    argv = [script, "--version", version, "--datasets", "p2p", "--seeds", "133", *options]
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

    def test_prefix_reward(self):
        losses = np.array([[1., 2., 3., 4.]], dtype=np.float32)
        table = RewardTable(losses, losses == 1, np.zeros_like(losses, dtype=int))
        sample = {"activity": np.array([0, 1, 2]), "label": 1, "_version": "v6", "_tid": 0}
        env = PrefixGraphEnv([sample], table=table)
        env.reset()
        _, reward, done, _, _ = env.step(0)
        self.assertTrue(done)
        self.assertAlmostEqual(reward, 1.5)

    @patch("torch.cuda.is_available", return_value=False)
    def test_finetune_and_test_isolation(self, _cuda):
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

        # 同一预训练权重只改变 PPO 配置，V6 权重和测试集都不能被覆盖。
        stage("env_train", "--reuse-v6-pre", "--iterations", "2", "--steps", "1024", version="v7")
        v7 = json.loads(Path("RL_model/v7/p2p/routing_seed133.json").read_text())
        self.assertEqual(v7["ppo_config"], {"net_arch": [64, 64], "initial_lr": 0.0003,
                                            "batch_size": 64, "n_epochs": 5, "ent_coef": 0.005})
        self.assertNotIn("test", v7)
        route = json.loads(Path("graph_data/v7/p2p_0_seed133/routing.json").read_text())
        self.assertEqual(route["pretrain_version"], "v6")
        self.assertEqual(route["pretrain_digest"], initial_digest)
        stage("final_main", *train_options, version="v7")
        self.assertFalse(Path("graph_data/v7/p2p_0_seed133/test_graphs").exists())
        self.assertEqual(file_digest(checkpoint), initial_digest)
        self.assertEqual(file_digest(policy), metadata["policy_digest"])

        held_out.rename(test_labels)
        stage("metrics_final", version="v7")
        self.assertTrue(Path("result_final_train/v7/p2p/p2p_summary.txt").is_file())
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
