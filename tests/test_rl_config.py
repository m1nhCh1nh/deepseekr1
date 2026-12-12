import unittest

from src.rl.train_grpo import validate_cfg


def cfg(format_reward):
    return {
        "model": {"name": "Qwen/Qwen2.5-Math-1.5B"},
        "data": {
            "source": "hub",
            "hub_repo": "m1nhch1nh/math-unfiltered-2400",
            "n_samples": 2400,
        },
        "reward": {"use_format_reward": format_reward},
    }


class TestUnfilteredConfig(unittest.TestCase):
    def test_grpo_unfiltered_requires_format_reward(self):
        validate_cfg(cfg(True), "configs/e2_grpo_unfiltered.yaml")
        with self.assertRaises(ValueError):
            validate_cfg(cfg(False), "configs/e2_grpo_unfiltered.yaml")

    def test_ablation_unfiltered_requires_no_format_reward(self):
        validate_cfg(cfg(False), "configs/e2_ablation_unfiltered.yaml")
        with self.assertRaises(ValueError):
            validate_cfg(cfg(True), "configs/e2_ablation_unfiltered.yaml")

    def test_unfiltered_config_rejects_old_dataset(self):
        bad = cfg(True)
        bad["data"]["hub_repo"] = "m1nhch1nh/math-r1-2400"
        with self.assertRaises(ValueError):
            validate_cfg(bad, "configs/e2_grpo_unfiltered.yaml")
