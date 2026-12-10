"""
Joint (alternating) training of Level 1 + Level 2 on an HPatches fold
for the Joint vs. Reverse-Curriculum ablation (Task 3).

Keeps the exact same total budget (150,000 L2 steps + 30,000 L1 steps),
PPO hyperparameters, obs_mode='proxy', and strict train/val/test isolation
as scripts/run_fold.py, but alternates in 15 rounds (10k L2 + 2k L1 per round)
so Level 1 and Level 2 co-evolve instead of training L2 first and freezing it.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import hpatches  # noqa: E402
import pipeline_utils as pu  # noqa: E402
from level1_env import Level1Env  # noqa: E402
from level2_env import Level2Env  # noqa: E402


class JointLevel2Env(Level2Env):
    """Level2Env whose training preset is sampled from the live Level 1 policy."""

    def __init__(self, *args, l1_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.l1_model = l1_model

    def reset(self, *, seed=None, options=None):
        gym_seed_super = super(Level2Env, self).reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        seq, k = self.rng.choice(self.pairs)
        self.seq, self.k = seq, k
        self.img1, self.img2, self.H = hpatches.load_pair(seq, k)
        self.key1, self.key2 = (seq, 1), (seq, k)
        self._pair_stats = self._stats(seq, k, self.img1, self.img2)

        if self.l1_model is not None:
            act, _ = self.l1_model.predict(self._pair_stats, deterministic=False)
            self.preset = pu.PRESET_NAMES[int(act)]
        else:
            self.preset = self.rng.choice(pu.PRESET_NAMES)

        self.preset_idx = pu.PRESET_NAMES.index(self.preset)
        self.n_kp = pu.N_START
        self.steps = 0

        if self.eval_mode:
            self._in_eval_rollout = True

        self._run_and_eval()
        self._init_episode_state()
        return self._obs(), {}


class ProgressCallback(BaseCallback):
    """Print live progress every `freq` steps so long rounds are never silent."""

    def __init__(self, label: str, total_steps: int, freq: int):
        super().__init__()
        self.label = label
        self.total_steps = total_steps
        self.freq = freq
        self.t0 = None
        self.steps_in_round = 0

    def _on_training_start(self) -> None:
        self.t0 = time.time()
        self.steps_in_round = 0

    def _on_step(self) -> bool:
        self.steps_in_round += 1
        if self.steps_in_round % self.freq == 0 or self.steps_in_round == self.total_steps:
            elapsed = time.time() - self.t0
            print(f"  [{self.label}] {self.steps_in_round}/{self.total_steps} steps ({elapsed:.1f}s)", flush=True)
        return True


def eval_joint_on_val(l1_model, l1_val_env):
    """Evaluate joint (L1, L2) deterministically on all val pairs (using GT reward for checkpoint selection, same as EvalCallback)."""
    l1_val_env._eval_cache.clear()
    rewards = []
    for seq, k in l1_val_env.pairs:
        obs, _ = l1_val_env.reset_to(seq, k)
        act, _ = l1_model.predict(obs, deterministic=True)
        _, reward, _, _, _ = l1_val_env.step(int(act))
        rewards.append(float(reward))
    return float(np.mean(rewards))


def parse_args():
    parser = argparse.ArgumentParser(description="Joint alternating training of L1 + L2 for a fold")
    parser.add_argument("--fold", type=int, required=True, help="Fold index (0..4)")
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--obs-mode", choices=["proxy", "gt"], default="proxy")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--l2-steps-per-round", type=int, default=10_000)
    parser.add_argument("--l1-steps-per-round", type=int, default=2_000)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--step-penalty", type=float, default=0.01)
    return parser.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)

    seed = args.seed if args.seed is not None else args.fold
    split_file = args.split_file if args.split_file else str(ROOT / "configs" / "folds" / f"fold{args.fold}.json")
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "joint" / f"fold{args.fold}")

    l2_ckpt_dir = out_dir / "level2_14preset"
    l2_best_dir = out_dir / "level2_14preset_best"
    l1_ckpt_dir = out_dir / "level1"
    l1_best_dir = out_dir / "level1_best"
    for d in (l2_ckpt_dir, l2_best_dir, l1_ckpt_dir, l1_best_dir):
        d.mkdir(parents=True, exist_ok=True)

    l2_final = l2_ckpt_dir / "level2_14preset_final.zip"
    l1_final = l1_ckpt_dir / "level1_final.zip"
    l2_best = l2_best_dir / "best_model.zip"
    l1_best = l1_best_dir / "best_model.zip"

    if l2_final.exists() and l1_final.exists() and l2_best.exists() and l1_best.exists():
        print(f"Joint training for fold {args.fold} ALREADY COMPLETED at {out_dir}. Skipping.")
        return

    print("=" * 70)
    print(f"JOINT TRAINING (L1 + L2 Co-Evolution) - Fold {args.fold}")
    print(f"  Rounds:       {args.rounds} ({args.l2_steps_per_round} L2 + {args.l1_steps_per_round} L1 / round)")
    print(f"  Total Steps:  L2={args.rounds * args.l2_steps_per_round}, L1={args.rounds * args.l1_steps_per_round}")
    print(f"  Obs Mode:     {args.obs_mode} | lam={args.lam} | c_step={args.step_penalty} | seed={seed}")
    print(f"  Output Dir:   {out_dir}")
    print("=" * 70)

    # 1. Create environments & initial models
    l2_train_raw = JointLevel2Env(
        split="train", lam=args.lam, step_penalty=args.step_penalty,
        seed=seed, obs_mode=args.obs_mode, eval_mode=False, split_file=split_file,
    )
    l2_train_env = Monitor(l2_train_raw)

    l2_model = PPO(
        "MlpPolicy",
        l2_train_env,
        verbose=0,
        seed=seed,
        n_steps=1024,
        batch_size=128,
        learning_rate=3e-4,
        ent_coef=0.03,
        gamma=0.99,
    )
    # Save initial L2 weights so Level1Env can initialize cleanly
    l2_model.save(str(l2_best_dir / "best_model"))

    l1_train_raw = Level1Env(
        split="train", lam=args.lam, step_penalty=args.step_penalty,
        seed=seed, l2_model_path=str(l2_best), obs_mode=args.obs_mode, split_file=split_file,
    )
    l1_val_raw = Level1Env(
        split="val", lam=args.lam, step_penalty=args.step_penalty,
        seed=seed + 100, l2_model_path=str(l2_best), obs_mode=args.obs_mode, split_file=split_file,
    )
    l1_train_env = Monitor(l1_train_raw)

    l1_model = PPO(
        "MlpPolicy",
        l1_train_env,
        verbose=0,
        seed=seed,
        n_steps=256,
        batch_size=64,
        learning_rate=5e-4,
        ent_coef=0.04,
        gamma=0.0,
    )

    # Link live models for joint co-evolution
    l2_train_raw.l1_model = l1_model
    l1_train_raw.l2_model = l2_model
    l1_val_raw.l2_model = l2_model

    best_val_reward = -float("inf")
    t0 = time.time()

    for r in range(1, args.rounds + 1):
        tr0 = time.time()
        print(f"--- Starting Round {r:02d}/{args.rounds} ---", flush=True)
        # Step A: Update Level 2 under current Level 1 preset distribution
        l2_cb = ProgressCallback(f"R{r:02d} L2", args.l2_steps_per_round, freq=2000)
        l2_model.learn(total_timesteps=args.l2_steps_per_round, callback=l2_cb, reset_num_timesteps=False)

        # Step B: Clear L1 eval cache (L2 changed) and update Level 1 under current L2
        l1_train_raw._eval_cache.clear()
        l1_cb = ProgressCallback(f"R{r:02d} L1", args.l1_steps_per_round, freq=500)
        l1_model.learn(total_timesteps=args.l1_steps_per_round, callback=l1_cb, reset_num_timesteps=False)

        # Step C: Deterministic validation evaluation across all val pairs
        val_reward = eval_joint_on_val(l1_model, l1_val_raw)
        dt = time.time() - tr0
        improved = ""
        if val_reward > best_val_reward:
            best_val_reward = val_reward
            l2_model.save(str(l2_best_dir / "best_model"))
            l1_model.save(str(l1_best_dir / "best_model"))
            improved = " [NEW BEST]"

        print(f"[Round {r:02d}/{args.rounds}] Val Reward: {val_reward:.4f} (Best: {best_val_reward:.4f}) | {dt:.1f}s{improved}")

    l2_model.save(str(l2_ckpt_dir / "level2_14preset_final"))
    l1_model.save(str(l1_ckpt_dir / "level1_final"))
    print(f"\nJoint training complete for Fold {args.fold} in {(time.time() - t0)/60:.2f} min.")
    print(f"Best models saved to:\n  {l1_best}\n  {l2_best}")


if __name__ == "__main__":
    main()
