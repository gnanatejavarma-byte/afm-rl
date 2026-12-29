"""
Optional R3 Script: Evaluate Oracle Scoreboard (GT-best visited step within Level 2 rollout)
alongside Strict STOP and Proxy Scoreboard on the 5-fold HPatches test split (580 pairs)
using the leakage-free checkpoints_v2/fold{0..4} models (eval_mode=True, obs_mode='proxy').

Saves per-pair progress to results/r3_scoreboard/scoreboard_pairs.csv (resumable)
and writes results/r3_scoreboard/scoreboard_summary.csv.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results" / "phase2b"))

import pipeline_utils as pu  # noqa: E402
import stats_tools  # noqa: E402
from hpatches import list_pairs, load_pair, load_split  # noqa: E402
from image_stats import compute_pair_stats, normalize_stats  # noqa: E402
from level2_env import Level2Env  # noqa: E402
from metrics import evaluate_matches, get_ransac_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-pairs-per-fold", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results/r3_scoreboard")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_csv = out_dir / "scoreboard_pairs.csv"
    sum_csv = out_dir / "scoreboard_summary.csv"

    print("=" * 72)
    print("5-FOLD HPATCHES SCOREBOARD ABLATION (STRICT STOP / PROXY / ORACLE GT)")
    print(f"  Folds:     {args.folds}")
    print(f"  Max/fold:  {args.max_pairs_per_fold if args.max_pairs_per_fold > 0 else 'ALL'}")
    print(f"  Out dir:   {out_dir}")
    print("=" * 72, flush=True)

    done = set()
    if pairs_csv.exists():
        df_ex = pd.read_csv(pairs_csv)
        for _, r in df_ex.iterrows():
            done.add((int(r["fold"]), str(r["seq"]), int(r["k"])))
        print(f"Resuming: found {len(done)} pairs already evaluated.")

    t0 = time.perf_counter()
    for fold in args.folds:
        split_file = str(ROOT / "configs" / "folds" / f"fold{fold}.json")
        test_pairs = list_pairs(load_split(split_file)["test"])
        if args.max_pairs_per_fold > 0:
            test_pairs = test_pairs[: args.max_pairs_per_fold]

        l1_m = PPO.load(str(ROOT / f"checkpoints_v2/fold{fold}/level1_best/best_model.zip"))
        l2_m = PPO.load(str(ROOT / f"checkpoints_v2/fold{fold}/level2_14preset_best/best_model.zip"))
        env = Level2Env(split="test", seed=123, eval_mode=True, obs_mode="proxy", split_file=split_file)

        batch = []
        for seq, k in test_pairs:
            if (fold, seq, k) in done:
                continue
            img1, img2, H = load_pair(seq, k)
            stats = normalize_stats(compute_pair_stats(img1, img2))
            act1, _ = l1_m.predict(stats, deterministic=True)
            preset = pu.PRESET_NAMES[int(act1)]

            obs, _ = env.reset_to(seq, k, preset)
            visited = [(env.effective_kp, env.last_r)]
            steps = 0
            while True:
                act2, _ = l2_m.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(int(act2))
                steps += 1
                if int(act2) != 3:
                    visited.append((env.effective_kp, env.last_r))
                if term or trunc:
                    break

            # Oracle Scoreboard: post-hoc GT-best step among visited budgets in this rollout
            gt_best_err = float("inf")
            gt_best_ok = 0.0
            gt_best_kp = visited[0][0]
            for s_idx, (kp_v, r_v) in enumerate(visited):
                seed_v = get_ransac_seed(seq, k, f"{preset}_oracle_step_{s_idx}")
                m_gt = evaluate_matches(r_v["pts1"], r_v["pts2"], H, img1.shape, ransac_seed=seed_v)
                if m_gt["corner_err"] < gt_best_err:
                    gt_best_err = float(m_gt["corner_err"])
                    gt_best_ok = float(m_gt["h_ok"])
                    gt_best_kp = float(kp_v)

            cum_kp = float(sum(v[0] for v in visited))
            batch.append({
                "fold": fold,
                "seq": seq,
                "k": k,
                "preset": preset,
                "steps": steps,
                "cum_kp": cum_kp,
                "strict_succ": float(info["final_h_ok"]),
                "strict_err": float(info["final_corner_err"]),
                "strict_kp": float(info["final_n_kp"]),
                "proxy_succ": float(info["best_h_ok"]),
                "proxy_err": float(info["best_corner_err"]),
                "proxy_kp": float(info["best_n_kp"]),
                "oracle_succ": gt_best_ok,
                "oracle_err": gt_best_err,
                "oracle_kp": gt_best_kp,
            })
            if len(batch) >= 25:
                pd.DataFrame(batch).to_csv(pairs_csv, mode="a", header=not pairs_csv.exists(), index=False)
                batch = []
        if batch:
            pd.DataFrame(batch).to_csv(pairs_csv, mode="a", header=not pairs_csv.exists(), index=False)

    df = pd.read_csv(pairs_csv)
    rows = []
    for rule, s_col, e_col, k_col in [
        ("Full AFM-RL (Strict STOP)", "strict_succ", "strict_err", "strict_kp"),
        ("Full AFM-RL (Proxy Scoreboard)", "proxy_succ", "proxy_err", "proxy_kp"),
        ("Full AFM-RL (Oracle Scoreboard, GT)*", "oracle_succ", "oracle_err", "oracle_kp"),
    ]:
        rows.append({
            "rule": rule,
            "n_pairs": len(df),
            "succ_3px_pct": float(df[s_col].mean() * 100.0),
            "auc3": float(stats_tools.auc_metric(df[e_col].values, tau=3.0) * 100.0),
            "final_kp": float(df[k_col].mean()),
            "cum_kp": float(df["cum_kp"].mean()),
            "mean_steps": float(df["steps"].mean()),
        })
    df_s = pd.DataFrame(rows)
    df_s.to_csv(sum_csv, index=False)
    print(df_s.round(2).to_string(index=False))
    print(f"Saved {pairs_csv}, {sum_csv} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
