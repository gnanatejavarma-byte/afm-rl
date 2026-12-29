"""
R3-2 Step 1: Evaluate the Inlier-Count Cascade (ALIKED-500 -> SIFT-4000) on HPatches (5 folds, 580 pairs).
Uses precomputed evaluations from results/phase3/dev_noise_floor_evaluations.csv.

Fixed design:
  - Same 5 sequence-level folds (configs/folds/fold0..4.json).
  - For each test fold, choose T on the other 4 folds (train+val) as the smallest integer T >= 0
    whose Succ@3px is within 0.5 points of always-escalate (keep stage with more inliers).
  - Reports both 3-permutation mean and original order (perm0), plus 10,000-resample
    sequence-clustered bootstrap CIs vs ALIKED-500, ALIKED-1000, and SIFT-4000.

Outputs (new directory):
  - results/r3_inlier_cascade/hpatches_inlier_cascade_folds.csv
  - results/r3_inlier_cascade/hpatches_inlier_cascade_summary.csv
  - results/r3_inlier_cascade/hpatches_inlier_cascade_bootstrap.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "results" / "phase2b"))
import stats_tools  # noqa: E402


def _build_seed_lookup(df_noise: pd.DataFrame) -> dict[int, dict]:
    sub = df_noise[
        ((df_noise["preset"] == "ALIKED") & (df_noise["budget"].isin([500, 1000])))
        | ((df_noise["preset"] == "SIFT") & (df_noise["budget"] == 4000))
    ]
    by_seed = {0: {}, 1: {}, 2: {}}
    for _, r in sub.iterrows():
        s = int(r["seed"])
        if s in by_seed:
            by_seed[s][(str(r["seq"]), int(r["k"]), str(r["preset"]), int(r["budget"]))] = {
                "success": float(r["success"]),
                "corner_err": float(r["corner_err"]),
                "n_inliers": int(r["n_inliers"]),
                "n_kp": float(r["n_kp"]),
            }
    return by_seed


def _sim_pairs_for_seed(pairs: list[tuple[str, int]], seed_map: dict, threshold: int) -> pd.DataFrame:
    rows = []
    for seq, k in pairs:
        r1 = seed_map[(seq, k, "ALIKED", 500)]
        r2 = seed_map[(seq, k, "SIFT", 4000)]
        esc = r1["n_inliers"] < threshold
        use_s2 = esc and (r2["n_inliers"] > r1["n_inliers"])
        chosen = r2 if use_s2 else r1
        rows.append({
            "seq": seq,
            "k": k,
            "success": chosen["success"],
            "corner_err": chosen["corner_err"],
            "final_kp": chosen["n_kp"],
            "cum_kp": (r1["n_kp"] + r2["n_kp"]) if esc else r1["n_kp"],
            "steps": 2.0 if esc else 1.0,
            "escalated": 1.0 if esc else 0.0,
        })
    return pd.DataFrame(rows)


def _sim_pairs_mode(pairs: list[tuple[str, int]], by_seed: dict[int, dict], seeds: tuple[int, ...], threshold: int) -> pd.DataFrame:
    dfs = [_sim_pairs_for_seed(pairs, by_seed[s], threshold) for s in seeds]
    if len(dfs) == 1:
        return dfs[0]
    out = dfs[0][["seq", "k"]].copy()
    for col in ["success", "corner_err", "final_kp", "cum_kp", "steps", "escalated"]:
        out[col] = np.mean([d[col].to_numpy(dtype=np.float64) for d in dfs], axis=0)
    return out


def _select_t_on_tuning(
    tv_pairs: list[tuple[str, int]],
    by_seed: dict[int, dict],
    seeds: tuple[int, ...],
    margin: float = 0.5,
) -> tuple[int | None, float, float]:
    # Precompute arrays across seeds for fast vectorized search over T
    n_pairs = len(tv_pairs)
    n_seeds = len(seeds)
    inl1 = np.zeros((n_seeds, n_pairs), dtype=np.int32)
    inl2 = np.zeros((n_seeds, n_pairs), dtype=np.int32)
    succ1 = np.zeros((n_seeds, n_pairs), dtype=np.float64)
    succ2 = np.zeros((n_seeds, n_pairs), dtype=np.float64)

    for si, s in enumerate(seeds):
        sm = by_seed[s]
        for pi, (seq, k) in enumerate(tv_pairs):
            r1 = sm[(seq, k, "ALIKED", 500)]
            r2 = sm[(seq, k, "SIFT", 4000)]
            inl1[si, pi] = r1["n_inliers"]
            inl2[si, pi] = r2["n_inliers"]
            succ1[si, pi] = r1["success"]
            succ2[si, pi] = r2["success"]

    # Reference: always-escalate (keep stage with more inliers)
    always_succ = float(np.where(inl2 > inl1, succ2, succ1).mean() * 100.0)
    max_t = int(inl1.max()) + 2

    for t in range(0, max_t):
        esc = inl1 < t
        use_s2 = esc & (inl2 > inl1)
        succ_t = float(np.where(use_s2, succ2, succ1).mean() * 100.0)
        if succ_t >= always_succ - margin:
            return t, succ_t, always_succ
    return None, float("nan"), always_succ


def _baseline_df(pairs: list[tuple[str, int]], by_seed: dict[int, dict], seeds: tuple[int, ...], preset: str, budget: int) -> pd.DataFrame:
    rows = []
    for seq, k in pairs:
        recs = [by_seed[s][(seq, k, preset, budget)] for s in seeds]
        rows.append({
            "seq": seq,
            "k": k,
            "success": float(np.mean([r["success"] for r in recs])),
            "corner_err": float(np.mean([r["corner_err"] for r in recs])),
            "n_kp": float(np.mean([r["n_kp"] for r in recs])),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--out-dir", type=str, default="results/r3_inlier_cascade")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("=" * 72)
    print("R3-2 HPATCHES INLIER-COUNT CASCADE (ALIKED-500 -> SIFT-4000)")
    print(f"  Device:    CPU (precomputed dev_noise_floor_evaluations.csv)")
    print(f"  Folds:     {args.folds}")
    print(f"  Bootstrap: {args.n_boot} sequence-clustered resamples")
    print(f"  Out dir:   {out_dir}")
    print("=" * 72, flush=True)

    df_noise = pd.read_csv(ROOT / "results" / "phase3" / "dev_noise_floor_evaluations.csv")
    by_seed = _build_seed_lookup(df_noise)

    mode_specs = [
        ("3-perm mean", (0, 1, 2)),
        ("perm0", (0,)),
    ]

    fold_rows = []
    summary_rows = []
    boot_rows = []

    for mode_name, seeds in mode_specs:
        test_dfs = []
        all_test_pairs = []
        for fold_idx in args.folds:
            split = json.loads((ROOT / "configs" / "folds" / f"fold{fold_idx}.json").read_text(encoding="utf-8"))
            tv_pairs = [(s, k) for s in sorted(split["train"] + split["val"]) for k in range(2, 7)]
            te_pairs = [(s, k) for s in sorted(split["test"]) for k in range(2, 7)]
            all_test_pairs.extend(te_pairs)

            t_star, tune_succ, always_succ = _select_t_on_tuning(tv_pairs, by_seed, seeds)
            if t_star is None:
                raise RuntimeError(f"No qualifying T found on fold {fold_idx} ({mode_name})")

            df_te = _sim_pairs_mode(te_pairs, by_seed, seeds, t_star)
            df_te["fold"] = fold_idx
            test_dfs.append(df_te)

            fold_rows.append({
                "mode": mode_name,
                "fold": fold_idx,
                "T_star": t_star,
                "tune_succ_3px_pct": tune_succ,
                "tune_always_esc_succ_3px_pct": always_succ,
                "n_pairs": len(df_te),
                "succ_3px_pct": float(df_te["success"].mean() * 100.0),
                "auc1": float(stats_tools.auc_metric(df_te["corner_err"].values, 1.0) * 100.0),
                "auc3": float(stats_tools.auc_metric(df_te["corner_err"].values, 3.0) * 100.0),
                "auc5": float(stats_tools.auc_metric(df_te["corner_err"].values, 5.0) * 100.0),
                "final_kp": float(df_te["final_kp"].mean()),
                "cum_kp": float(df_te["cum_kp"].mean()),
                "mean_steps": float(df_te["steps"].mean()),
                "esc_pct": float(df_te["escalated"].mean() * 100.0),
            })

        pooled = pd.concat(test_dfs, ignore_index=True)
        summary_rows.append({
            "mode": mode_name,
            "n_folds": len(args.folds),
            "n_pairs": len(pooled),
            "succ_3px_pct": float(pooled["success"].mean() * 100.0),
            "auc1": float(stats_tools.auc_metric(pooled["corner_err"].values, 1.0) * 100.0),
            "auc3": float(stats_tools.auc_metric(pooled["corner_err"].values, 3.0) * 100.0),
            "auc5": float(stats_tools.auc_metric(pooled["corner_err"].values, 5.0) * 100.0),
            "final_kp": float(pooled["final_kp"].mean()),
            "cum_kp": float(pooled["cum_kp"].mean()),
            "mean_steps": float(pooled["steps"].mean()),
            "esc_pct": float(pooled["escalated"].mean() * 100.0),
        })

        # Reference: always-escalate (keep max inliers) on same test pairs
        df_always = _sim_pairs_mode(all_test_pairs, by_seed, seeds, threshold=10**9)
        summary_rows.append({
            "mode": f"{mode_name} (Always-Escalate)",
            "n_folds": len(args.folds),
            "n_pairs": len(df_always),
            "succ_3px_pct": float(df_always["success"].mean() * 100.0),
            "auc1": float(stats_tools.auc_metric(df_always["corner_err"].values, 1.0) * 100.0),
            "auc3": float(stats_tools.auc_metric(df_always["corner_err"].values, 3.0) * 100.0),
            "auc5": float(stats_tools.auc_metric(df_always["corner_err"].values, 5.0) * 100.0),
            "final_kp": float(df_always["final_kp"].mean()),
            "cum_kp": float(df_always["cum_kp"].mean()),
            "mean_steps": float(df_always["steps"].mean()),
            "esc_pct": 100.0,
        })

        if len(args.folds) == 5:
            for b_name, preset, budget in [("ALIKED-500", "ALIKED", 500), ("ALIKED-1000", "ALIKED", 1000), ("SIFT-4000", "SIFT", 4000)]:
                df_b = _baseline_df(all_test_pairs, by_seed, seeds, preset, budget)
                merged = pd.DataFrame({
                    "seq": pooled["seq"],
                    "k": pooled["k"],
                    "err_a": pooled["corner_err"],
                    "err_b": df_b["corner_err"],
                    "succ_a": pooled["success"],
                    "succ_b": df_b["success"],
                })
                boot = stats_tools.paired_sequence_bootstrap(merged, tau=3.0, n_resamples=args.n_boot, seed=42)
                boot_rows.append({
                    "mode": mode_name,
                    "baseline": b_name,
                    "n_pairs": len(pooled),
                    "casc_succ_3px_pct": float(pooled["success"].mean() * 100.0),
                    "base_succ_3px_pct": float(df_b["success"].mean() * 100.0),
                    "delta_succ_3px_pct": boot["obs_succ_diff"],
                    "delta_succ_ci95_low": boot["succ_ci"][0],
                    "delta_succ_ci95_high": boot["succ_ci"][1],
                    "delta_auc3": boot["obs_auc_diff"],
                    "delta_auc3_ci95_low": boot["auc_ci"][0],
                    "delta_auc3_ci95_high": boot["auc_ci"][1],
                })

    df_folds = pd.DataFrame(fold_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_folds.to_csv(out_dir / "hpatches_inlier_cascade_folds.csv", index=False)
    df_sum.to_csv(out_dir / "hpatches_inlier_cascade_summary.csv", index=False)

    print("\n=== PER-FOLD THRESHOLDS & TEST RESULTS ===")
    print(df_folds[["mode", "fold", "T_star", "succ_3px_pct", "auc3", "cum_kp", "esc_pct"]].round(2).to_string(index=False))
    print("\n=== POOLED HPATCHES SUMMARY ===")
    print(df_sum.round(2).to_string(index=False))

    if boot_rows:
        df_boot = pd.DataFrame(boot_rows)
        df_boot.to_csv(out_dir / "hpatches_inlier_cascade_bootstrap.csv", index=False)
        print("\n=== SEQUENCE-CLUSTERED BOOTSTRAP (10,000 RESAMPLES) ===")
        print(df_boot.round(2).to_string(index=False))

    print(f"\nSaved outputs to {out_dir} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
