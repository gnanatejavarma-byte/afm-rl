"""
Self-contained post-processing for a completed (lam, c_step) sweep cell on Folds 0 & 1.
1. Computes cum_kp_corrected and saves test_pairs_corrected.csv for each fold.
2. Computes pooled Folds 0+1 (n=230) Succ@3px, AUC@3px, Cum_KP corrected, Step1_STOP %,
   and 10,000-resample sequence-clustered bootstrap 95% CI vs. ALIKED-500.
3. Updates the matching row in results/final/extra_analyses/b4_sweep_and_seed_summary.csv.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from fix_cum_kp import compute_cum_kp_corrected


def ensure_cum_kp_corrected(df: pd.DataFrame) -> pd.Series:
    """Only subtract final_kp on legacy CSVs that double-counted the STOP step."""
    s1 = df[(df["steps"] == 1) & (df["final_kp"] > 0)]
    if len(s1) > 0 and (s1["cum_kp"] > 1.5 * s1["final_kp"]).mean() > 0.5:
        return compute_cum_kp_corrected(df)
    return df["cum_kp"].astype(float)


def auc_metric(errors: np.ndarray, tau: float = 3.0, n: int = 400) -> float:
    e = np.clip(np.nan_to_num(np.asarray(errors, dtype=float), nan=1e6, posinf=1e6), 0.0, tau)
    ts = np.linspace(0.0, tau, n)
    recall = np.array([(e < t).mean() for t in ts])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(recall, ts) / tau)


def sequence_clustered_bootstrap_diff(
    df_method: pd.DataFrame,
    df_base: pd.DataFrame,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (obs_delta_pct, ci95_low_pct, ci95_high_pct) for Succ@3px clustered by seq."""
    merged = df_method[["seq", "k", "success"]].merge(
        df_base[["seq", "k", "success"]],
        on=["seq", "k"],
        suffixes=("_m", "_b"),
    )
    assert len(merged) == len(df_method), "Mismatch aligning method and baseline pairs"

    seq_groups = []
    for _, grp in merged.groupby("seq", sort=True):
        seq_groups.append((grp["success_m"].values, grp["success_b"].values))

    n_clusters = len(seq_groups)
    obs_delta = (merged["success_m"].mean() - merged["success_b"].mean()) * 100.0

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        m_vals = np.concatenate([seq_groups[i][0] for i in idx])
        b_vals = np.concatenate([seq_groups[i][1] for i in idx])
        deltas[r] = (m_vals.mean() - b_vals.mean()) * 100.0

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    return float(obs_delta), float(ci_low), float(ci_high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="lam0.05_step0")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--step-penalty", type=float, default=0.0)
    parser.add_argument("--sweep-dir", type=str, default="results/sweep")
    parser.add_argument(
        "--b4-csv",
        type=str,
        default="results/final/extra_analyses/b4_sweep_and_seed_summary.csv",
    )
    args = parser.parse_args()

    sweep_cfg_dir = Path(args.sweep_dir) / args.config
    dfs_method = []
    dfs_base = []

    for f_idx in (0, 1):
        raw_csv = sweep_cfg_dir / f"fold{f_idx}" / "test_pairs.csv"
        if not raw_csv.exists():
            raise FileNotFoundError(f"Missing evaluation file: {raw_csv}")
        df = pd.read_csv(raw_csv)
        df["cum_kp_corrected"] = ensure_cum_kp_corrected(df)
        corr_csv = raw_csv.with_name("test_pairs_corrected.csv")
        df.to_csv(corr_csv, index=False)
        print(f"Saved {corr_csv} ({len(df)} rows)")

        dfs_method.append(df[df["method"] == "Full AFM-RL (Strict STOP)"].copy())
        dfs_base.append(df[df["method"] == "ALIKED-500"].copy())

    df_m = pd.concat(dfs_method, ignore_index=True)
    df_b = pd.concat(dfs_base, ignore_index=True)
    assert len(df_m) == 230, f"Expected 230 pooled pairs, got {len(df_m)}"

    succ3 = float(df_m["success"].mean() * 100.0)
    auc3 = auc_metric(df_m["corner_err"].values, tau=3.0) * 100.0
    cum_kp_corr = float(df_m["cum_kp_corrected"].mean())
    stop1_pct = float((df_m["first_action"] == 3).mean() * 100.0)
    delta_succ, ci_lo, ci_hi = sequence_clustered_bootstrap_diff(df_m, df_b)

    print("\n=== Pooled Folds 0+1 (n=230) Summary ===")
    print(f"  Config:              {args.config}")
    print(f"  Succ@3px:            {succ3:.2f}%")
    print(f"  AUC@3px:             {auc3:.2f}")
    print(f"  Cum_KP corrected:    {cum_kp_corr:.2f}")
    print(f"  Step1_STOP %:        {stop1_pct:.2f}%")
    print(f"  Delta vs ALIKED-500: {delta_succ:+.2f} [{ci_lo:+.2f}, {ci_hi:+.2f}]")

    b4_path = Path(args.b4_csv)
    df_b4 = pd.read_csv(b4_path)
    mask = (df_b4["config"] == args.config) & (df_b4["n_seeds"] == 0)
    if mask.sum() == 0:
        mask = df_b4["config"] == args.config
    assert mask.sum() == 1, f"Expected 1 matching row in {b4_path} for {args.config}, found {mask.sum()}"

    df_b4.loc[mask, "run_status"] = "run (1 seed)"
    df_b4.loc[mask, "n_seeds"] = 1
    df_b4.loc[mask, "Succ@3px mean±std"] = f"{succ3:.2f} (1 seed)"
    df_b4.loc[mask, "AUC@3px mean±std"] = f"{auc3:.2f} (1 seed)"
    df_b4.loc[mask, "Cum_KP corrected"] = f"{cum_kp_corr:.2f}"
    df_b4.loc[mask, "Step1_STOP %"] = f"{stop1_pct:.2f}"
    df_b4.loc[mask, "delta vs ALIKED-500 with CI"] = f"{delta_succ:+.2f} [{ci_lo:+.2f}, {ci_hi:+.2f}]"
    df_b4.loc[mask, "source"] = f"results/sweep/{args.config}/fold{{0,1}}/test_pairs_corrected.csv (pooled n=230)"

    df_b4.to_csv(b4_path, index=False)
    print(f"\nUpdated {b4_path} cleanly.")


if __name__ == "__main__":
    main()
