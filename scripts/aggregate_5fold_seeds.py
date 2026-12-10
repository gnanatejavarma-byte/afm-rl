"""
Self-contained 3-seed aggregation across HPatches folds for default config
(lam = 0.1, step_penalty = 0.01, obs_mode = proxy).

Combines:
  - Seed 0 (baseline fold seed): results/phase3/folds_pairs.csv
  - Seed 100 & Seed 200: results/sweep_seeds/lam0.1_step0.01/fold{f}_seed{100,200}/test_pairs.csv

Outputs:
  - Saves per-seed test_pairs_corrected.csv for each fold/seed
  - Computes 3-seed mean +/- std for Succ@3px, AUC@3px, Cum_KP corrected, Step1_STOP %
  - Computes 10,000-resample sequence-clustered bootstrap 95% CI of the 3-seed average
    vs. ALIKED-500 and ALIKED-1000
  - Writes results/final/extra_analyses/b7_5fold_3seed_summary.csv
  - If all 5 folds (0..4) are present, also appends/updates the 5-fold 3-seed row in
    results/final/extra_analyses/b4_sweep_and_seed_summary.csv
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from update_sweep_cell import auc_metric, ensure_cum_kp_corrected


def clustered_bootstrap_3seed_vs_baseline(
    seed_dfs: list[pd.DataFrame],
    df_base: pd.DataFrame,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Average per-pair success and corner_err-based AUC across 3 seeds, then bootstrap by seq."""
    base = df_base[["seq", "k", "success", "corner_err"]].rename(
        columns={"success": "succ_b", "corner_err": "err_b"}
    )
    merged = base.copy()
    for i, sdf in enumerate(seed_dfs):
        s_sub = sdf[["seq", "k", "success", "corner_err"]].rename(
            columns={"success": f"succ_{i}", "corner_err": f"err_{i}"}
        )
        merged = merged.merge(s_sub, on=["seq", "k"], how="inner")

    assert len(merged) == len(df_base), f"Pair alignment mismatch: {len(merged)} vs {len(df_base)}"
    succ_cols = [f"succ_{i}" for i in range(len(seed_dfs))]
    merged["succ_m_avg"] = merged[succ_cols].mean(axis=1)

    seq_groups = []
    for _, grp in merged.groupby("seq", sort=True):
        seq_groups.append((grp["succ_m_avg"].values, grp["succ_b"].values))

    n_clusters = len(seq_groups)
    obs_delta_succ = float((merged["succ_m_avg"].mean() - merged["succ_b"].mean()) * 100.0)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        m_vals = np.concatenate([seq_groups[j][0] for j in idx])
        b_vals = np.concatenate([seq_groups[j][1] for j in idx])
        deltas[r] = (m_vals.mean() - b_vals.mean()) * 100.0

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_succ": obs_delta_succ,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_pairs": len(merged),
        "n_clusters": n_clusters,
    }


def load_fold_seed_df(path: Path, fold: int, method: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["cum_kp_corrected"] = ensure_cum_kp_corrected(df)
    if path.name == "test_pairs.csv":
        corr_path = path.with_name(f"{path.stem}_corrected{path.suffix}")
        df.to_csv(corr_path, index=False)
    sub = df[(df["fold"] == fold) & (df["method"] == method)].copy()
    return sub


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-seeds-dir", type=str, default="results/sweep_seeds/lam0.1_step0.01")
    parser.add_argument("--phase3-csv", type=str, default="results/phase3/folds_pairs.csv")
    parser.add_argument("--out-csv", type=str, default="results/final/extra_analyses/b7_5fold_3seed_summary.csv")
    parser.add_argument("--b4-csv", type=str, default="results/final/extra_analyses/b4_sweep_and_seed_summary.csv")
    args = parser.parse_args()

    phase3_path = Path(args.phase3_csv)
    if not phase3_path.exists():
        raise FileNotFoundError(f"Missing baseline 5-fold CSV: {phase3_path}")

    seeds_root = Path(args.sweep_seeds_dir)
    available_folds = []
    for f in range(5):
        p100 = seeds_root / f"fold{f}_seed100" / "test_pairs.csv"
        p200 = seeds_root / f"fold{f}_seed200" / "test_pairs.csv"
        if p100.exists() and p200.exists():
            available_folds.append(f)

    if not available_folds:
        raise FileNotFoundError(
            f"No completed seed100+seed200 pairs found under {seeds_root}. "
            "Run training & benchmark_folds.py first."
        )

    print(f"Found 3-seed data (baseline + seed100 + seed200) for folds: {available_folds}")
    if available_folds != [0, 1, 2, 3, 4]:
        missing = [f for f in range(5) if f not in available_folds]
        print(f"NOTE: Folds {missing} do not yet have local seed100/seed200 CSVs; aggregating over folds {available_folds}.")

    df_p3 = pd.read_csv(phase3_path)
    df_p3["cum_kp_corrected"] = ensure_cum_kp_corrected(df_p3)

    seed_dfs_method = [[], [], []]  # [baseline, seed100, seed200]
    base_a500_list = []
    base_a1000_list = []

    for f in available_folds:
        seed_dfs_method[0].append(
            df_p3[(df_p3["fold"] == f) & (df_p3["method"] == "Full AFM-RL (Strict STOP)")].copy()
        )
        base_a500_list.append(
            df_p3[(df_p3["fold"] == f) & (df_p3["method"] == "ALIKED-500")].copy()
        )
        base_a1000_list.append(
            df_p3[(df_p3["fold"] == f) & (df_p3["method"] == "ALIKED-1000")].copy()
        )
        seed_dfs_method[1].append(
            load_fold_seed_df(seeds_root / f"fold{f}_seed100" / "test_pairs.csv", f, "Full AFM-RL (Strict STOP)")
        )
        seed_dfs_method[2].append(
            load_fold_seed_df(seeds_root / f"fold{f}_seed200" / "test_pairs.csv", f, "Full AFM-RL (Strict STOP)")
        )

    pooled_seeds = [pd.concat(lst, ignore_index=True) for lst in seed_dfs_method]
    pooled_a500 = pd.concat(base_a500_list, ignore_index=True)
    pooled_a1000 = pd.concat(base_a1000_list, ignore_index=True)

    seed_names = ["fold_seed", "seed100", "seed200"]
    per_seed_rows = []
    for s_name, sdf in zip(seed_names, pooled_seeds):
        succ3 = float(sdf["success"].mean() * 100.0)
        auc3 = auc_metric(sdf["corner_err"].values, tau=3.0) * 100.0
        cum_kp = float(sdf["cum_kp_corrected"].mean())
        stop1 = float((sdf["first_action"] == 3).mean() * 100.0)
        aliked_pct = float((sdf["preset"] == "ALIKED").mean() * 100.0)
        per_seed_rows.append({
            "scope": f"folds_{'_'.join(map(str, available_folds))}",
            "n_pairs": len(sdf),
            "seed": s_name,
            "succ_3px": succ3,
            "auc_3px": auc3,
            "cum_kp_corrected": cum_kp,
            "step1_stop_pct": stop1,
            "aliked_pick_pct": aliked_pct,
        })

    df_per_seed = pd.DataFrame(per_seed_rows)
    boot_a500 = clustered_bootstrap_3seed_vs_baseline(pooled_seeds, pooled_a500)
    boot_a1000 = (
        clustered_bootstrap_3seed_vs_baseline(pooled_seeds, pooled_a1000)
        if len(pooled_a1000) > 0
        else None
    )

    succ_mean, succ_std = df_per_seed["succ_3px"].mean(), df_per_seed["succ_3px"].std(ddof=1)
    auc_mean, auc_std = df_per_seed["auc_3px"].mean(), df_per_seed["auc_3px"].std(ddof=1)
    kp_mean, kp_std = df_per_seed["cum_kp_corrected"].mean(), df_per_seed["cum_kp_corrected"].std(ddof=1)
    stop_mean, stop_std = df_per_seed["step1_stop_pct"].mean(), df_per_seed["step1_stop_pct"].std(ddof=1)
    al_mean, al_std = df_per_seed["aliked_pick_pct"].mean(), df_per_seed["aliked_pick_pct"].std(ddof=1)

    print("\n=== 3-Seed Summary ===")
    print(df_per_seed.round(2).to_string(index=False))
    print(f"\n3-Seed Mean +/- Std (n={len(pooled_a500)} pairs, {boot_a500['n_clusters']} seq clusters):")
    print(f"  Succ@3px:            {succ_mean:.2f} +/- {succ_std:.2f}%")
    print(f"  AUC@3px:             {auc_mean:.2f} +/- {auc_std:.2f}")
    print(f"  Cum_KP corrected:    {kp_mean:.2f} +/- {kp_std:.2f}")
    print(f"  Step1_STOP %:        {stop_mean:.2f} +/- {stop_std:.2f}%")
    print(f"  ALIKED pick %:       {al_mean:.2f} +/- {al_std:.2f}%")
    print(f"  Delta vs ALIKED-500:  {boot_a500['delta_succ']:+.2f} [{boot_a500['ci_lo']:+.2f}, {boot_a500['ci_hi']:+.2f}]")
    if boot_a1000 is not None:
        print(f"  Delta vs ALIKED-1000: {boot_a1000['delta_succ']:+.2f} [{boot_a1000['ci_lo']:+.2f}, {boot_a1000['ci_hi']:+.2f}]")

    summary_out = Path(args.out_csv)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = per_seed_rows + [{
        "scope": f"folds_{'_'.join(map(str, available_folds))}",
        "n_pairs": len(pooled_a500),
        "seed": "3-seed_mean_std",
        "succ_3px": f"{succ_mean:.2f} ± {succ_std:.2f}",
        "auc_3px": f"{auc_mean:.2f} ± {auc_std:.2f}",
        "cum_kp_corrected": f"{kp_mean:.2f} ± {kp_std:.2f}",
        "step1_stop_pct": f"{stop_mean:.2f} ± {stop_std:.2f}",
        "aliked_pick_pct": f"{al_mean:.2f} ± {al_std:.2f}",
        "delta_vs_aliked500": f"{boot_a500['delta_succ']:+.2f} [{boot_a500['ci_lo']:+.2f}, {boot_a500['ci_hi']:+.2f}]",
        "delta_vs_aliked1000": (
            f"{boot_a1000['delta_succ']:+.2f} [{boot_a1000['ci_lo']:+.2f}, {boot_a1000['ci_hi']:+.2f}]"
            if boot_a1000 is not None
            else "N/A"
        ),
    }]
    pd.DataFrame(summary_rows).to_csv(summary_out, index=False)
    print(f"\nSaved {summary_out}")

    if available_folds == [0, 1, 2, 3, 4]:
        b4_path = Path(args.b4_csv)
        if b4_path.exists():
            df_b4 = pd.read_csv(b4_path)
            new_row = {
                "grid_cell": "lam=0.1, c_step=0.01",
                "run_status": "run (3 seeds)",
                "config": "lam0.1_step0.01 (3 seeds, 5-fold)",
                "lam": 0.1,
                "step_penalty": 0.01,
                "n_seeds": 3,
                "auc_definition": "pooled_folds_0_4_n580",
                "Succ@3px mean±std": f"{succ_mean:.2f} ± {succ_std:.2f}",
                "AUC@3px mean±std": f"{auc_mean:.2f} ± {auc_std:.2f}",
                "Cum_KP corrected": f"{kp_mean:.2f} ± {kp_std:.2f}",
                "Step1_STOP %": f"{stop_mean:.2f} ± {stop_std:.2f}",
                "delta vs ALIKED-500 with CI": f"{boot_a500['delta_succ']:+.2f} [{boot_a500['ci_lo']:+.2f}, {boot_a500['ci_hi']:+.2f}]",
                "source": "results/phase3/folds_pairs.csv + results/sweep_seeds/lam0.1_step0.01/ (5-fold n=580)",
            }
            mask = df_b4["config"] == new_row["config"]
            if mask.any():
                for k, v in new_row.items():
                    df_b4.loc[mask, k] = v
            else:
                df_b4 = pd.concat([df_b4, pd.DataFrame([new_row])], ignore_index=True)
            df_b4.to_csv(b4_path, index=False)
            print(f"Updated 5-fold 3-seed row in {b4_path}")


if __name__ == "__main__":
    main()
