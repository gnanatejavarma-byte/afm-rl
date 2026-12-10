"""
Aggregate Joint vs. Reverse-Curriculum training ablation on Folds 0 & 1 (n=230 pairs).
Compares:
  - Joint Training (15 alternating rounds, 150k L2 + 30k L1)
  - Reverse Curriculum (results/phase3/folds_pairs.csv, folds 0 & 1)
  - Fixed ALIKED-500 (from results/phase3/folds_pairs.csv, folds 0 & 1)
Saves results/final/extra_analyses/b8_joint_vs_curriculum.csv
"""

import argparse
from pathlib import Path
import pandas as pd

from update_sweep_cell import auc_metric, ensure_cum_kp_corrected, sequence_clustered_bootstrap_diff


def summarize(df: pd.DataFrame) -> dict:
    return {
        "n_pairs": len(df),
        "succ_3px": float(df["success"].mean() * 100.0),
        "auc_3px": auc_metric(df["corner_err"].values, tau=3.0) * 100.0,
        "cum_kp_corrected": float(df["cum_kp_corrected"].mean()),
        "step1_stop_pct": float((df["first_action"] == 3).mean() * 100.0) if (df["first_action"] >= 0).any() else 100.0,
        "aliked_pick_pct": float((df["preset"] == "ALIKED").mean() * 100.0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint-dir", type=str, default="results/joint")
    parser.add_argument("--phase3-csv", type=str, default="results/phase3/folds_pairs.csv")
    parser.add_argument("--out-csv", type=str, default="results/final/extra_analyses/b8_joint_vs_curriculum.csv")
    args = parser.parse_args()

    joint_dfs = []
    for f in (0, 1):
        p = Path(args.joint_dir) / f"fold{f}" / "test_pairs.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing joint eval CSV: {p}")
        df_j = pd.read_csv(p)
        df_j["cum_kp_corrected"] = ensure_cum_kp_corrected(df_j)
        df_j.to_csv(p.with_name("test_pairs_corrected.csv"), index=False)
        joint_dfs.append(df_j[df_j["method"] == "Full AFM-RL (Strict STOP)"].copy())

    df_joint = pd.concat(joint_dfs, ignore_index=True)

    df_p3 = pd.read_csv(args.phase3_csv)
    df_p3["cum_kp_corrected"] = ensure_cum_kp_corrected(df_p3)
    df_curr = df_p3[(df_p3["fold"].isin([0, 1])) & (df_p3["method"] == "Full AFM-RL (Strict STOP)")].copy()
    df_a500 = df_p3[(df_p3["fold"].isin([0, 1])) & (df_p3["method"] == "ALIKED-500")].copy()

    assert len(df_joint) == 230 and len(df_curr) == 230 and len(df_a500) == 230

    d_vs_curr, lo_c, hi_c = sequence_clustered_bootstrap_diff(df_joint, df_curr)
    d_vs_a500, lo_a, hi_a = sequence_clustered_bootstrap_diff(df_joint, df_a500)

    s_joint = summarize(df_joint)
    s_curr = summarize(df_curr)
    s_a500 = summarize(df_a500)

    s_joint["delta_succ_vs_curriculum"] = f"{d_vs_curr:+.2f} [{lo_c:+.2f}, {hi_c:+.2f}]"
    s_joint["delta_succ_vs_aliked500"] = f"{d_vs_a500:+.2f} [{lo_a:+.2f}, {hi_a:+.2f}]"
    s_curr["delta_succ_vs_curriculum"] = "0.00 [ref]"
    s_curr["delta_succ_vs_aliked500"] = f"{sequence_clustered_bootstrap_diff(df_curr, df_a500)[0]:+.2f} [{sequence_clustered_bootstrap_diff(df_curr, df_a500)[1]:+.2f}, {sequence_clustered_bootstrap_diff(df_curr, df_a500)[2]:+.2f}]"
    s_a500["delta_succ_vs_curriculum"] = "--"
    s_a500["delta_succ_vs_aliked500"] = "0.00 [ref]"

    rows = [
        {"training_regime": "Reverse Curriculum (Baseline)", **s_curr},
        {"training_regime": "Joint Training (Alternating 15x)", **s_joint},
        {"training_regime": "ALIKED-500 (Fixed Baseline)", **s_a500},
    ]
    out_df = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print("=== Joint vs. Reverse Curriculum (Folds 0-1, n=230) ===")
    print(out_df.round(2).to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
