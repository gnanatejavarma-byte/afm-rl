"""
R3-1 Step 2: Cross-scene inlier-count threshold selection, cascade evaluation, and
10,000-resample reference-image-clustered bootstrap CIs.

Applies the fixed rule:
  Smallest integer T >= 0 whose Succ@10 on the tuning scene is within 0.5 points
  of the escalation reference on that scene (ALIKED-2000+LG for LightGlue cascade;
  always-escalate keeping more inliers for ALIKED-500 -> SIFT-4000).
  On escalation, keep the stage with more RANSAC inliers; cumulative keypoints count both stages.

Inputs:
  - results/r3_lightglue/lg_megadepth_pairs.csv
  - results/phase4b/megadepth_stage2a_priority_evaluations.csv

Outputs:
  - results/r3_lightglue/r3_cascade_summary.csv
  - results/r3_lightglue/r3_cascade_bootstrap.csv
  - results/r3_lightglue/r3_cascade_pairs.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import megadepth as md  # noqa: E402


def eval_inlier_cascade(
    inl1: np.ndarray,
    err1: np.ndarray,
    kp1: np.ndarray,
    inl2: np.ndarray,
    err2: np.ndarray,
    kp2: np.ndarray,
    threshold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Escalate when inl1 < threshold; on escalation keep stage with more inliers."""
    escalate = inl1 < threshold
    use_stage2 = escalate & (inl2 > inl1)
    err = np.where(use_stage2, err2, err1)
    cum_kp = np.where(escalate, kp1 + kp2, kp1)
    return err, cum_kp, escalate


def select_threshold_cross_scene(
    inl1_tune: np.ndarray,
    err1_tune: np.ndarray,
    kp1_tune: np.ndarray,
    inl2_tune: np.ndarray,
    err2_tune: np.ndarray,
    kp2_tune: np.ndarray,
    ref_succ_tune: float,
    margin: float = 0.5,
) -> tuple[int | None, float]:
    """Smallest T >= 0 with tuning Succ@10 >= ref_succ_tune - margin."""
    max_t = int(np.max(inl1_tune)) + 2
    for t in range(0, max_t):
        err, _, _ = eval_inlier_cascade(inl1_tune, err1_tune, kp1_tune, inl2_tune, err2_tune, kp2_tune, t)
        succ = float((err < 10.0).mean() * 100.0)
        if succ >= ref_succ_tune - margin:
            return t, succ
    return None, float("nan")


def summarize_metrics(name: str, err: np.ndarray, cum_kp: np.ndarray, esc: np.ndarray | None = None) -> dict:
    auc5, auc10, auc20 = [x * 100.0 for x in md.pose_auc(err, (5, 10, 20))]
    return {
        "method": name,
        "n_pairs": len(err),
        "succ_10deg_pct": float((err < 10.0).mean() * 100.0),
        "auc5": auc5,
        "auc10": auc10,
        "auc20": auc20,
        "cum_kp": float(cum_kp.mean()),
        "esc_pct": float(esc.mean() * 100.0) if esc is not None else np.nan,
    }


def cluster_bootstrap(
    df_keys: pd.DataFrame,
    err_a: np.ndarray,
    kp_a: np.ndarray,
    err_b: np.ndarray,
    kp_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Reference-image (fname, i) clustered bootstrap of A minus B."""
    df_p = df_keys[["fname", "i", "j"]].copy()
    df_p["cluster_id"] = df_p.groupby(["fname", "i"]).ngroup()
    unique_clusters = df_p["cluster_id"].unique()
    n_clusters = len(unique_clusters)
    cluster_idx = [np.where(df_p["cluster_id"].values == c)[0] for c in unique_clusters]

    succ_a = (err_a < 10.0).astype(float)
    succ_b = (err_b < 10.0).astype(float)

    pt_dsucc = float(succ_a.mean() * 100.0 - succ_b.mean() * 100.0)
    pt_dauc10 = float((md.pose_auc(err_a, (10,))[0] - md.pose_auc(err_b, (10,))[0]) * 100.0)
    pt_dkp = float(kp_a.mean() - kp_b.mean())

    rng = np.random.RandomState(seed)
    sampled = rng.randint(0, n_clusters, size=(n_boot, n_clusters))
    dsucc = np.zeros(n_boot, dtype=float)
    dauc10 = np.zeros(n_boot, dtype=float)
    dkp = np.zeros(n_boot, dtype=float)

    for b in range(n_boot):
        idx = np.concatenate([cluster_idx[c] for c in sampled[b]])
        dsucc[b] = (succ_a[idx].mean() - succ_b[idx].mean()) * 100.0
        dauc10[b] = (md.pose_auc(err_a[idx], (10,))[0] - md.pose_auc(err_b[idx], (10,))[0]) * 100.0
        dkp[b] = kp_a[idx].mean() - kp_b[idx].mean()

    ci_succ = np.percentile(dsucc, [2.5, 97.5])
    ci_auc10 = np.percentile(dauc10, [2.5, 97.5])
    ci_kp = np.percentile(dkp, [2.5, 97.5])
    return {
        "delta_succ10_pct": pt_dsucc,
        "succ10_ci95_lo": float(ci_succ[0]),
        "succ10_ci95_hi": float(ci_succ[1]),
        "matches_accuracy_gt_neg1": bool(ci_succ[0] > -1.0),
        "delta_auc10": pt_dauc10,
        "auc10_ci95_lo": float(ci_auc10[0]),
        "auc10_ci95_hi": float(ci_auc10[1]),
        "delta_cum_kp": pt_dkp,
        "kp_ci95_lo": float(ci_kp[0]),
        "kp_ci95_hi": float(ci_kp[1]),
    }


def run_cross_scene_pipeline(
    label: str,
    df_keys: pd.DataFrame,
    inl1: np.ndarray,
    err1: np.ndarray,
    kp1: np.ndarray,
    inl2: np.ndarray,
    err2: np.ndarray,
    kp2: np.ndarray,
    ref_err: np.ndarray,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, int | None, int | None]:
    m0015 = df_keys["fname"].str.startswith("0015").to_numpy()
    m0022 = df_keys["fname"].str.startswith("0022").to_numpy()

    ref_succ_0015 = float((ref_err[m0015] < 10.0).mean() * 100.0)
    ref_succ_0022 = float((ref_err[m0022] < 10.0).mean() * 100.0)

    # Tune on 0022 -> apply to 0015; tune on 0015 -> apply to 0022
    t_for_0015, tune_succ_0022 = select_threshold_cross_scene(
        inl1[m0022], err1[m0022], kp1[m0022], inl2[m0022], err2[m0022], kp2[m0022], ref_succ_0022
    )
    t_for_0022, tune_succ_0015 = select_threshold_cross_scene(
        inl1[m0015], err1[m0015], kp1[m0015], inl2[m0015], err2[m0015], kp2[m0015], ref_succ_0015
    )

    print(f"\n[{label}] Cross-Scene Threshold Selection (rule: tuning Succ@10 >= ref - 0.5):")
    print(f"  Tune on 0022 (ref={ref_succ_0022:.2f}%) -> T_0015 = {t_for_0015} (tune Succ@10={tune_succ_0022:.2f}%)")
    print(f"  Tune on 0015 (ref={ref_succ_0015:.2f}%) -> T_0022 = {t_for_0022} (tune Succ@10={tune_succ_0015:.2f}%)")

    rows = []
    if t_for_0015 is None or t_for_0022 is None:
        print(f"  WARNING: No qualifying threshold T found for {label}!")
        return rows, np.zeros_like(err1), np.zeros_like(kp1), np.zeros(len(err1), dtype=bool), t_for_0015, t_for_0022

    err_0015, kp_0015, esc_0015 = eval_inlier_cascade(
        inl1[m0015], err1[m0015], kp1[m0015], inl2[m0015], err2[m0015], kp2[m0015], t_for_0015
    )
    err_0022, kp_0022, esc_0022 = eval_inlier_cascade(
        inl1[m0022], err1[m0022], kp1[m0022], inl2[m0022], err2[m0022], kp2[m0022], t_for_0022
    )

    err_all = np.empty_like(err1)
    kp_all = np.empty_like(kp1)
    esc_all = np.empty(len(err1), dtype=bool)
    err_all[m0015], kp_all[m0015], esc_all[m0015] = err_0015, kp_0015, esc_0015
    err_all[m0022], kp_all[m0022], esc_all[m0022] = err_0022, kp_0022, esc_0022

    r_0015 = summarize_metrics(f"{label} (Scene 0015, T={t_for_0015})", err_0015, kp_0015, esc_0015)
    r_0022 = summarize_metrics(f"{label} (Scene 0022, T={t_for_0022})", err_0022, kp_0022, esc_0022)
    r_all = summarize_metrics(f"{label} (Pooled, T={t_for_0015}/{t_for_0022})", err_all, kp_all, esc_all)
    rows.extend([r_0015, r_0022, r_all])
    return rows, err_all, kp_all, esc_all, t_for_0015, t_for_0022


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lg-pairs", type=str, default="results/r3_lightglue/lg_megadepth_pairs.csv")
    parser.add_argument("--base-pairs", type=str, default="results/phase4b/megadepth_stage2a_priority_evaluations.csv")
    parser.add_argument("--out-dir", type=str, default="results/r3_lightglue")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("R3-1 CASCADE THRESHOLD SELECTION & BOOTSTRAP ANALYSIS")
    print(f"  LG pairs:   {args.lg_pairs}")
    print(f"  Base pairs: {args.base_pairs}")
    print(f"  Bootstrap:  {args.n_boot} resamples (clustered by reference image)")
    print("=" * 72)

    df_lg = pd.read_csv(args.lg_pairs)
    df_500 = df_lg[df_lg["req_n_kp"] == 500].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_1000 = df_lg[df_lg["req_n_kp"] == 1000].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_2000 = df_lg[df_lg["req_n_kp"] == 2000].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    assert len(df_500) == len(df_1000) == len(df_2000), "Mismatch in LG budget row counts"

    summary_rows = [
        summarize_metrics("ALIKED-500+LG", df_500["pose_err"].values, df_500["actual_kp"].values),
        summarize_metrics("ALIKED-1000+LG", df_1000["pose_err"].values, df_1000["actual_kp"].values),
        summarize_metrics("ALIKED-2000+LG", df_2000["pose_err"].values, df_2000["actual_kp"].values),
    ]

    lg_rows, lg_err, lg_kp, lg_esc, t_lg_0015, t_lg_0022 = run_cross_scene_pipeline(
        "Cascade LG (500->2000)",
        df_500,
        df_500["n_inliers"].values,
        df_500["pose_err"].values,
        df_500["actual_kp"].values,
        df_2000["n_inliers"].values,
        df_2000["pose_err"].values,
        df_2000["actual_kp"].values,
        df_2000["pose_err"].values,
    )
    summary_rows.extend(lg_rows)

    boot_rows = []
    if len(lg_rows) > 0:
        b_res = cluster_bootstrap(
            df_500, lg_err, lg_kp, df_1000["pose_err"].values, df_1000["actual_kp"].values, n_boot=args.n_boot
        )
        b_res["comparison"] = f"Cascade LG (T={t_lg_0015}/{t_lg_0022}) vs ALIKED-1000+LG"
        boot_rows.append(b_res)

        df_casc_pairs = df_500[["fname", "i", "j", "scene"]].copy()
        df_casc_pairs["t_applied"] = np.where(df_casc_pairs["fname"].str.startswith("0015"), t_lg_0015, t_lg_0022)
        df_casc_pairs["escalated"] = lg_esc
        df_casc_pairs["pose_err"] = lg_err
        df_casc_pairs["cum_kp"] = lg_kp
        df_casc_pairs["succ_10deg"] = (lg_err < 10.0).astype(float)
        df_casc_pairs.to_csv(out_dir / "r3_cascade_pairs.csv", index=False)

    # Non-LightGlue inlier-count cascade: ALIKED-500 -> SIFT-4000, ref = always-escalate (keep more inliers)
    df_base = pd.read_csv(args.base_pairs)
    df_a500 = df_base[(df_base["preset"] == "ALIKED") & (df_base["N"] == 500)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_s4000 = df_base[(df_base["preset"] == "SIFT") & (df_base["N"] == 4000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    always_esc_err, always_esc_kp, _ = eval_inlier_cascade(
        df_a500["n_inliers"].values,
        df_a500["pose_err"].values,
        df_a500["actual_kp"].values,
        df_s4000["n_inliers"].values,
        df_s4000["pose_err"].values,
        df_s4000["actual_kp"].values,
        threshold=10**9,
    )
    summary_rows.append(summarize_metrics("Always-Escalate (AL500->SI4k, max inliers)", always_esc_err, always_esc_kp))
    non_lg_rows, _, _, _, _, _ = run_cross_scene_pipeline(
        "Cascade Non-LG (AL500->SI4k)",
        df_a500,
        df_a500["n_inliers"].values,
        df_a500["pose_err"].values,
        df_a500["actual_kp"].values,
        df_s4000["n_inliers"].values,
        df_s4000["pose_err"].values,
        df_s4000["actual_kp"].values,
        always_esc_err,
    )
    summary_rows.extend(non_lg_rows)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "r3_cascade_summary.csv", index=False)
    print("\n=== R3 CASCADE & BASELINE SUMMARY ===")
    print(df_sum.round(2).to_string(index=False))

    if boot_rows:
        df_boot = pd.DataFrame(boot_rows)
        df_boot.to_csv(out_dir / "r3_cascade_bootstrap.csv", index=False)
        print("\n=== BOOTSTRAP VS ALIKED-1000+LG (10,000 REF-IMAGE CLUSTERS) ===")
        print(df_boot.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
