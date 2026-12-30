"""
R4 Threshold Sweep (CSV-only, no inference/training/timing runs).

Sweeps every integer inlier threshold T from 0 to (max stage-1 inlier count + 1)
for both:
  (a) ALIKED-500 -> SIFT-4000
      Accuracy source: results/phase4b/megadepth_stage2a_priority_evaluations.csv
      Timing source:   results/final/timing_final/timing_per_pair.csv
  (b) ALIKED-500+LG -> ALIKED-2000+LG
      Accuracy source: results/r3_lightglue/lg_megadepth_pairs.csv
      Timing source:   results/r3_lightglue/timing_r3/timing_per_pair.csv

Outputs:
  1. results/r4_threshold_sweep/sweep.csv
  2. paper/images/fig_threshold_sweep.pdf
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import megadepth as md  # noqa: E402


def eval_inlier_cascade(
    inl1: np.ndarray,
    err1: np.ndarray,
    kp1: np.ndarray,
    inl2: np.ndarray,
    err2: np.ndarray,
    kp2: np.ndarray,
    threshold: np.ndarray | int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact rule copied from scripts/analyze_cascade_r3.py lines 31-44:
      escalate = inl1 < threshold
      use_stage2 = escalate & (inl2 > inl1)
      err = np.where(use_stage2, err2, err1)
      cum_kp = np.where(escalate, kp1 + kp2, kp1)
    Tie rule: strictly inl2 > inl1; ties (inl2 == inl1) keep Stage 1.
    """
    escalate = inl1 < threshold
    use_stage2 = escalate & (inl2 > inl1)
    err = np.where(use_stage2, err2, err1)
    cum_kp = np.where(escalate, kp1 + kp2, kp1)
    return err, cum_kp, escalate


def _est_post_strat_latency(
    t_inl1: np.ndarray,
    t_stop: np.ndarray,
    t_esc: np.ndarray,
    thresh_150: np.ndarray | int,
    p_esc_1500: float,
) -> tuple[float, float, float, int, int, str]:
    """
    Post-stratified latency estimate on the 150 timing pairs:
      (1 - p) * mean(stopped) + p * mean(escalated)
    where p is the escalation fraction across all 1,500 pairs at threshold T.
    If one group is empty on the 150 pairs when p is in (0, 1), falls back to
    the full 150-pair mean for that group; when p==0 returns mean(stopped),
    when p==1 returns mean(escalated).
    """
    esc_150 = t_inl1 < thresh_150
    n_stop = int((~esc_150).sum())
    n_esc = int(esc_150.sum())
    fallback = "none"

    if n_stop > 0:
        m_stop = float(t_stop[~esc_150].mean())
    else:
        m_stop = float(t_stop.mean())
        if p_esc_1500 < 1.0:
            fallback = "empty_stopped_used_full150"

    if n_esc > 0:
        m_esc = float(t_esc[esc_150].mean())
    else:
        m_esc = float(t_esc.mean())
        if p_esc_1500 > 0.0:
            fallback = "empty_escalated_used_full150"

    est = (1.0 - p_esc_1500) * m_stop + p_esc_1500 * m_esc
    return float(est), m_stop, m_esc, n_stop, n_esc, fallback


def _summarize_point(
    cascade_name: str,
    t_label: str,
    inl1: np.ndarray,
    err1: np.ndarray,
    kp1: np.ndarray,
    inl2: np.ndarray,
    err2: np.ndarray,
    kp2: np.ndarray,
    mask_0015: np.ndarray,
    mask_0022: np.ndarray,
    threshold: np.ndarray | int,
    t_inl1: np.ndarray,
    t_stop: np.ndarray,
    t_esc: np.ndarray,
    threshold_150: np.ndarray | int,
) -> dict:
    err, cum_kp, esc = eval_inlier_cascade(inl1, err1, kp1, inl2, err2, kp2, threshold)
    esc_frac = float(esc.mean())
    est_lat, m_stop, m_esc, n_stop, n_esc, fb = _est_post_strat_latency(
        t_inl1, t_stop, t_esc, threshold_150, esc_frac
    )
    auc10_all = float(md.pose_auc(err, (10,))[0] * 100.0)
    auc10_15 = float(md.pose_auc(err[mask_0015], (10,))[0] * 100.0)
    auc10_22 = float(md.pose_auc(err[mask_0022], (10,))[0] * 100.0)
    return {
        "cascade": cascade_name,
        "T": t_label,
        "n_pairs": int(len(err)),
        "succ_10deg_pct": float((err < 10.0).mean() * 100.0),
        "auc10": auc10_all,
        "esc_pct": esc_frac * 100.0,
        "cum_kp": float(cum_kp.mean()),
        "n_stop_150": n_stop,
        "n_esc_150": n_esc,
        "mean_stopped_150_ms": m_stop,
        "mean_escalated_150_ms": m_esc,
        "lat_fallback": fb,
        "est_mean_lat_ms": est_lat,
        "succ_10deg_pct_0015": float((err[mask_0015] < 10.0).mean() * 100.0),
        "auc10_0015": auc10_15,
        "esc_pct_0015": float(esc[mask_0015].mean() * 100.0),
        "cum_kp_0015": float(cum_kp[mask_0015].mean()),
        "succ_10deg_pct_0022": float((err[mask_0022] < 10.0).mean() * 100.0),
        "auc10_0022": auc10_22,
        "esc_pct_0022": float(esc[mask_0022].mean() * 100.0),
        "cum_kp_0022": float(cum_kp[mask_0022].mean()),
    }


def main() -> None:
    out_dir = ROOT / "results" / "r4_threshold_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = ROOT / "paper" / "images" / "fig_threshold_sweep.pdf"

    # ------------------------------------------------------------------
    # 1. Load accuracy CSVs (1,500 pairs each)
    # ------------------------------------------------------------------
    df_2a = pd.read_csv(ROOT / "results" / "phase4b" / "megadepth_stage2a_priority_evaluations.csv")
    a_s1 = df_2a[(df_2a["preset"] == "ALIKED") & (df_2a["N"] == 500)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    a_s2 = df_2a[(df_2a["preset"] == "SIFT") & (df_2a["N"] == 4000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    assert len(a_s1) == 1500 and len(a_s2) == 1500
    assert (a_s1[["fname", "i", "j"]].values == a_s2[["fname", "i", "j"]].values).all()

    a_m15 = a_s1["fname"].str.startswith("0015").to_numpy()
    a_m22 = a_s1["fname"].str.startswith("0022").to_numpy()
    a_inl1 = a_s1["n_inliers"].to_numpy(dtype=np.float64)
    a_err1 = a_s1["pose_err"].to_numpy(dtype=np.float64)
    a_kp1 = a_s1["actual_kp"].to_numpy(dtype=np.float64)
    a_inl2 = a_s2["n_inliers"].to_numpy(dtype=np.float64)
    a_err2 = a_s2["pose_err"].to_numpy(dtype=np.float64)
    a_kp2 = a_s2["actual_kp"].to_numpy(dtype=np.float64)

    df_lg = pd.read_csv(ROOT / "results" / "r3_lightglue" / "lg_megadepth_pairs.csv")
    b_s1 = df_lg[df_lg["method"] == "ALIKED-500+LG"].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    b_1k = df_lg[df_lg["method"] == "ALIKED-1000+LG"].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    b_s2 = df_lg[df_lg["method"] == "ALIKED-2000+LG"].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    assert len(b_s1) == 1500 and len(b_1k) == 1500 and len(b_s2) == 1500
    assert (b_s1[["fname", "i", "j"]].values == b_s2[["fname", "i", "j"]].values).all()

    b_m15 = (b_s1["scene"].astype(str) == "0015").to_numpy() | b_s1["fname"].str.startswith("0015").to_numpy()
    b_m22 = (b_s1["scene"].astype(str) == "0022").to_numpy() | b_s1["fname"].str.startswith("0022").to_numpy()
    b_inl1 = b_s1["n_inliers"].to_numpy(dtype=np.float64)
    b_err1 = b_s1["pose_err"].to_numpy(dtype=np.float64)
    b_kp1 = b_s1["actual_kp"].to_numpy(dtype=np.float64)
    b_inl2 = b_s2["n_inliers"].to_numpy(dtype=np.float64)
    b_err2 = b_s2["pose_err"].to_numpy(dtype=np.float64)
    b_kp2 = b_s2["actual_kp"].to_numpy(dtype=np.float64)

    # ------------------------------------------------------------------
    # 2. Load 150-pair timing CSVs & join each pair's own Stage-1 n_inliers
    # ------------------------------------------------------------------
    df_tf = pd.read_csv(ROOT / "results" / "final" / "timing_final" / "timing_per_pair.csv")
    tf_a5 = df_tf[df_tf["method"] == "ALIKED-500"][["pair_idx", "fname", "i", "j", "total_ms"]].rename(columns={"total_ms": "s1_ms"})
    tf_ab = df_tf[df_tf["method"] == "Always-Both"][["fname", "i", "j", "stage2_ms"]].rename(columns={"stage2_ms": "extra_s2_ms"})
    t_a = (
        tf_a5
        .merge(tf_ab, on=["fname", "i", "j"], how="inner")
        .merge(a_s1[["fname", "i", "j", "n_inliers"]], on=["fname", "i", "j"], how="inner")
        .sort_values("pair_idx")
        .reset_index(drop=True)
    )
    assert len(t_a) == 150 and not t_a.isna().any().any()
    t_a_inl1 = t_a["n_inliers"].to_numpy(dtype=np.float64)
    t_a_stop = t_a["s1_ms"].to_numpy(dtype=np.float64)
    t_a_esc = (t_a["s1_ms"] + t_a["extra_s2_ms"]).to_numpy(dtype=np.float64)
    t_a_m15 = t_a["fname"].str.startswith("0015").to_numpy()

    df_tlg = pd.read_csv(ROOT / "results" / "r3_lightglue" / "timing_r3" / "timing_per_pair.csv")
    tlg_5 = df_tlg[df_tlg["method"] == "ALIKED-500+LG"][["pair_idx", "fname", "i", "j", "total_ms"]].rename(columns={"total_ms": "s1_ms"})
    tlg_2 = df_tlg[df_tlg["method"] == "ALIKED-2000+LG"][["fname", "i", "j", "matching_ms", "ransac_pose_ms"]].copy()
    tlg_2["extra_s2_ms"] = tlg_2["matching_ms"] + tlg_2["ransac_pose_ms"]
    t_b = (
        tlg_5
        .merge(tlg_2[["fname", "i", "j", "extra_s2_ms"]], on=["fname", "i", "j"], how="inner")
        .merge(b_s1[["fname", "i", "j", "n_inliers"]], on=["fname", "i", "j"], how="inner")
        .sort_values("pair_idx")
        .reset_index(drop=True)
    )
    assert len(t_b) == 150 and not t_b.isna().any().any()
    t_b_inl1 = t_b["n_inliers"].to_numpy(dtype=np.float64)
    t_b_stop = t_b["s1_ms"].to_numpy(dtype=np.float64)
    t_b_esc = (t_b["s1_ms"] + t_b["extra_s2_ms"]).to_numpy(dtype=np.float64)
    t_b_m15 = t_b["fname"].str.startswith("0015").to_numpy()

    # Measured comparison latencies
    df_inl_sum = pd.read_csv(ROOT / "results" / "r3_inlier_cascade" / "timing" / "timing_summary.csv").set_index("method")
    df_lg_sum = pd.read_csv(ROOT / "results" / "r3_lightglue" / "timing_r3" / "timing_summary.csv").set_index("method")
    sub_clg = df_tlg[df_tlg["method"] == "Cascade LG (500->2000)"]

    # ------------------------------------------------------------------
    # 3. Pre-plotting verification checks
    # ------------------------------------------------------------------
    thresh_a_tuned = np.where(a_m15, 189.0, 144.0)
    thresh_a_tuned_150 = np.where(t_a_m15, 189.0, 144.0)
    pt_a = _summarize_point(
        "ALIKED-500 -> SIFT-4000", "189/144",
        a_inl1, a_err1, a_kp1, a_inl2, a_err2, a_kp2, a_m15, a_m22,
        thresh_a_tuned, t_a_inl1, t_a_stop, t_a_esc, thresh_a_tuned_150,
    )
    thresh_b_tuned = np.where(b_m15, 9.0, 96.0)
    thresh_b_tuned_150 = np.where(t_b_m15, 9.0, 96.0)
    pt_b = _summarize_point(
        "ALIKED-500+LG -> ALIKED-2000+LG", "9/96",
        b_inl1, b_err1, b_kp1, b_inl2, b_err2, b_kp2, b_m15, b_m22,
        thresh_b_tuned, t_b_inl1, t_b_stop, t_b_esc, thresh_b_tuned_150,
    )

    print("=== PRE-PLOT VERIFICATION CHECKS ===")
    print(f"(a) Tuned T=189/144: Succ@10 expected=82.33, got={pt_a['succ_10deg_pct']:.4f} | esc% expected=83.67, got={pt_a['esc_pct']:.4f}")
    print(f"(b) Tuned T=9/96:    Succ@10 expected=87.40, got={pt_b['succ_10deg_pct']:.4f} | esc% expected=21.33, got={pt_b['esc_pct']:.4f} | cum_kp expected=801.07, got={pt_b['cum_kp']:.4f}")

    if (
        abs(round(pt_a["succ_10deg_pct"], 2) - 82.33) > 1e-6
        or abs(round(pt_a["esc_pct"], 2) - 83.67) > 1e-6
        or abs(round(pt_b["succ_10deg_pct"], 2) - 87.40) > 1e-6
        or abs(round(pt_b["esc_pct"], 2) - 21.33) > 1e-6
        or abs(round(pt_b["cum_kp"], 2) - 801.07) > 1e-6
    ):
        raise RuntimeError("Pre-plotting verification check FAILED! Stopping before sweep/plot.")

    meas_a_mean = float(df_inl_sum.loc["Inlier Cascade (AL500->SI4k, T=189/144)", "mean_ms"])
    meas_a_ps = float(df_inl_sum.loc["Inlier Cascade (AL500->SI4k, T=189/144)", "post_strat_mean_ms"])
    meas_b_mean = float(df_lg_sum.loc["Cascade LG (500->2000)", "mean_ms"])
    p_esc_b = pt_b["esc_pct"] / 100.0
    m_stop_b = float(sub_clg[sub_clg["stage2_ran"] == False]["total_ms"].mean())
    m_esc_b = float(sub_clg[sub_clg["stage2_ran"] == True]["total_ms"].mean())
    meas_b_ps = (1.0 - p_esc_b) * m_stop_b + p_esc_b * m_esc_b

    print("\n=== PAIR-MATCHED POST-STRATIFIED ESTIMATE VS MEASURED AT TUNED POINTS ===")
    print(
        f"(a) AL500->SI4k (T=189/144): est_ps={pt_a['est_mean_lat_ms']:.2f} ms "
        f"[n_stop_150={pt_a['n_stop_150']}, mean_stop={pt_a['mean_stopped_150_ms']:.2f}; "
        f"n_esc_150={pt_a['n_esc_150']}, mean_esc={pt_a['mean_escalated_150_ms']:.2f}; p={pt_a['esc_pct']/100:.4f}] "
        f"vs measured post_strat={meas_a_ps:.2f} ms (raw mean={meas_a_mean:.2f} ms)"
    )
    print(
        f"(b) AL500+LG->2000+LG (T=9/96): est_ps={pt_b['est_mean_lat_ms']:.2f} ms "
        f"[n_stop_150={pt_b['n_stop_150']}, mean_stop={pt_b['mean_stopped_150_ms']:.2f}; "
        f"n_esc_150={pt_b['n_esc_150']}, mean_esc={pt_b['mean_escalated_150_ms']:.2f}; p={pt_b['esc_pct']/100:.4f}] "
        f"vs measured post_strat={meas_b_ps:.2f} ms (raw mean={meas_b_mean:.2f} ms)"
    )

    # ------------------------------------------------------------------
    # 4. Run full integer threshold sweep T = 0 .. max(inl1) + 1
    # ------------------------------------------------------------------
    rows = []
    max_t_a = int(np.max(a_inl1)) + 1
    for t in range(0, max_t_a + 1):
        rows.append(_summarize_point(
            "ALIKED-500 -> SIFT-4000", str(t),
            a_inl1, a_err1, a_kp1, a_inl2, a_err2, a_kp2, a_m15, a_m22,
            t, t_a_inl1, t_a_stop, t_a_esc, t,
        ))

    max_t_b = int(np.max(b_inl1)) + 1
    for t in range(0, max_t_b + 1):
        rows.append(_summarize_point(
            "ALIKED-500+LG -> ALIKED-2000+LG", str(t),
            b_inl1, b_err1, b_kp1, b_inl2, b_err2, b_kp2, b_m15, b_m22,
            t, t_b_inl1, t_b_stop, t_b_esc, t,
        ))

    df_sweep = pd.DataFrame(rows)
    sweep_csv = out_dir / "sweep.csv"
    df_sweep.to_csv(sweep_csv, index=False)
    print(f"\nSaved {sweep_csv} ({len(df_sweep)} rows: a=0..{max_t_a}, b=0..{max_t_b})")

    # Save concise R4 findings summary CSV for reproducibility and check_numbers.py
    l5_ms = float(df_lg_sum.loc["ALIKED-500+LG", "mean_ms"])
    l1_ms = float(df_lg_sum.loc["ALIKED-1000+LG", "mean_ms"])
    idx_esc_lg = sub_clg[sub_clg["stage2_ran"] == True]["pair_idx"].to_numpy()
    p5_sub = df_tlg[df_tlg["method"] == "ALIKED-500+LG"].set_index("pair_idx").loc[idx_esc_lg]
    c_sub_esc = sub_clg.set_index("pair_idx").loc[idx_esc_lg]
    extra_esc_tot = float((c_sub_esc["total_ms"] - p5_sub["total_ms"]).mean())
    extra_esc_ran = float((c_sub_esc["ransac_pose_ms"] - p5_sub["ransac_pose_ms"]).mean())

    summary_csv = out_dir / "r4_findings_summary.csv"
    pd.DataFrame([
        {"metric": "lg500_to_1000_gap_ms", "value": round(l1_ms - l5_ms, 2)},
        {"metric": "lg_cascade_esc_extra_total_ms", "value": round(extra_esc_tot, 2)},
        {"metric": "lg_cascade_esc_extra_ransac_ms", "value": round(extra_esc_ran, 2)},
        {"metric": "lg_breakeven_esc_pct", "value": round((l1_ms - l5_ms) / extra_esc_tot * 100.0, 2)},
        {"metric": "tuned_lg_est_ps_ms", "value": round(pt_b["est_mean_lat_ms"], 2)},
        {"metric": "tuned_lg_meas_ps_ms", "value": round(meas_b_ps, 2)},
        {"metric": "tuned_classical_est_ps_ms", "value": round(pt_a["est_mean_lat_ms"], 2)},
        {"metric": "tuned_classical_meas_ps_ms", "value": round(meas_a_ps, 2)},
    ]).to_csv(summary_csv, index=False)
    print(f"Saved {summary_csv}")

    fb_rows = df_sweep[df_sweep["lat_fallback"] != "none"]
    print(f"Fallback triggered on {len(fb_rows)} rows:")
    for fb_type, grp in fb_rows.groupby(["cascade", "lat_fallback"]):
        ts = grp["T"].tolist()
        print(f"  {fb_type}: {len(ts)} values -> {ts[:10]}{' ... ' + str(ts[-5:]) if len(ts) > 10 else ''}")

    # ------------------------------------------------------------------
    # 5. Fixed LightGlue reference points & Dominance Check
    # ------------------------------------------------------------------
    fixed_lg = [
        {
            "name": "ALIKED-500+LG",
            "succ": float((b_s1["pose_err"] < 10.0).mean() * 100.0),
            "lat": float(df_lg_sum.loc["ALIKED-500+LG", "mean_ms"]),
        },
        {
            "name": "ALIKED-1000+LG",
            "succ": float((b_1k["pose_err"] < 10.0).mean() * 100.0),
            "lat": float(df_lg_sum.loc["ALIKED-1000+LG", "mean_ms"]),
        },
        {
            "name": "ALIKED-2000+LG",
            "succ": float((b_s2["pose_err"] < 10.0).mean() * 100.0),
            "lat": float(df_lg_sum.loc["ALIKED-2000+LG", "mean_ms"]),
        },
    ]
    print("\n=== FIXED LIGHTGLUE POINTS ===")
    for f in fixed_lg:
        print(f"  {f['name']}: Succ@10={f['succ']:.2f}%, mean_ms={f['lat']:.2f}")

    # Check target: Succ@10 >= 88.60 AND latency <= 212.82
    target_hits = df_sweep[
        (df_sweep["succ_10deg_pct"] >= fixed_lg[1]["succ"] - 1e-9)
        & (df_sweep["est_mean_lat_ms"] <= fixed_lg[1]["lat"] + 1e-9)
    ]
    print(f"\nAny T with Succ@10 >= 88.60 AND latency <= 212.82: {len(target_hits)} hits")

    # Check any T NOT beaten on both accuracy AND latency by one of the three fixed LG points
    # Beaten means there exists a fixed point F with F.lat <= T.lat AND F.succ >= T.succ (strict in at least one, or >= on both)
    print("\n=== T VALUES NOT STRICTLY DOMINATED BY ANY OF THE 3 FIXED LG POINTS ===")
    for strict_mode, label in [
        ("strict_gt_in_one", "Not beaten (F.lat <= T.lat & F.succ >= T.succ & strictly better in >=1 metric)"),
        ("weak_ge_both", "Not matched-or-beaten (no F with F.lat <= T.lat & F.succ >= T.succ)"),
    ]:
        undom = []
        for _, r in df_sweep.iterrows():
            beaten = False
            for f in fixed_lg:
                if strict_mode == "strict_gt_in_one":
                    if f["lat"] <= r["est_mean_lat_ms"] + 1e-9 and f["succ"] >= r["succ_10deg_pct"] - 1e-9 and (
                        f["lat"] < r["est_mean_lat_ms"] - 1e-9 or f["succ"] > r["succ_10deg_pct"] + 1e-9
                    ):
                        beaten = True
                        break
                else:
                    if f["lat"] <= r["est_mean_lat_ms"] + 1e-9 and f["succ"] >= r["succ_10deg_pct"] - 1e-9:
                        beaten = True
                        break
            if not beaten:
                undom.append(r)
        print(f"  [{label}]: {len(undom)} points")
        for r in undom:
            print(f"    {r['cascade']} | T={r['T']} | Succ@10={r['succ_10deg_pct']:.4f}% | est_lat={r['est_mean_lat_ms']:.4f} ms | esc={r['esc_pct']:.2f}%")

    # ------------------------------------------------------------------
    # 6. Plot Succ@10 vs Estimated Mean Latency -> paper/images/fig_threshold_sweep.pdf
    # ------------------------------------------------------------------
    sub_a = df_sweep[df_sweep["cascade"] == "ALIKED-500 -> SIFT-4000"]
    sub_b = df_sweep[df_sweep["cascade"] == "ALIKED-500+LG -> ALIKED-2000+LG"]

    fig, ax = plt.subplots(figsize=(6.8, 4.7), dpi=300)
    ax.plot(
        sub_a["est_mean_lat_ms"], sub_a["succ_10deg_pct"],
        "-", color="#1f77b4", linewidth=2.0,
        label=r"Classical Cascade Sweep (estimated latency, $T=0\dots$" + f"{max_t_a})",
    )
    ax.plot(
        sub_b["est_mean_lat_ms"], sub_b["succ_10deg_pct"],
        "-", color="#ff7f0e", linewidth=2.0,
        label=r"LightGlue Cascade Sweep (estimated latency, $T=0\dots$" + f"{max_t_b})",
    )

    # Estimated tuned points on the curves
    ax.scatter(
        [pt_a["est_mean_lat_ms"]], [pt_a["succ_10deg_pct"]],
        marker="s", s=65, zorder=5, facecolor="white", edgecolor="#1f77b4", linewidth=1.6,
        label=f"Tuned Classical Est. (T=189/144: {pt_a['succ_10deg_pct']:.2f}%, {pt_a['est_mean_lat_ms']:.1f} ms)",
    )
    ax.scatter(
        [pt_b["est_mean_lat_ms"]], [pt_b["succ_10deg_pct"]],
        marker="D", s=65, zorder=5, facecolor="white", edgecolor="#ff7f0e", linewidth=1.6,
        label=f"Tuned LightGlue Est. (T=9/96: {pt_b['succ_10deg_pct']:.2f}%, {pt_b['est_mean_lat_ms']:.1f} ms)",
    )

    # Measured post-stratified points for both tuned cascades
    ax.plot(
        [pt_a["est_mean_lat_ms"], meas_a_ps],
        [pt_a["succ_10deg_pct"], pt_a["succ_10deg_pct"]],
        ":", color="#1f77b4", linewidth=1.2, zorder=4,
    )
    ax.scatter(
        [meas_a_ps], [pt_a["succ_10deg_pct"]],
        marker="s", s=75, zorder=6, color="#1f77b4", edgecolor="black",
        label=f"Tuned Classical Measured (post-strat.: {pt_a['succ_10deg_pct']:.2f}%, {meas_a_ps:.2f} ms)",
    )

    ax.plot(
        [pt_b["est_mean_lat_ms"], meas_b_ps],
        [pt_b["succ_10deg_pct"], pt_b["succ_10deg_pct"]],
        ":", color="#ff7f0e", linewidth=1.2, zorder=4,
    )
    ax.scatter(
        [meas_b_ps], [pt_b["succ_10deg_pct"]],
        marker="D", s=75, zorder=6, color="#ff7f0e", edgecolor="black",
        label=f"Tuned LightGlue Measured (post-strat.: {pt_b['succ_10deg_pct']:.2f}%, {meas_b_ps:.2f} ms)",
    )

    fixed_styles = [
        ("ALIKED-500+LG", "^", "#2ca02c", (-38, -22)),
        ("ALIKED-1000+LG", "*", "#d62728", (-10, 10)),
        ("ALIKED-2000+LG", "v", "#9467bd", (22, -26)),
    ]
    for f, (fname_l, mk, col, offset) in zip(fixed_lg, fixed_styles):
        msize = 170 if mk == "*" else 80
        ax.scatter(
            [f["lat"]], [f["succ"]],
            marker=mk, s=msize, zorder=7, color=col, edgecolor="black", linewidth=0.8,
            label=f"{fname_l} ({f['succ']:.2f}%, {f['lat']:.2f} ms)",
        )
        ax.annotate(
            f"{fname_l}\n({f['succ']:.2f}%, {f['lat']:.0f} ms)",
            xy=(f["lat"], f["succ"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.0,
            color=col,
            fontweight="bold",
        )

    ax.set_xlabel("Mean Latency (ms)")
    ax.set_ylabel("Pose Success Rate Succ@10° (%)")
    ax.set_title("Full Inlier Threshold Sweep ($T$): Accuracy vs. Latency")
    ax.set_xlim(145, 630)
    ax.set_ylim(75.0, 91.2)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.93, fontsize=6.6)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
