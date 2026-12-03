import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, "src")
import megadepth as md  # noqa: E402

OUTPUT_DIR = Path("results/phase5b")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _calc_hpatches_auc(errors, tau, n=400):
    e = np.clip(np.nan_to_num(np.asarray(errors, dtype=float), nan=1e6, posinf=1e6), 0.0, tau)
    ts = np.linspace(0.0, tau, n)
    recall = np.array([(e < t).mean() for t in ts])
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(recall, ts) / tau) * 100.0


def _load_clean_timing_maps():
    """Load clean GPU+CPU latency tables from timing_final and timing_final_sift_extra."""
    df_t_main = pd.read_csv("results/final/timing_final/timing_summary.csv")
    df_t_sift = pd.read_csv("results/final/timing_final_sift_extra/timing_summary.csv")
    df_t_all = pd.concat([df_t_main, df_t_sift], ignore_index=True).set_index("method")

    df_deriv = pd.read_csv("results/final/timing_final/timing_derived.csv")
    post_strat = df_deriv[df_deriv["section"] == "post_stratified"].set_index("item")

    method_alias = {
        "SIFT-500": "SIFT-500",
        "SIFT-1000": "SIFT-1000",
        "SIFT-2000": "SIFT-2000",
        "SIFT-4000": "SIFT-4000",
        "ALIKED-500": "ALIKED-500",
        "ALIKED-1000": "ALIKED-1000",
        "AFM-RL v1 (Fixed, 5-Fold Mean)": "AFM-RL v1",
        "Cascade C4 (3-Stage Committed)": "Cascade C4 (fold-selected)",
        "Cascade (HPatches 5-Fold Inner-CV Selected Mean)": "Cascade C4 (fold-selected)",
        "Cascade C* (tau=0.40) [ALIKED-500 -> SIFT-4000]": "Cascade C6 (tau=0.40)",
        "(i) Always Both (ALIKED-500 + SIFT-4000, proxy pick)": "Always-Both",
    }

    mean_map, median_map, post_strat_map = {}, {}, {}
    for table_name, timing_key in method_alias.items():
        if timing_key in df_t_all.index:
            mean_map[table_name] = float(df_t_all.loc[timing_key, "mean_ms"])
            median_map[table_name] = float(df_t_all.loc[timing_key, "median_ms"])
        if timing_key in post_strat.index:
            post_strat_map[table_name] = float(post_strat.loc[timing_key, "value"])
    return mean_map, median_map, post_strat_map


def generate_complete_tables():
    print("=" * 70)
    print("SECTION E: GENERATING REPRODUCIBLE BENCHMARK TABLES (MEGADEPTH & HPATCHES)")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. MEGADEPTH BENCHMARK TABLE
    # -------------------------------------------------------------
    print("Generating MegaDepth complete results table from saved CSVs...")
    df2a = pd.read_csv("results/phase4b/megadepth_stage2a_priority_evaluations.csv")
    df2b = pd.read_csv("results/phase4b/megadepth_stage2b_secondary_evaluations.csv")
    df_all_configs = pd.concat([df2a, df2b], ignore_index=True)

    mean_lat_map, median_lat_map, post_strat_map = _load_clean_timing_maps()

    target_baselines = [
        ("SIFT", 500, 500),
        ("SIFT", 1000, 1000),
        ("SIFT", 2000, 2000),
        ("SIFT", 4000, 4000),
        ("ALIKED", 500, 500),
        ("ALIKED", 1000, 1000),
        ("ALIKED", 2000, 2000),
        ("ALIKED", 4000, 4000),
        ("XFeat", 500, 500),
        ("XFeat", 1000, 1000),
        ("XFeat", 2000, 2000),
        ("XFeat", 4000, 4000),
        ("ORB", 1000, 1000),
        ("ORB", 4000, 4000),
    ]

    md_rows = []
    for preset, n_val, req_n in target_baselines:
        sub = df_all_configs[(df_all_configs["preset"] == preset) & (df_all_configs["N"] == n_val)]
        if len(sub) == 0:
            continue
        errs = sub["pose_err"].values
        succ10 = float((errs < 10.0).mean() * 100.0)
        auc5, auc10, auc20 = [float(v * 100.0) for v in md.pose_auc(errs)]
        act_kp = float(sub["actual_kp"].mean())
        m_name = f"{preset}-{n_val}"

        md_rows.append({
            "Method": m_name,
            "Category": "Fixed Baseline",
            "Succ@10_deg": succ10,
            "AUC@5_deg": auc5,
            "AUC@10_deg": auc10,
            "AUC@20_deg": auc20,
            "Requested_N": float(req_n),
            "Actual_Cum_KP": act_kp,
            "Wallclock_Mean_ms": mean_lat_map.get(m_name, np.nan),
            "Wallclock_Median_ms": median_lat_map.get(m_name, np.nan),
            "Post_Stratified_Mean_ms": post_strat_map.get(m_name, np.nan),
        })

    # AFM-RL v1 (5-fold pooled fixed rerun)
    stage3_fixed_csv = OUTPUT_DIR / "megadepth_stage3_afm_rl_v1_fixed.csv"
    if stage3_fixed_csv.exists():
        df_v1 = pd.read_csv(stage3_fixed_csv)
        errs_v1 = df_v1["pose_err"].values
        auc5_v1, auc10_v1, auc20_v1 = [float(v * 100.0) for v in md.pose_auc(errs_v1)]
        m_name = "AFM-RL v1 (Fixed, 5-Fold Mean)"
        md_rows.append({
            "Method": m_name,
            "Category": "Adaptive RL Agent",
            "Succ@10_deg": float((errs_v1 < 10.0).mean() * 100.0),
            "AUC@5_deg": auc5_v1,
            "AUC@10_deg": auc10_v1,
            "AUC@20_deg": auc20_v1,
            "Requested_N": float(df_v1["final_requested_N"].mean()),
            "Actual_Cum_KP": float(df_v1["cumulative_actual_kp"].mean()),
            "Wallclock_Mean_ms": mean_lat_map.get(m_name, np.nan),
            "Wallclock_Median_ms": median_lat_map.get(m_name, np.nan),
            "Post_Stratified_Mean_ms": post_strat_map.get(m_name, np.nan),
        })

    # Cascade C4 (3-stage committed, tau=0.40) from c3_sensitivity_table_all_cascades.csv
    df_c3 = pd.read_csv("results/phase5b/c3_sensitivity_table_all_cascades.csv")
    c4_rows = df_c3[(df_c3["cascade"] == "C4") & (df_c3["tau"] == 0.40) & (df_c3["scene"].str.contains("Pooled"))]
    if len(c4_rows) > 0:
        row_c4 = c4_rows.iloc[0]
        m_name = "Cascade C4 (3-Stage Committed)"
        md_rows.append({
            "Method": m_name,
            "Category": "Label-Free Cascade",
            "Succ@10_deg": float(row_c4["succ10"]),
            "AUC@5_deg": float(row_c4["auc5"]),
            "AUC@10_deg": float(row_c4["auc10"]),
            "AUC@20_deg": float(row_c4["auc20"]),
            "Requested_N": float(row_c4["cum_actual_kp"]),
            "Actual_Cum_KP": float(row_c4["cum_actual_kp"]),
            "Wallclock_Mean_ms": mean_lat_map.get(m_name, np.nan),
            "Wallclock_Median_ms": median_lat_map.get(m_name, np.nan),
            "Post_Stratified_Mean_ms": post_strat_map.get(m_name, np.nan),
        })

    # Cascade C* (tau=0.40) [ALIKED-500 -> SIFT-4000]
    df_c_star = pd.read_csv("results/phase5/c_hpatches_preregistered_c_star.csv")
    row_c_star = df_c_star[df_c_star["split"] == "Pooled (All 1500)"].iloc[0]
    m_name_c6 = "Cascade C* (tau=0.40) [ALIKED-500 -> SIFT-4000]"
    md_rows.append({
        "Method": m_name_c6,
        "Category": "Label-Free Cascade",
        "Succ@10_deg": float(row_c_star["succ10"]),
        "AUC@5_deg": float(row_c_star["auc5"]),
        "AUC@10_deg": float(row_c_star["auc10"]),
        "AUC@20_deg": float(row_c_star["auc20"]),
        "Requested_N": float(row_c_star["cum_actual_kp"]),
        "Actual_Cum_KP": float(row_c_star["cum_actual_kp"]),
        "Wallclock_Mean_ms": mean_lat_map.get(m_name_c6, np.nan),
        "Wallclock_Median_ms": median_lat_map.get(m_name_c6, np.nan),
        "Post_Stratified_Mean_ms": post_strat_map.get(m_name_c6, np.nan),
    })

    # Fold-Selected Cascade Mean from c2_fold_selected_cascades_summary.csv
    c2_csv = OUTPUT_DIR / "c2_fold_selected_cascades_summary.csv"
    if c2_csv.exists():
        df_c2 = pd.read_csv(c2_csv)
        sub_pooled = df_c2[df_c2["scope"] == "Pooled (All 1500)"]
        m_name_fs = "Cascade (HPatches 5-Fold Inner-CV Selected Mean)"
        md_rows.append({
            "Method": m_name_fs,
            "Category": "Label-Free Cascade",
            "Succ@10_deg": float(sub_pooled["succ10"].mean()),
            "AUC@5_deg": float(sub_pooled["auc5"].mean()),
            "AUC@10_deg": float(sub_pooled["auc10"].mean()),
            "AUC@20_deg": float(sub_pooled["auc20"].mean()),
            "Requested_N": float(sub_pooled["cum_actual_kp"].mean()),
            "Actual_Cum_KP": float(sub_pooled["cum_actual_kp"].mean()),
            "Wallclock_Mean_ms": mean_lat_map.get(m_name_fs, np.nan),
            "Wallclock_Median_ms": median_lat_map.get(m_name_fs, np.nan),
            "Post_Stratified_Mean_ms": post_strat_map.get(m_name_fs, np.nan),
        })

    # Ablations (Always-Both, Oracle-of-Two)
    df_abl = pd.read_csv("results/phase5/d_ablations_summary.csv")
    for _, r_abl in df_abl[df_abl["scene"] == "Pooled"].iterrows():
        m_abl = str(r_abl["method"])
        if m_abl.startswith("(i)") or m_abl.startswith("(ii)"):
            md_rows.append({
                "Method": m_abl,
                "Category": "Ablation Control",
                "Succ@10_deg": float(r_abl["succ10"]),
                "AUC@5_deg": float(r_abl["auc5"]),
                "AUC@10_deg": float(r_abl["auc10"]),
                "AUC@20_deg": float(r_abl["auc20"]),
                "Requested_N": float(r_abl["cum_actual_kp"]),
                "Actual_Cum_KP": float(r_abl["cum_actual_kp"]),
                "Wallclock_Mean_ms": mean_lat_map.get(m_abl, np.nan),
                "Wallclock_Median_ms": median_lat_map.get(m_abl, np.nan),
                "Post_Stratified_Mean_ms": post_strat_map.get(m_abl, np.nan),
            })

    df_md_table = pd.DataFrame(md_rows)
    df_md_table.to_csv(OUTPUT_DIR / "table_megadepth_complete.csv", index=False)
    print("Saved results/phase5b/table_megadepth_complete.csv")

    # -------------------------------------------------------------
    # 2. HPATCHES BENCHMARK TABLE
    # -------------------------------------------------------------
    print("Generating HPatches complete results table from saved CSVs...")
    df_hp = pd.read_csv("results/phase3/folds_summary_table.csv")
    df_hp_abl = pd.read_csv("results/phase3/ablation_table.csv")
    df_hp_all = pd.concat([df_hp, df_hp_abl[~df_hp_abl["Method"].isin(df_hp["Method"])]], ignore_index=True)

    target_hp_methods = [
        "SIFT Fixed-500", "SIFT Fixed-1000", "SIFT Fixed-2000", "SIFT Fixed-4000",
        "ALIKED-500", "ALIKED+Fixed-4000",
        "XFeat-1000", "XFeat+Fixed-4000",
        "ORB+Fixed-4000",
        "SIFT+L2 (Strict STOP)", "ALIKED+L2",
        "L1 Preset + Fixed-500", "L1 Preset + Fixed-1000",
        "14-Preset Average + L2",
        "Full AFM-RL (Strict STOP)",
        "Best Fixed (Fold VAL)",
        "Oracle Preset Selection",
    ]

    hp_rows = []
    for m in target_hp_methods:
        sub = df_hp_all[df_hp_all["Method"] == m]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        hp_rows.append({
            "Method": m,
            "Succ@3px": float(r["Succ@3px"]),
            "AUC@1px": float(r["AUC@1px"]),
            "AUC@3px": float(r["AUC@3px"]),
            "AUC@5px": float(r["AUC@5px"]),
            "Final_KP": float(r["Final_KP"]),
            "Cum_KP": float(r["Cum_KP"]),
            "Mean_Steps": float(r["Mean_Steps"]),
            "Source_CSV": "results/phase3/ablation_table.csv" if m == "14-Preset Average + L2" else "results/phase3/folds_summary_table.csv",
        })

    # Add ALIKED-1000 from headroom_pairs.csv
    df_headroom = pd.read_csv("results/phase2c/headroom_pairs.csv")
    sub_a1k = df_headroom[(df_headroom["preset"] == "ALIKED") & (df_headroom["budget"] == 1000)]
    if len(sub_a1k) > 0:
        hp_rows.append({
            "Method": "ALIKED-1000",
            "Succ@3px": float(sub_a1k["success"].mean() * 100.0),
            "AUC@1px": _calc_hpatches_auc(sub_a1k["corner_err"].values, 1.0),
            "AUC@3px": _calc_hpatches_auc(sub_a1k["corner_err"].values, 3.0),
            "AUC@5px": _calc_hpatches_auc(sub_a1k["corner_err"].values, 5.0),
            "Final_KP": float(sub_a1k["n_kp"].mean()),
            "Cum_KP": float(sub_a1k["n_kp"].mean()),
            "Mean_Steps": 1.0,
            "Source_CSV": "results/phase2c/headroom_pairs.csv",
        })

    # Add HPatches Proxy-Guided Cascade: 3-permutation mean (headline) + perm0 (original match order)
    for casc_label, casc_path in [
        ("Proxy-Guided Cascade (3-Perm Mean)", "results/phase4/hpatches_v2_cascade_summary_robustness_3perm_mean.csv"),
        ("Proxy-Guided Cascade (Orig Match Order)", "results/phase4/hpatches_v2_cascade_summary_primary_seed0.csv"),
    ]:
        df_c = pd.read_csv(casc_path)
        rc = df_c[df_c["Fold"] == "Pooled (All 5 Folds)"].iloc[0]
        hp_rows.append({
            "Method": casc_label,
            "Succ@3px": float(rc["Success_%"]),
            "AUC@1px": np.nan,
            "AUC@3px": float(rc["AUC3_%"]),
            "AUC@5px": np.nan,
            "Final_KP": float(rc["Final_KP"]),
            "Cum_KP": float(rc["Cum_KP"]),
            "Mean_Steps": float(rc["Mean_Steps"]),
            "Source_CSV": casc_path,
        })

    df_hp_table = pd.DataFrame(hp_rows)
    df_hp_table.to_csv(OUTPUT_DIR / "table_hpatches_complete.csv", index=False)
    print("Saved results/phase5b/table_hpatches_complete.csv")

    print("\n=== MEGADEPTH TABLE PREVIEW ===")
    print(df_md_table[["Method", "Succ@10_deg", "AUC@10_deg", "Actual_Cum_KP", "Wallclock_Mean_ms", "Wallclock_Median_ms", "Post_Stratified_Mean_ms"]].to_string(index=False))

    print("\n=== HPATCHES TABLE PREVIEW ===")
    print(df_hp_table[["Method", "Succ@3px", "AUC@3px", "Cum_KP", "Mean_Steps"]].to_string(index=False))


if __name__ == "__main__":
    generate_complete_tables()
