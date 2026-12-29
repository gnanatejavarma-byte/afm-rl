import ast
import os
from pathlib import Path

# Ensure writable matplotlib cache
mpl_cache = Path("results/final/mpl_cache")
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_cache.resolve())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_IMAGES_DIR = Path("paper/images")
OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
FINAL_DIR = Path("results/final")

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 11,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "figure.autolayout": True,
})


def _parse_ci_bounds(ci_str):
    cleaned = str(ci_str).replace("[", "").replace("]", "").replace("%", "")
    lo_s, hi_s = [s.strip() for s in cleaned.split(",")]
    return float(lo_s), float(hi_s)


def make_all_figures():
    print("Loading regenerated CSV sources...")
    df_res = pd.read_csv("results/final/all_results_v2.csv")
    df_p15 = pd.read_csv("results/phase3/primary_comparisons_P1_P5.csv").set_index("Label")
    df_hp_l1 = pd.read_csv("results/phase3/level1_selection_stats.csv").set_index("Fold")
    df_md_a4 = pd.read_csv("results/phase5b/a4_stage3_fixed_summary.csv").set_index("scope")
    df_md_boot = pd.read_csv("results/final/a1_bootstrap_comparisons_fixed.csv").set_index("comparison")
    df_c_star = pd.read_csv("results/phase5/c_hpatches_preregistered_c_star.csv")

    def get_val(table, row, col):
        sub = df_res[(df_res["table"] == table) & (df_res["row"] == row) & (df_res["column"] == col)]
        if len(sub) == 0:
            raise KeyError(f"Missing key in all_results_v2: table={table}, row={row}, col={col}")
        return sub.iloc[0]["value"]

    # =========================================================================
    # FIG 5: HPatches Pareto Frontier
    # =========================================================================
    print("Generating Figure 5: Pareto frontier on HPatches...")
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)

    sift_names = ["SIFT-500", "SIFT-1000", "SIFT-2000", "SIFT-4000"]
    df_sift = pd.DataFrame([
        {
            "Method": name,
            "Cum_KP": float(get_val("T1_HPatches_Main", name, "cum_kp")),
            "Succ@3px": float(get_val("T1_HPatches_Main", name, "succ_3px_pct")),
        }
        for name in sift_names
    ])
    ax.plot(df_sift["Cum_KP"], df_sift["Succ@3px"], "o--", color="#1f77b4", label="SIFT (500-4000)", alpha=0.85)

    al_names = ["ALIKED-500", "ALIKED-1000"]
    df_al = pd.DataFrame([
        {
            "Method": name,
            "Cum_KP": float(get_val("T1_HPatches_Main", name, "cum_kp")),
            "Succ@3px": float(get_val("T1_HPatches_Main", name, "succ_3px_pct")),
        }
        for name in al_names
    ])
    ax.plot(df_al["Cum_KP"], df_al["Succ@3px"], "s--", color="#2ca02c", label="ALIKED (500-1000)", markersize=7, alpha=0.85)

    xf1k_kp = float(get_val("T1_HPatches_Main", "XFeat-1000", "cum_kp"))
    xf1k_succ = float(get_val("T1_HPatches_Main", "XFeat-1000", "succ_3px_pct"))
    ax.plot([xf1k_kp], [xf1k_succ], "d", color="#9467bd", label=f"XFeat-1000 ({xf1k_succ:.2f}%)", markersize=7)

    afm_kp = float(get_val("T1_HPatches_Main", "Full AFM-RL v1 (Strict STOP)", "cum_kp"))
    afm_succ = float(get_val("T1_HPatches_Main", "Full AFM-RL v1 (Strict STOP)", "succ_3px_pct"))
    p1_row = df_p15.loc["P1 (Best Fixed on Fold VAL)"]
    p1_lo, p1_hi = _parse_ci_bounds(p1_row["Succ_95%_CI"])
    afm_ci_low = float(p1_row["Base_Succ_%"]) + p1_lo
    afm_ci_high = float(p1_row["Base_Succ_%"]) + p1_hi
    ax.errorbar(
        [afm_kp], [afm_succ],
        yerr=[[afm_succ - afm_ci_low], [afm_ci_high - afm_succ]],
        fmt="*", color="#d62728", markersize=12,
        label=f"Full AFM-RL v1 ({afm_succ:.2f}%)", capsize=4, elinewidth=1.5,
    )

    bf_kp = float(get_val("T1_HPatches_Main", "Best Fixed (Fold VAL)", "cum_kp"))
    bf_succ = float(get_val("T1_HPatches_Main", "Best Fixed (Fold VAL)", "succ_3px_pct"))
    ax.plot([bf_kp], [bf_succ], "P", color="#ff7f0e", markersize=9, label=f"Best Fixed (VAL, {bf_succ:.2f}%)")

    orc_kp = float(get_val("T1_HPatches_Main", "Oracle Preset Selection*", "cum_kp"))
    orc_succ = float(get_val("T1_HPatches_Main", "Oracle Preset Selection*", "succ_3px_pct"))
    ax.plot([orc_kp], [orc_succ], "X", color="#8c564b", markersize=9, label=f"Oracle Preset Selection* ({orc_succ:.2f}%)")

    casc_3p_kp = float(get_val("T1_HPatches_Main", "Proxy-Guided Cascade (3-Perm Mean, Headline)", "cum_kp"))
    casc_3p_succ = float(get_val("T1_HPatches_Main", "Proxy-Guided Cascade (3-Perm Mean, Headline)", "succ_3px_pct"))
    ax.plot([casc_3p_kp], [casc_3p_succ], "D", color="#e377c2", markersize=8, label=f"Proxy-Guided Cascade (3-Perm Mean, {casc_3p_succ:.2f}%)")

    casc_p0_kp = float(get_val("T1_HPatches_Main", "Proxy-Guided Cascade (Orig Match Order, perm0)", "cum_kp"))
    casc_p0_succ = float(get_val("T1_HPatches_Main", "Proxy-Guided Cascade (Orig Match Order, perm0)", "succ_3px_pct"))
    ax.plot([casc_p0_kp], [casc_p0_succ], "^", color="#17becf", markersize=8, label=f"Proxy-Guided Cascade (Orig Order, {casc_p0_succ:.2f}%)")

    inl_3p_kp = float(get_val("T1_HPatches_Main", "Inlier-Count Cascade (3-Perm Mean, T in {0,1})", "cum_kp"))
    inl_3p_succ = float(get_val("T1_HPatches_Main", "Inlier-Count Cascade (3-Perm Mean, T in {0,1})", "succ_3px_pct"))
    ax.plot([inl_3p_kp], [inl_3p_succ], "p", color="#bcbd22", markersize=8, label=f"Inlier-Count Cascade (3-Perm Mean, {inl_3p_succ:.2f}%)")

    inl_p0_kp = float(get_val("T1_HPatches_Main", "Inlier-Count Cascade (Orig. Order, T in {0,1})", "cum_kp"))
    inl_p0_succ = float(get_val("T1_HPatches_Main", "Inlier-Count Cascade (Orig. Order, T in {0,1})", "succ_3px_pct"))
    ax.plot([inl_p0_kp], [inl_p0_succ], "h", color="#7f7f7f", markersize=8, label=f"Inlier-Count Cascade (Orig Order, {inl_p0_succ:.2f}%)")

    lg500_hp_kp = float(get_val("T1_HPatches_Main", "ALIKED-500 + LightGlue (CPU acc. only)", "cum_kp"))
    lg500_hp_succ = float(get_val("T1_HPatches_Main", "ALIKED-500 + LightGlue (CPU acc. only)", "succ_3px_pct"))
    lg1000_hp_kp = float(get_val("T1_HPatches_Main", "ALIKED-1000 + LightGlue (CPU acc. only)", "cum_kp"))
    lg1000_hp_succ = float(get_val("T1_HPatches_Main", "ALIKED-1000 + LightGlue (CPU acc. only)", "succ_3px_pct"))
    ax.plot([lg500_hp_kp, lg1000_hp_kp], [lg500_hp_succ, lg1000_hp_succ], "*-", color="#e41a1c", markersize=9, linewidth=1.3, label=f"ALIKED-500/1000+LG (CPU, {lg1000_hp_succ:.2f}%)")

    ax.set_xlabel("Cumulative Keypoints Evaluated ($K_{cum}$)")
    ax.set_ylabel("Success Rate (Succ@3px, %)")
    ax.set_title("HPatches Pareto Frontier: Success vs. Cumulative Keypoints")
    ax.set_xlim(min(df_sift["Cum_KP"].min(), df_al["Cum_KP"].min()) * 0.4, df_sift["Cum_KP"].max() * 1.15)
    ax.set_ylim(min(df_sift["Succ@3px"].min(), xf1k_succ) - 10.0, orc_succ + 3.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=6.8)
    fig.savefig(OUTPUT_IMAGES_DIR / "fig_pareto_hpatches.pdf", bbox_inches="tight")
    plt.close(fig)

    df_f5 = pd.DataFrame([
        *df_sift.to_dict("records"),
        *df_al.to_dict("records"),
        {"Method": "XFeat-1000", "Cum_KP": xf1k_kp, "Succ@3px": xf1k_succ},
        {"Method": "Full AFM-RL v1", "Cum_KP": afm_kp, "Succ@3px": afm_succ, "CI_low": afm_ci_low, "CI_high": afm_ci_high},
        {"Method": "Best Fixed (VAL)", "Cum_KP": bf_kp, "Succ@3px": bf_succ},
        {"Method": "Oracle Preset Selection*", "Cum_KP": orc_kp, "Succ@3px": orc_succ},
        {"Method": "Proxy-Guided Cascade (3-Perm Mean)", "Cum_KP": casc_3p_kp, "Succ@3px": casc_3p_succ},
        {"Method": "Proxy-Guided Cascade (Orig Match Order, perm0)", "Cum_KP": casc_p0_kp, "Succ@3px": casc_p0_succ},
        {"Method": "Inlier-Count Cascade (3-Perm Mean, T in {0,1})", "Cum_KP": inl_3p_kp, "Succ@3px": inl_3p_succ},
        {"Method": "Inlier-Count Cascade (Orig Order, T in {0,1})", "Cum_KP": inl_p0_kp, "Succ@3px": inl_p0_succ},
        {"Method": "ALIKED-500 + LightGlue (CPU)", "Cum_KP": lg500_hp_kp, "Succ@3px": lg500_hp_succ},
        {"Method": "ALIKED-1000 + LightGlue (CPU)", "Cum_KP": lg1000_hp_kp, "Succ@3px": lg1000_hp_succ},
    ])
    df_f5.to_csv(FINAL_DIR / "figure_data_pareto_hpatches.csv", index=False)

    # =========================================================================
    # FIG 6: MegaDepth-1500 Pareto Frontier
    # =========================================================================
    print("Generating Figure 6: Pareto frontier on MegaDepth...")
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)

    md_sift_names = ["SIFT-500", "SIFT-1000", "SIFT-2000", "SIFT-4000"]
    md_sift_kp = [float(get_val("T2_MegaDepth_Main", k, "cum_actual_kp")) for k in md_sift_names]
    md_sift_auc = [float(get_val("T2_MegaDepth_Main", k, "auc_10_deg")) for k in md_sift_names]
    ax.plot(md_sift_kp, md_sift_auc, "o--", color="#1f77b4", label="SIFT (500-4000)", alpha=0.85)

    md_aliked_names = ["ALIKED-500", "ALIKED-1000"]
    md_aliked_kp = [float(get_val("T2_MegaDepth_Main", k, "cum_actual_kp")) for k in md_aliked_names]
    md_aliked_auc = [float(get_val("T2_MegaDepth_Main", k, "auc_10_deg")) for k in md_aliked_names]
    ax.plot(md_aliked_kp, md_aliked_auc, "s--", color="#2ca02c", label="ALIKED (500-1000)", alpha=0.85)

    afm_md_kp = float(get_val("T2_MegaDepth_Main", "AFM-RL v1 (Fixed Rerun)", "cum_actual_kp"))
    afm_md_auc = float(get_val("T2_MegaDepth_Main", "AFM-RL v1 (Fixed Rerun)", "auc_10_deg"))
    b_afm_al500 = df_md_boot.loc["AFM-RL v1 (fixed) vs ALIKED-500"]
    afm_ci_low = float(b_afm_al500["baseline_auc10"]) + float(b_afm_al500["delta_auc10_ci95_low"])
    afm_ci_high = float(b_afm_al500["baseline_auc10"]) + float(b_afm_al500["delta_auc10_ci95_high"])
    ax.errorbar(
        [afm_md_kp], [afm_md_auc],
        yerr=[[afm_md_auc - afm_ci_low], [afm_ci_high - afm_md_auc]],
        fmt="*", color="#d62728", markersize=12,
        label=f"AFM-RL v1 (Fixed, {afm_md_auc:.2f})", capsize=4, elinewidth=1.5,
    )

    c4_kp = float(get_val("T2_MegaDepth_Main", "Cascade C4 (3-Stage Committed)", "cum_actual_kp"))
    c4_auc = float(get_val("T2_MegaDepth_Main", "Cascade C4 (3-Stage Committed)", "auc_10_deg"))
    ax.plot([c4_kp], [c4_auc], "^", color="#ff7f0e", markersize=9, label=f"Cascade C4 (Committed, {c4_auc:.2f})")

    fs_kp = float(get_val("T2_MegaDepth_Main", "Fold-Selected Cascade (Mean over 5 Folds)", "cum_actual_kp"))
    fs_auc = float(get_val("T2_MegaDepth_Main", "Fold-Selected Cascade (Mean over 5 Folds)", "auc_10_deg"))
    ax.plot([fs_kp], [fs_auc], "v", color="#8c564b", markersize=9, label=f"Fold-Selected Cascade ({fs_auc:.2f})")

    c6_kp = float(get_val("T2_MegaDepth_Main", "Cascade C6 (tau=0.40, Post-hoc)", "cum_actual_kp"))
    c6_auc = float(get_val("T2_MegaDepth_Main", "Cascade C6 (tau=0.40, Post-hoc)", "auc_10_deg"))
    c6_perm_std = float(get_val("T3_Cascade_Results", "Cascade C6 (tau=0.40) Permutation Std", "auc_10_deg"))
    ax.errorbar(
        [c6_kp], [c6_auc], yerr=[c6_perm_std],
        fmt="D", color="#9467bd", markersize=9,
        label=f"Cascade C6 (tau=0.40, {c6_auc:.2f})", capsize=4, elinewidth=1.5,
    )

    prim_md_kp = float(get_val("T2_MegaDepth_Main", "Inlier Cascade (AL500->SI4k, T=189/144)", "cum_actual_kp"))
    prim_md_auc = float(get_val("T2_MegaDepth_Main", "Inlier Cascade (AL500->SI4k, T=189/144)", "auc_10_deg"))
    ax.plot([prim_md_kp], [prim_md_auc], "P", color="#bcbd22", markersize=9, label=f"Inlier Cascade (T=189/144, {prim_md_auc:.2f})")

    lg_md_names = ["ALIKED-500 + LightGlue", "ALIKED-1000 + LightGlue", "ALIKED-2000 + LightGlue"]
    lg_md_kp = [float(get_val("T2_MegaDepth_Main", k, "cum_actual_kp")) for k in lg_md_names]
    lg_md_auc = [float(get_val("T2_MegaDepth_Main", k, "auc_10_deg")) for k in lg_md_names]
    ax.plot(lg_md_kp, lg_md_auc, "*-", color="#e41a1c", markersize=9, linewidth=1.3, label=f"ALIKED-500/1k/2k+LG (max {max(lg_md_auc):.2f})")

    clg_md_kp = float(get_val("T2_MegaDepth_Main", "Cascade LG (500->2000, T=9/96)", "cum_actual_kp"))
    clg_md_auc = float(get_val("T2_MegaDepth_Main", "Cascade LG (500->2000, T=9/96)", "auc_10_deg"))
    ax.plot([clg_md_kp], [clg_md_auc], "X", color="#17becf", markersize=8, label=f"Cascade LG (500->2000, {clg_md_auc:.2f})")

    ax.set_xlabel("Cumulative Keypoints Evaluated ($K_{cum}$)")
    ax.set_ylabel("Pose Accuracy (AUC@10°)")
    ax.set_title("MegaDepth-1500 Pareto Frontier: AUC@10° vs. Keypoints")
    ax.set_xlim(min(md_aliked_kp) * 0.4, max(max(md_sift_kp), prim_md_kp) * 1.1)
    ax.set_ylim(min(md_sift_auc) - 3.0, max(lg_md_auc) + 4.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=6.8)
    fig.savefig(OUTPUT_IMAGES_DIR / "fig_pareto_megadepth.pdf", bbox_inches="tight")
    plt.close(fig)

    df_f6 = pd.DataFrame([
        *[{"Method": name, "Cum_KP": kp, "AUC@10": auc_v} for name, kp, auc_v in zip(md_sift_names, md_sift_kp, md_sift_auc)],
        *[{"Method": name, "Cum_KP": kp, "AUC@10": auc_v} for name, kp, auc_v in zip(md_aliked_names, md_aliked_kp, md_aliked_auc)],
        {"Method": "AFM-RL v1 (Fixed)", "Cum_KP": afm_md_kp, "AUC@10": afm_md_auc, "CI_low": afm_ci_low, "CI_high": afm_ci_high},
        {"Method": "Cascade C4 (Committed)", "Cum_KP": c4_kp, "AUC@10": c4_auc},
        {"Method": "Fold-Selected Cascade (Mean over 5 Folds)", "Cum_KP": fs_kp, "AUC@10": fs_auc},
        {"Method": "Cascade C6 (tau=0.40)", "Cum_KP": c6_kp, "AUC@10": c6_auc, "Perm_std": c6_perm_std},
        {"Method": "Inlier Cascade (AL500->SI4k, T=189/144)", "Cum_KP": prim_md_kp, "AUC@10": prim_md_auc},
        *[{"Method": name, "Cum_KP": kp, "AUC@10": auc_v} for name, kp, auc_v in zip(lg_md_names, lg_md_kp, lg_md_auc)],
        {"Method": "Cascade LG (500->2000, T=9/96)", "Cum_KP": clg_md_kp, "AUC@10": clg_md_auc},
    ])
    df_f6.to_csv(FINAL_DIR / "figure_data_pareto_megadepth.csv", index=False)

    # =========================================================================
    # FIG 3: Cascade Stages (Early-Exit vs Escalation Rates)
    # =========================================================================
    print("Generating Figure 3: Cascade stage stop vs escalation percentages...")
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=300)

    stage_specs = [
        ("Cascade C6\n(AL500->SI4k)", "Cascade C6 (tau=0.40) Original"),
        ("Cascade C4\n(Folds 0,2,3)", "MegaDepth Fold 0 Selected"),
        ("Cascade C4\n(Fold 1,\ntau=0.45)", "MegaDepth Fold 1 Selected"),
        ("Cascade C2\n(Fold 4)", "MegaDepth Fold 4 Selected"),
        ("Inlier Count\nPost-hoc\n(58.18/64)", "Control: Inlier-Only (Cross-Scene) [Overall]"),
        ("Inlier Count\nFixed\n(T=125)", "Control: Inlier-Only (Fixed 125) [Overall]"),
    ]
    cascades = [lbl for lbl, _ in stage_specs]
    step1_stops = [float(get_val("T3_Cascade_Results", row_key, "step1_stop_rate")) for _, row_key in stage_specs]
    r3_casc_path = Path("results/r3_lightglue/r3_cascade_summary.csv")
    if r3_casc_path.exists():
        df_r3c = pd.read_csv(r3_casc_path)
        sub_p = df_r3c[df_r3c["method"].str.startswith("Cascade Non-LG (AL500->SI4k) (Pooled")]
        if len(sub_p) > 0:
            cascades.insert(4, "Inlier Count\nPrimary\n(T=189/144)")
            step1_stops.insert(4, 100.0 - float(sub_p.iloc[0]["esc_pct"]))
    escalations = [100.0 - s for s in step1_stops]

    x = np.arange(len(cascades))
    width = 0.56
    ax.bar(x, step1_stops, width, label="Stage 1 Stop Rate (Early Exit)", color="#2ca02c", alpha=0.85)
    ax.bar(x, escalations, width, bottom=step1_stops, label="Escalation Rate (Stage 2+)", color="#d62728", alpha=0.85)

    for i in range(len(cascades)):
        ax.text(x[i], step1_stops[i] / 2.0, f"{step1_stops[i]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.5)
        ax.text(x[i], step1_stops[i] + escalations[i] / 2.0, f"{escalations[i]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.5)

    ax.set_ylabel("Proportion of Test Pairs (%)")
    ax.set_title("Early-Exit vs. Escalation Rates Across Cascades", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(cascades, fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, framealpha=0.95, fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.savefig(OUTPUT_IMAGES_DIR / "fig_cascade_stages.pdf", bbox_inches="tight")
    plt.close(fig)

    df_f3 = pd.DataFrame({
        "Cascade": [c.replace("\n", " ") for c in cascades],
        "Stage1_Stop_Rate_%": step1_stops,
        "Escalation_Rate_%": escalations,
    })
    df_f3.to_csv(FINAL_DIR / "figure_data_cascade_stages.csv", index=False)

    # =========================================================================
    # FIG 2: Policy Collapse (Level 1 ALIKED Share & Level 2 Step 1 Actions)
    # =========================================================================
    print("Generating Figure 2: Policy collapse bar charts...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.4), dpi=300)

    fold_keys_hp = ["0", "1", "2", "3", "4", "Pooled"]
    fold_labels = ["Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Pooled"]
    hp_aliked = [float(df_hp_l1.loc[k, "ALIKED_%"]) for k in fold_keys_hp]

    md_scope_keys = ["Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Pooled (All 5 Folds)"]
    md_aliked = []
    for sk in md_scope_keys:
        r_md = df_md_a4.loc[sk]
        pdist = ast.literal_eval(str(r_md["preset_dist"]))
        md_aliked.append(float(pdist.get("ALIKED", 0)) / float(r_md["n_pairs"]) * 100.0)

    x = np.arange(len(fold_labels))
    w = 0.35
    ax1.bar(x - w / 2, hp_aliked, w, label="HPatches", color="#1f77b4", alpha=0.85)
    ax1.bar(x + w / 2, md_aliked, w, label="MegaDepth", color="#ff7f0e", alpha=0.85)
    ax1.set_ylabel("ALIKED Selection Share (%)")
    ax1.set_title("(a) Level 1 Policy Collapse to ALIKED")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fold_labels, rotation=25, fontsize=8)
    ax1.set_ylim(0, 100)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    actions = ["+500 KP", "+1000 KP", "-500 KP", "STOP"]
    action_cols = ["first_act0_plus500", "first_act1_plus1000", "first_act2_minus500", "first_act3_STOP"]
    md_pooled_row = df_md_a4.loc["Pooled (All 5 Folds)"]
    shares = [float(md_pooled_row[c]) for c in action_cols]
    colors = ["#1f77b4", "#2ca02c", "#7f7f7f", "#d62728"]

    bars = ax2.bar(actions, shares, color=colors, width=0.5, alpha=0.85)
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.5, f"{yval:.2f}%", ha="center", va="bottom", fontsize=8.0)

    ax2.set_ylabel("Action Frequency at Step 1 (%)")
    ax2.set_title("(b) Level 2 Step-1 Action Distribution (MegaDepth, pooled)")
    ax2.set_ylim(0, max(shares) + 18.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    fig.savefig(OUTPUT_IMAGES_DIR / "fig_policy_collapse.pdf", bbox_inches="tight")
    plt.close(fig)

    df_f2 = pd.DataFrame({
        "Fold": fold_labels,
        "HPatches_ALIKED_%": hp_aliked,
        "MegaDepth_ALIKED_%": md_aliked,
        "MD_Step1_Action": actions + [None, None],
        "MD_Step1_Share_%": shares + [None, None],
    })
    df_f2.to_csv(FINAL_DIR / "figure_data_policy_collapse.csv", index=False)

    # =========================================================================
    # FIG 4: Cascade Architecture Diagram
    # =========================================================================
    print("Generating Figure 4: Cascade Architecture Diagram...")
    row_c6_ref = df_c_star[df_c_star["split"] == "Pooled (All 1500)"].iloc[0]
    c6_tau = float(row_c6_ref["tau"])
    c6_stop_pct = float(row_c6_ref["stop_rate_s1"])
    c6_esc_pct = 100.0 - c6_stop_pct

    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=300)
    ax.axis("off")

    box_props = dict(boxstyle="round,pad=0.5", facecolor="#e6f2ff", edgecolor="#1f77b4", linewidth=1.5)
    box_props_stage2 = dict(boxstyle="round,pad=0.5", facecolor="#fff2e6", edgecolor="#ff7f0e", linewidth=1.5)
    box_props_exit = dict(boxstyle="round,pad=0.5", facecolor="#e6ffe6", edgecolor="#2ca02c", linewidth=1.5)

    ax.text(0.15, 0.75, "Stage 1:\nALIKED-500\n(Fast GPU Neural)", ha="center", va="center", bbox=box_props, fontsize=9)
    ax.text(
        0.48, 0.75,
        f"Proxy Test:\n$\\hat{{P}}_{{\\text{{epi}}}} \\geq \\tau$ ?\n($\\tau = {c6_tau:.2f}$)",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffcc", edgecolor="#cccc00", linewidth=1.5),
        fontsize=8.5,
    )
    ax.text(0.85, 0.75, f"Early Exit:\nEstimate Pose\n({c6_stop_pct:.2f}% Pairs)", ha="center", va="center", bbox=box_props_exit, fontsize=9)
    ax.text(0.48, 0.25, f"Stage 2 Escalation:\nSIFT-4000 (CPU)\n({c6_esc_pct:.2f}% Hard Pairs)", ha="center", va="center", bbox=box_props_stage2, fontsize=9)
    ax.text(0.85, 0.25, "Select Best Proxy:\nEstimate Pose", ha="center", va="center", bbox=box_props_exit, fontsize=9)

    ax.annotate("", xy=(0.34, 0.75), xytext=(0.28, 0.75), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(0.72, 0.75), xytext=(0.62, 0.75), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(0.67, 0.79, "Yes", ha="center", fontsize=8.5, color="green", fontweight="bold")
    ax.annotate("", xy=(0.48, 0.42), xytext=(0.48, 0.58), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(0.52, 0.50, "No", ha="left", fontsize=8.5, color="red", fontweight="bold")
    ax.annotate("", xy=(0.72, 0.25), xytext=(0.63, 0.25), arrowprops=dict(arrowstyle="->", lw=1.5))

    ax.set_title("Cascade C6 (post-hoc, two-stage)", fontsize=10, pad=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1.0)
    fig.savefig(OUTPUT_IMAGES_DIR / "fig_cascade_diagram.pdf", bbox_inches="tight")
    plt.close(fig)

    df_f4 = pd.DataFrame([{
        "Cascade": "Cascade C6 (ALIKED-500 -> SIFT-4000)",
        "tau": c6_tau,
        "Stage1_Stop_Rate_%": c6_stop_pct,
        "Escalation_Rate_%": c6_esc_pct,
    }])
    df_f4.to_csv(FINAL_DIR / "figure_data_cascade_diagram.csv", index=False)

    print("All figures successfully regenerated into paper/images/ and results/final/figure_data_*.csv!")


if __name__ == "__main__":
    make_all_figures()
