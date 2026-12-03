"""CSV-only extra statistical and summary analyses (B1-B5).

Generates five standalone CSV files in results/final/extra_analyses/:
  1. b1_hpatches_cascade_bootstrap.csv
  2. b2_megadepth_per_scene_bootstrap.csv
  3. b3_megadepth_multiple_comparisons.csv
  4. b4_sweep_and_seed_summary.csv
  5. b5_level1_vs_simple_classifiers.csv

Reads ONLY existing saved CSVs and fold JSON configs; does NOT run training,
detectors, matching, or timing benchmarks.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results" / "phase2b"))

import hpatches
from image_stats import compute_pair_stats, normalize_stats
import megadepth as md
import stats_tools

CASCADES = {
    "C1": [("ALIKED", 500), ("SIFT", 2000), ("SIFT", 4000)],
    "C2": [("ALIKED", 500), ("ALIKED", 1000), ("SIFT", 4000)],
    "C3": [("SIFT", 1000), ("SIFT", 2000), ("SIFT", 4000)],
    "C4": [("ALIKED", 500), ("SIFT", 1000), ("ALIKED", 2000)],
    "C5": [("SIFT", 500), ("SIFT", 2000), ("SIFT", 4000)],
    "C6": [("ALIKED", 500), ("SIFT", 4000)],
}
TAU_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2).tolist()

MD_FOLD_SELECTED = [
    (0, "C4", 0.40),
    (1, "C4", 0.45),
    (2, "C4", 0.40),
    (3, "C4", 0.40),
    (4, "C2", 0.40),
]


def _simulate_hpatches_cascade(pairs_list, cascade_name, tau, data_map):
    """Simulate cascade on HPatches pairs from precomputed dev_noise_floor lookup."""
    stages = CASCADES[cascade_name]
    rows = []
    for seq, k in pairs_list:
        attempted = []
        cum_kp = 0
        for stage_idx, (preset, budget) in enumerate(stages):
            rec = data_map[(seq, k, preset, budget)]
            cum_kp += budget
            attempted.append((rec, budget))
            if rec["p_geom"] >= tau or stage_idx == len(stages) - 1:
                break
        best_rec, _ = max(attempted, key=lambda x: x[0]["p_geom"])
        rows.append({
            "seq": seq,
            "k": k,
            "success": best_rec["success"],
            "corner_err": best_rec["corner_err"],
            "cum_kp": cum_kp,
        })
    return pd.DataFrame(rows)


def _run_hpatches_cv_pool(data_map):
    """Select (C*, tau*) via 5-fold GroupKFold on train+val and return 580 test pairs."""
    gkf = GroupKFold(n_splits=5)
    fold_dfs = []
    for fold_idx in range(5):
        with open(ROOT / "configs" / "folds" / f"fold{fold_idx}.json", "r", encoding="utf-8") as f:
            split = json.load(f)
        tv_pairs = [(s, k) for s in sorted(split["train"] + split["val"]) for k in range(2, 7)]
        te_pairs = [(s, k) for s in sorted(split["test"]) for k in range(2, 7)]
        groups = np.array([p[0] for p in tv_pairs])
        tv_dummy = np.zeros(len(tv_pairs))

        best_u, best_c, best_tau, best_kp = -1e9, None, None, 1e9
        for c_name in CASCADES:
            for tau in TAU_GRID:
                cv_succ, cv_kp = [], []
                for _, va_idx in gkf.split(tv_dummy, groups=groups):
                    sim = _simulate_hpatches_cascade([tv_pairs[i] for i in va_idx], c_name, tau, data_map)
                    cv_succ.append(sim["success"].mean())
                    cv_kp.append(sim["cum_kp"].mean())
                m_succ, m_kp = float(np.mean(cv_succ)), float(np.mean(cv_kp))
                u = m_succ - 0.1 * (m_kp / 4000.0)
                if u > best_u or (abs(u - best_u) < 1e-6 and m_kp < best_kp):
                    best_u, best_c, best_tau, best_kp = u, c_name, tau, m_kp

        te_sim = _simulate_hpatches_cascade(te_pairs, best_c, best_tau, data_map)
        te_sim["fold"] = fold_idx
        fold_dfs.append(te_sim)
    return pd.concat(fold_dfs, ignore_index=True).sort_values(["fold", "seq", "k"]).reset_index(drop=True)


def compute_b1_hpatches_bootstrap():
    """B1: HPatches sequence-clustered bootstrap (n_resamples=10000, P1-P5 method)."""
    df_noise = pd.read_csv(ROOT / "results" / "phase3" / "dev_noise_floor_evaluations.csv")
    map_s0, map_mean = {}, {}
    for (seq, k, preset, budget), grp in df_noise.groupby(["seq", "k", "preset", "budget"]):
        g0 = grp[grp["seed"] == 0].iloc[0]
        map_s0[(seq, k, preset, budget)] = {
            "success": float(g0["success"]),
            "corner_err": float(g0["corner_err"]),
            "p_geom": float(g0["p_geom"]),
        }
        map_mean[(seq, k, preset, budget)] = {
            "success": float(grp["success"].mean()),
            "corner_err": float(grp["corner_err"].mean()),
            "p_geom": float(grp["p_geom"].mean()),
        }

    pooled_s0 = _run_hpatches_cv_pool(map_s0)
    pooled_3perm = _run_hpatches_cv_pool(map_mean)

    baselines = [("ALIKED-500", "ALIKED", 500), ("ALIKED-1000", "ALIKED", 1000), ("SIFT-4000", "SIFT", 4000)]

    def _build_base_df(ref_df, b_map, preset, budget):
        return pd.DataFrame([
            {
                "fold": int(r["fold"]),
                "seq": r["seq"],
                "k": int(r["k"]),
                "success": b_map[(r["seq"], int(r["k"]), preset, budget)]["success"],
                "corner_err": b_map[(r["seq"], int(r["k"]), preset, budget)]["corner_err"],
            }
            for _, r in ref_df.iterrows()
        ])

    specs = [
        ("3-perm mean", pooled_3perm, "3perm_mean", map_mean, "matched",
         "Matched 3-perm-mean cascade vs 3-perm-mean baselines; re-simulated from dev_noise_floor_evaluations.csv"),
        ("3-perm mean", pooled_3perm, "perm0 (Table I)", map_s0, "mixed, do not use",
         "mixed, do not use (3-perm-mean cascade compared against perm0 baseline)"),
        ("perm0", pooled_s0, "perm0 (Table I)", map_s0, "matched",
         "Matched perm0 cascade vs perm0 baselines; re-simulated from dev_noise_floor_evaluations.csv"),
    ]

    rows = []
    for casc_mode, casc_df, base_mode, b_map, status_lbl, note_lbl in specs:
        casc_succ = float(casc_df["success"].mean() * 100.0)
        casc_auc3 = float(stats_tools.auc_metric(casc_df["corner_err"].values, tau=3.0) * 100.0)
        for b_name, preset, budget in baselines:
            base_df = _build_base_df(casc_df, b_map, preset, budget)
            merged = pd.DataFrame({
                "seq": casc_df["seq"],
                "k": casc_df["k"],
                "err_a": casc_df["corner_err"],
                "err_b": base_df["corner_err"],
                "succ_a": casc_df["success"],
                "succ_b": base_df["success"],
            })
            boot = stats_tools.paired_sequence_bootstrap(merged, tau=3.0, n_resamples=10000, seed=42)
            base_succ = float(base_df["success"].mean() * 100.0)
            base_auc3 = float(stats_tools.auc_metric(base_df["corner_err"].values, tau=3.0) * 100.0)
            rows.append({
                "status": status_lbl,
                "cascade_mode": casc_mode,
                "baseline": b_name,
                "baseline_mode": base_mode,
                "n_pairs": len(casc_df),
                "n_sequences": int(casc_df["seq"].nunique()),
                "cascade_succ_3px_pct": round(casc_succ, 4),
                "baseline_succ_3px_pct": round(base_succ, 4),
                "delta_succ_3px_pct": round(boot["obs_succ_diff"], 4),
                "delta_succ_ci95_low": round(boot["succ_ci"][0], 4),
                "delta_succ_ci95_high": round(boot["succ_ci"][1], 4),
                "succ_ci95_excludes_0": bool(boot["succ_ci"][0] > 0 or boot["succ_ci"][1] < 0),
                "cascade_auc_3px": round(casc_auc3, 4),
                "baseline_auc_3px": round(base_auc3, 4),
                "delta_auc_3px": round(boot["obs_auc_diff"], 4),
                "delta_auc_ci95_low": round(boot["auc_ci"][0], 4),
                "delta_auc_ci95_high": round(boot["auc_ci"][1], 4),
                "auc_ci95_excludes_0": bool(boot["auc_ci"][0] > 0 or boot["auc_ci"][1] < 0),
                "note": note_lbl,
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "b1_hpatches_cascade_bootstrap.csv", index=False)
    print("Saved b1_hpatches_cascade_bootstrap.csv")


def _load_megadepth_evals():
    """Load MegaDepth stage2a + stage2b cached CSVs and canonical pair table."""
    df2a = pd.read_csv(ROOT / "results" / "phase4b" / "megadepth_stage2a_priority_evaluations.csv")
    df2b = pd.read_csv(ROOT / "results" / "phase4b" / "megadepth_stage2b_secondary_evaluations.csv")
    df_all = pd.concat([df2a, df2b], ignore_index=True)
    idx_eval = df_all.set_index(["fname", "i", "j", "preset", "N"])

    df_pairs = (
        df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 500)][["fname", "i", "j"]]
        .drop_duplicates()
        .sort_values(["fname", "i", "j"])
        .reset_index(drop=True)
    )
    return df2a, idx_eval, df_pairs


def _sim_md_cascade(pairs_tuples, idx_eval, stages, tau_val):
    """Simulate a MegaDepth multi-stage cascade using cached evaluations."""
    rows = []
    for fname, i, j in pairs_tuples:
        cum_kp, best_p, best_err = 0.0, -1.0, 180.0
        for preset, n_val in stages:
            row = idx_eval.loc[(fname, i, j, preset, n_val)]
            p_epi = float(row["p_epi"])
            err = float(row["pose_err"])
            cum_kp += float(row["actual_kp"])
            if p_epi > best_p:
                best_p, best_err = p_epi, err
            if p_epi >= tau_val:
                break
        rows.append({
            "fname": fname,
            "i": i,
            "j": j,
            "pose_err": best_err,
            "cum_kp": cum_kp,
            "succ10": float(best_err < 10.0),
        })
    return pd.DataFrame(rows)


def _cluster_boot(target_df, base_df, pair_to_cluster, unique_clusters, sampled_clusters, ci_levels=(2.5, 97.5)):
    """Run reference-image cluster bootstrap returning replicates and summary."""
    t_c = [np.where(target_df["cluster_id"].values == c)[0] for c in unique_clusters]
    b_c = [np.where(base_df["cluster_id"].values == c)[0] for c in unique_clusters]

    t_err = target_df["pose_err"].values.astype(float)
    t_kp = target_df["cum_kp"].values.astype(float)
    t_succ = target_df["succ10"].values.astype(float)

    b_err = base_df["pose_err"].values.astype(float)
    b_kp = base_df["cum_kp"].values.astype(float)
    b_succ = base_df["succ10"].values.astype(float)

    obs_succ = (float(np.mean(t_succ)) - float(np.mean(b_succ))) * 100.0
    obs_auc10 = (md.pose_auc(t_err, (10,))[0] - md.pose_auc(b_err, (10,))[0]) * 100.0
    obs_kp = float(np.mean(t_kp)) - float(np.mean(b_kp))

    n_boot = len(sampled_clusters)
    d_succ = np.empty(n_boot, dtype=float)
    d_auc10 = np.empty(n_boot, dtype=float)
    d_kp = np.empty(n_boot, dtype=float)

    for b_idx in range(n_boot):
        cs = sampled_clusters[b_idx]
        idx_t = np.concatenate([t_c[c] for c in cs])
        idx_b = np.concatenate([b_c[c] for c in cs])
        d_succ[b_idx] = (np.mean(t_succ[idx_t]) - np.mean(b_succ[idx_b])) * 100.0
        d_auc10[b_idx] = (md.pose_auc(t_err[idx_t], (10,))[0] - md.pose_auc(b_err[idx_b], (10,))[0]) * 100.0
        d_kp[b_idx] = np.mean(t_kp[idx_t]) - np.mean(b_kp[idx_b])

    return {
        "t_succ": float(np.mean(t_succ) * 100.0),
        "t_auc10": float(md.pose_auc(t_err, (10,))[0] * 100.0),
        "t_kp": float(np.mean(t_kp)),
        "b_succ": float(np.mean(b_succ) * 100.0),
        "b_auc10": float(md.pose_auc(b_err, (10,))[0] * 100.0),
        "b_kp": float(np.mean(b_kp)),
        "obs_succ": obs_succ,
        "succ_ci": np.percentile(d_succ, ci_levels),
        "obs_auc10": obs_auc10,
        "auc10_ci": np.percentile(d_auc10, ci_levels),
        "obs_kp": obs_kp,
        "kp_ci": np.percentile(d_kp, ci_levels),
        "boot_d_succ": d_succ,
    }


def compute_b2_and_b3_megadepth():
    """B2 (per-scene bootstrap) & B3 (headline multiple-comparison adjustments)."""
    df2a, idx_eval, df_pairs = _load_megadepth_evals()
    pairs_tuples = [(r["fname"], int(r["i"]), int(r["j"])) for _, r in df_pairs.iterrows()]

    # Simulate Fold-Selected Cascade (5 folds x 1500 pairs = 7500 rows)
    fold_dfs = []
    for _, c_name, tau in MD_FOLD_SELECTED:
        fold_dfs.append(_sim_md_cascade(pairs_tuples, idx_eval, CASCADES[c_name], tau))
    df_fold_casc = pd.concat(fold_dfs, ignore_index=True)

    # Simulate C6 (tau=0.40)
    df_c6 = _sim_md_cascade(pairs_tuples, idx_eval, CASCADES["C6"], 0.40)

    # Simulate Inlier-Only Cross-Scene (exact thresholds from d_controls_v2.py)
    df_a500 = df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 500)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_s4000 = df2a[(df2a["preset"] == "SIFT") & (df2a["N"] == 4000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_a1000 = df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 1000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)

    mask_0015 = df_a500["fname"].str.startswith("0015").to_numpy()
    mask_0022 = df_a500["fname"].str.startswith("0022").to_numpy()
    p_a500 = df_a500["p_epi"].to_numpy(dtype=np.float64)
    inl_a500 = df_a500["n_inliers"].to_numpy(dtype=np.float64)

    stop_c6 = p_a500 >= 0.40
    th_from_0015 = float(np.percentile(inl_a500[mask_0015], (1.0 - float(np.mean(stop_c6[mask_0015]))) * 100.0))
    th_from_0022 = float(np.percentile(inl_a500[mask_0022], (1.0 - float(np.mean(stop_c6[mask_0022]))) * 100.0))

    stop_inl = np.zeros(len(df_a500), dtype=bool)
    stop_inl[mask_0015] = inl_a500[mask_0015] >= th_from_0022
    stop_inl[mask_0022] = inl_a500[mask_0022] >= th_from_0015

    use_a500 = df_a500["p_epi"].to_numpy(dtype=np.float64) >= df_s4000["p_epi"].to_numpy(dtype=np.float64)
    inl_err = np.where(stop_inl, df_a500["pose_err"].to_numpy(), np.where(use_a500, df_a500["pose_err"].to_numpy(), df_s4000["pose_err"].to_numpy()))
    inl_kp = np.where(stop_inl, df_a500["actual_kp"].to_numpy(), df_a500["actual_kp"].to_numpy() + df_s4000["actual_kp"].to_numpy())
    df_inl = pd.DataFrame({
        "fname": df_a500["fname"],
        "i": df_a500["i"],
        "j": df_a500["j"],
        "pose_err": inl_err,
        "cum_kp": inl_kp,
        "succ10": (inl_err < 10.0).astype(float),
    })

    def _to_base_df(df_b):
        return pd.DataFrame({
            "fname": df_b["fname"],
            "i": df_b["i"],
            "j": df_b["j"],
            "pose_err": df_b["pose_err"].astype(float),
            "cum_kp": df_b["actual_kp"].astype(float),
            "succ10": (df_b["pose_err"].astype(float) < 10.0).astype(float),
        })

    base_dfs = {
        "ALIKED-500": _to_base_df(df_a500),
        "ALIKED-1000": _to_base_df(df_a1000),
        "SIFT-4000": _to_base_df(df_s4000),
    }

    # Global reference-image clustering (exact match to compute_fold_cascade_bootstrap.py)
    df_pairs["cluster_id"] = df_pairs.groupby(["fname", "i"]).ngroup()
    p2c = df_pairs.set_index(["fname", "i", "j"])["cluster_id"].to_dict()
    for d in [df_fold_casc, df_c6, df_inl, *base_dfs.values()]:
        d["cluster_id"] = d.apply(lambda r: p2c[(r["fname"], int(r["i"]), int(r["j"]))], axis=1)

    # --- B3: Headline Multiple Comparisons (pooled 1500, 98.33% Bonferroni CI & Holm p) ---
    all_clusters = df_pairs["cluster_id"].unique()
    rng_b3 = np.random.RandomState(42)
    B = 10000
    sampled_all = rng_b3.randint(0, len(all_clusters), size=(B, len(all_clusters)))
    bonf_levels = [100.0 * (0.05 / 6.0), 100.0 * (1.0 - 0.05 / 6.0)]

    b3_raw = []
    for b_name in ["ALIKED-500", "ALIKED-1000", "SIFT-4000"]:
        res95 = _cluster_boot(df_fold_casc, base_dfs[b_name], p2c, all_clusters, sampled_all, ci_levels=(2.5, 97.5))
        d_boot = res95["boot_d_succ"]
        obs = res95["obs_succ"]
        ci_9833 = np.percentile(d_boot, bonf_levels)

        # Two standard two-sided bootstrap p-value definitions:
        # 1) Shifted-null centered bootstrap: P_H0(|d* - obs| >= |obs|)
        p_centered = (1.0 + float(np.sum(np.abs(d_boot - obs) >= abs(obs)))) / (B + 1.0)
        # 2) Unshifted tail doubling: 2 * min(P(d* <= 0), P(d* >= 0))
        p_tail = 2.0 * min(float(np.mean(d_boot <= 0.0)), float(np.mean(d_boot >= 0.0)))

        b3_raw.append({
            "comparison": f"Fold-Selected Cascade vs {b_name}",
            "target_succ10_pct": round(res95["t_succ"], 4),
            "baseline_succ10_pct": round(res95["b_succ"], 4),
            "delta_succ10_pct": round(obs, 4),
            "ci95_low": round(float(res95["succ_ci"][0]), 4),
            "ci95_high": round(float(res95["succ_ci"][1]), 4),
            "ci9833_bonf_low": round(float(ci_9833[0]), 4),
            "ci9833_bonf_high": round(float(ci_9833[1]), 4),
            "bonf_ci_excludes_0": bool(ci_9833[0] > 0.0 or ci_9833[1] < 0.0),
            "p_boot_centered": p_centered,
            "p_boot_tail2": p_tail,
        })

    # Holm step-down adjustments (m = 3)
    for raw_col, holm_col in [("p_boot_centered", "p_holm_centered"), ("p_boot_tail2", "p_holm_tail2")]:
        order = np.argsort([r[raw_col] for r in b3_raw])
        running_max = 0.0
        for rank, idx_r in enumerate(order):
            adj = min(1.0, (3 - rank) * b3_raw[idx_r][raw_col])
            running_max = max(running_max, adj)
            b3_raw[idx_r][holm_col] = round(running_max, 6)
        for r in b3_raw:
            r[raw_col] = round(r[raw_col], 6)

    for r in b3_raw:
        r["sig_holm_centered_005"] = bool(r["p_holm_centered"] < 0.05)
        r["sig_holm_tail2_005"] = bool(r["p_holm_tail2"] < 0.05)

    pd.DataFrame(b3_raw).to_csv(OUT_DIR / "b3_megadepth_multiple_comparisons.csv", index=False)
    print("Saved b3_megadepth_multiple_comparisons.csv")

    # --- B2: Per-Scene (0015 and 0022) Cluster Bootstrap ---
    b2_rows = []
    targets = [
        ("Fold-Selected Cascade", df_fold_casc),
        ("Cascade C6 (tau=0.40)", df_c6),
        (f"Inlier-Only Cross-Scene ({th_from_0022:.2f}/{th_from_0015:.2f})", df_inl),
    ]
    for scene_id in ["0015", "0022"]:
        sc_pairs = df_pairs[df_pairs["fname"].str.startswith(scene_id)].copy()
        sc_clusters = np.arange(sc_pairs[["fname", "i"]].drop_duplicates().shape[0])
        sc_pairs["sc_cid"] = sc_pairs.groupby(["fname", "i"]).ngroup()
        sc_p2c = sc_pairs.set_index(["fname", "i", "j"])["sc_cid"].to_dict()

        rng_sc = np.random.RandomState(42)
        sampled_sc = rng_sc.randint(0, len(sc_clusters), size=(B, len(sc_clusters)))

        for t_name, t_df_full in targets:
            t_sc = t_df_full[t_df_full["fname"].str.startswith(scene_id)].copy()
            t_sc["cluster_id"] = t_sc.apply(lambda r: sc_p2c[(r["fname"], int(r["i"]), int(r["j"]))], axis=1)
            for b_name in ["ALIKED-1000", "SIFT-4000"]:
                b_sc = base_dfs[b_name][base_dfs[b_name]["fname"].str.startswith(scene_id)].copy()
                b_sc["cluster_id"] = b_sc.apply(lambda r: sc_p2c[(r["fname"], int(r["i"]), int(r["j"]))], axis=1)

                res = _cluster_boot(t_sc, b_sc, sc_p2c, sc_clusters, sampled_sc, ci_levels=(2.5, 97.5))
                b2_rows.append({
                    "scene": scene_id,
                    "n_pairs": len(sc_pairs),
                    "n_ref_clusters": len(sc_clusters),
                    "method": t_name,
                    "baseline": b_name,
                    "method_succ10_pct": round(res["t_succ"], 2),
                    "method_auc10": round(res["t_auc10"], 2),
                    "method_cum_kp": round(res["t_kp"], 2),
                    "baseline_succ10_pct": round(res["b_succ"], 2),
                    "baseline_auc10": round(res["b_auc10"], 2),
                    "baseline_kp": round(res["b_kp"], 2),
                    "delta_succ10_pct": round(res["obs_succ"], 2),
                    "delta_succ_ci95_low": round(float(res["succ_ci"][0]), 2),
                    "delta_succ_ci95_high": round(float(res["succ_ci"][1]), 2),
                    "succ_ci_excludes_0": bool(res["succ_ci"][0] > 0 or res["succ_ci"][1] < 0),
                    "delta_auc10": round(res["obs_auc10"], 2),
                    "delta_auc_ci95_low": round(float(res["auc10_ci"][0]), 2),
                    "delta_auc_ci95_high": round(float(res["auc10_ci"][1]), 2),
                    "auc_ci_excludes_0": bool(res["auc10_ci"][0] > 0 or res["auc10_ci"][1] < 0),
                    "delta_kp": round(res["obs_kp"], 1),
                    "delta_kp_ci95_low": round(float(res["kp_ci"][0]), 1),
                    "delta_kp_ci95_high": round(float(res["kp_ci"][1]), 1),
                })

    pd.DataFrame(b2_rows).to_csv(OUT_DIR / "b2_megadepth_per_scene_bootstrap.csv", index=False)
    print("Saved b2_megadepth_per_scene_bootstrap.csv")


def _pooled_auc3_from_pairs(cfg_name):
    """Compute exact pooled Folds 0+1 (n=230) AUC@3px from saved test_pairs_corrected.csv."""
    if cfg_name == "lam0.1_step0.01_baseline":
        df_fc = pd.read_csv(ROOT / "results" / "phase3" / "folds_pairs_corrected.csv")
        sub = df_fc[(df_fc["fold"].isin([0, 1])) & (df_fc["method"] == "Full AFM-RL (Strict STOP)")]
    else:
        dfs = []
        for f_idx in (0, 1):
            p = ROOT / "results" / "sweep" / cfg_name / f"fold{f_idx}" / "test_pairs_corrected.csv"
            df_f = pd.read_csv(p)
            dfs.append(df_f[df_f["method"] == "Full AFM-RL (Strict STOP)"])
        sub = pd.concat(dfs, ignore_index=True)
    assert len(sub) == 230, f"Expected 230 pairs for {cfg_name}, got {len(sub)}"
    return float(stats_tools.auc_metric(sub["corner_err"].values, tau=3.0) * 100.0)


def compute_b4_sweep_and_seed_table():
    """B4: Combine sweep summary & seed_summary.txt with consistent pooled Folds 0+1 AUC@3px."""
    df_fold = pd.read_csv(ROOT / "results" / "sweep" / "summary" / "sweep_summary_per_fold.csv")
    df_pool = pd.read_csv(ROOT / "results" / "sweep" / "summary" / "pooled_fold01_bootstrap_vs_aliked.csv")
    seed_txt = (ROOT / "results" / "sweep_seeds" / "seed_summary.txt").read_text(encoding="utf-8")

    seed_mean_re = re.compile(
        r"^(lam0\.1_step0(?:\.01)?)\s+3\s+([\d.]+ \+/- [\d.]+)\s+([\d.]+ \+/- [\d.]+)\s+([\d.]+ \+/- [\d.]+)\s+([\d.]+ \+/- [\d.]+)"
    )
    seed_boot_re = re.compile(
        r"^(lam0\.1_step0(?:\.01)?)\s+3-seed_avg\s+ALIKED-500\s+([+-][\d.]+)\s+(\[[+-][\d.]+,\s*[+-][\d.]+\])\s+([+-][\d.]+)\s+(\[[+-][\d.]+,\s*[+-][\d.]+\])"
    )
    seed_means, seed_boots = {}, {}
    for line in seed_txt.splitlines():
        s = line.strip()
        m1 = seed_mean_re.match(s)
        if m1:
            seed_means[m1.group(1)] = m1.groups()[1:]
        m2 = seed_boot_re.match(s)
        if m2:
            seed_boots[m2.group(1)] = f"{m2.group(2)} {m2.group(3)}"

    pool_a500 = df_pool[df_pool["baseline"] == "ALIKED-500"].set_index("config")
    grid_cells = [
        (0.0, 0.0, "lam0_step0"),
        (0.0, 0.01, "lam0_step0.01"),
        (0.05, 0.0, None),
        (0.05, 0.01, "lam0.05_step0.01"),
        (0.1, 0.0, "lam0.1_step0"),
        (0.1, 0.01, "lam0.1_step0.01_baseline"),
    ]
    rows = []

    for lam, sp, cfg in grid_cells:
        if cfg is None:
            rows.append({
                "grid_cell": f"lam={lam}, c_step={sp}",
                "run_status": "not run",
                "config": "lam0.05_step0",
                "lam": lam,
                "step_penalty": sp,
                "n_seeds": 0,
                "auc_definition": "pooled_folds_0_1_n230",
                "Succ@3px mean±std": "not run",
                "AUC@3px mean±std": "not run",
                "Cum_KP corrected": "not run",
                "Step1_STOP %": "not run",
                "delta vs ALIKED-500 with CI": "not run",
                "source": "grid cell not run",
            })
            continue

        grp = df_fold[df_fold["config"] == cfg]
        pr = pool_a500.loc[cfg]
        auc3_pooled = _pooled_auc3_from_pairs(cfg)
        stop1_pooled = float(grp["l2_step1_stop_pct"].mean())
        rows.append({
            "grid_cell": f"lam={lam}, c_step={sp}",
            "run_status": "run (1 seed)",
            "config": cfg,
            "lam": lam,
            "step_penalty": sp,
            "n_seeds": 1,
            "auc_definition": "pooled_folds_0_1_n230",
            "Succ@3px mean±std": f"{float(pr['config_succ_3px']):.2f} (1 seed)",
            "AUC@3px mean±std": f"{auc3_pooled:.2f} (1 seed)",
            "Cum_KP corrected": f"{float(pr['config_cum_kp_corrected']):.2f}",
            "Step1_STOP %": f"{stop1_pooled:.2f}",
            "delta vs ALIKED-500 with CI": f"{float(pr['delta_succ_3px_pct']):+.2f} [{float(pr['ci95_low_pct']):+.2f}, {float(pr['ci95_high_pct']):+.2f}]",
            "source": "pooled_fold01_bootstrap_vs_aliked.csv + test_pairs_corrected.csv (pooled n=230)",
        })

        seed_key = "lam0.1_step0.01" if cfg == "lam0.1_step0.01_baseline" else cfg
        if seed_key in seed_means:
            succ_ms, auc_ms, kp_ms, stop_ms = seed_means[seed_key]
            rows.append({
                "grid_cell": f"lam={lam}, c_step={sp}",
                "run_status": "run (3 seeds)",
                "config": f"{seed_key} (3 seeds)",
                "lam": lam,
                "step_penalty": sp,
                "n_seeds": 3,
                "auc_definition": "pooled_folds_0_1_n230",
                "Succ@3px mean±std": succ_ms.replace("+/-", "±"),
                "AUC@3px mean±std": auc_ms.replace("+/-", "±"),
                "Cum_KP corrected": kp_ms.replace("+/-", "±"),
                "Step1_STOP %": stop_ms.replace("+/-", "±"),
                "delta vs ALIKED-500 with CI": seed_boots[seed_key],
                "source": "results/sweep_seeds/seed_summary.txt",
            })

    pd.DataFrame(rows).to_csv(OUT_DIR / "b4_sweep_and_seed_summary.csv", index=False)
    print("Saved b4_sweep_and_seed_summary.csv")


def compute_b5_level1_vs_simple():
    """B5: Summarize dev_inner_cv_selectors.csv alongside outer test Level 1 splits."""
    df_dev = pd.read_csv(ROOT / "results" / "phase3" / "dev_inner_cv_selectors.csv")
    df_fc = pd.read_csv(ROOT / "results" / "phase3" / "folds_pairs_corrected.csv")
    df_nf = pd.read_csv(ROOT / "results" / "phase3" / "dev_noise_floor_evaluations.csv")

    rows = []
    # 1. Inner-CV Train+Val splits from dev_inner_cv_selectors.csv (LR, GB, Cascade, ALIKED-1000, Oracle-1000)
    for _, r in df_dev.iterrows():
        fold = int(r["Fold"])
        rows.append({
            "eval_split": "Inner_CV_TrainVal_GroupKFold",
            "fold": str(fold),
            "LR_Success_%": round(float(r["LR_Success_%"]), 2),
            "GB_Success_%": round(float(r["GB_Success_%"]), 2),
            "Inner_Cascade_Success_%": round(float(r["Cascade_Success_%"]), 2),
            "L1_Fixed1000_Success_%": np.nan,
            "Full_AFM_RL_Success_%": np.nan,
            "ALIKED_1000_Success_%": round(float(r["ALIKED_1000_Success_%"]), 2),
            "Oracle_1000_Success_%": round(float(r["Oracle_1000_Success_%"]), 2),
            "note": "From dev_inner_cv_selectors.csv (Level 1 PPO not run on inner-CV dev splits)",
        })

    rows.append({
        "eval_split": "Inner_CV_TrainVal_GroupKFold",
        "fold": "Mean ± Std",
        "LR_Success_%": f"{df_dev['LR_Success_%'].mean():.2f} ± {df_dev['LR_Success_%'].std():.2f}",
        "GB_Success_%": f"{df_dev['GB_Success_%'].mean():.2f} ± {df_dev['GB_Success_%'].std():.2f}",
        "Inner_Cascade_Success_%": f"{df_dev['Cascade_Success_%'].mean():.2f} ± {df_dev['Cascade_Success_%'].std():.2f}",
        "L1_Fixed1000_Success_%": np.nan,
        "Full_AFM_RL_Success_%": np.nan,
        "ALIKED_1000_Success_%": f"{df_dev['ALIKED_1000_Success_%'].mean():.2f} ± {df_dev['ALIKED_1000_Success_%'].std():.2f}",
        "Oracle_1000_Success_%": f"{df_dev['Oracle_1000_Success_%'].mean():.2f} ± {df_dev['Oracle_1000_Success_%'].std():.2f}",
        "note": "5-fold mean +- sample std from dev_inner_cv_selectors.csv",
    })

    # 2. Outer 5-Fold Held-Out Test Splits (L1 Preset + Fixed-1000, Full AFM-RL, ALIKED-1000 seed0, Oracle-1000 seed0)
    nf_s0_1k = df_nf[(df_nf["seed"] == 0) & (df_nf["budget"] == 1000)]
    nf_a1k = nf_s0_1k[nf_s0_1k["preset"] == "ALIKED"].set_index(["seq", "k"])["success"].to_dict()
    oracle_1k = nf_s0_1k.groupby(["seq", "k"])["success"].max().to_dict()

    l1_sub = df_fc[df_fc["method"] == "L1 Preset + Fixed-1000"]
    rl_sub = df_fc[df_fc["method"] == "Full AFM-RL (Strict STOP)"]

    fold_l1_vals, fold_rl_vals, fold_a1k_vals, fold_o1k_vals = [], [], [], []
    for f_idx in range(5):
        l1_f = l1_sub[l1_sub["fold"] == f_idx]
        rl_f = rl_sub[rl_sub["fold"] == f_idx]
        pairs_f = [(r["seq"], int(r["k"])) for _, r in l1_f.iterrows()]
        l1_v = float(l1_f["success"].mean() * 100.0)
        rl_v = float(rl_f["success"].mean() * 100.0)
        a1k_v = float(np.mean([nf_a1k[p] for p in pairs_f]) * 100.0)
        o1k_v = float(np.mean([oracle_1k[p] for p in pairs_f]) * 100.0)
        fold_l1_vals.append(l1_v)
        fold_rl_vals.append(rl_v)
        fold_a1k_vals.append(a1k_v)
        fold_o1k_vals.append(o1k_v)
        rows.append({
            "eval_split": "Outer_HeldOut_Test",
            "fold": str(f_idx),
            "LR_Success_%": np.nan,
            "GB_Success_%": np.nan,
            "Inner_Cascade_Success_%": np.nan,
            "L1_Fixed1000_Success_%": round(l1_v, 2),
            "Full_AFM_RL_Success_%": round(rl_v, 2),
            "ALIKED_1000_Success_%": round(a1k_v, 2),
            "Oracle_1000_Success_%": round(o1k_v, 2),
            "note": "From folds_pairs_corrected.csv + dev_noise_floor_evaluations.csv(seed=0)",
        })

    rows.append({
        "eval_split": "Outer_HeldOut_Test",
        "fold": "Pooled (580)",
        "LR_Success_%": np.nan,
        "GB_Success_%": np.nan,
        "Inner_Cascade_Success_%": np.nan,
        "L1_Fixed1000_Success_%": round(float(l1_sub["success"].mean() * 100.0), 2),
        "Full_AFM_RL_Success_%": round(float(rl_sub["success"].mean() * 100.0), 2),
        "ALIKED_1000_Success_%": round(float(np.mean([nf_a1k[(r["seq"], int(r["k"]))] for _, r in l1_sub.iterrows()]) * 100.0), 2),
        "Oracle_1000_Success_%": round(float(np.mean([oracle_1k[(r["seq"], int(r["k"]))] for _, r in l1_sub.iterrows()]) * 100.0), 2),
        "note": "Pooled 580 test pairs (LR/GB not trained on outer folds in existing CSVs)",
    })

    pd.DataFrame(rows).to_csv(OUT_DIR / "b5_level1_vs_simple_classifiers.csv", index=False)
    print("Saved b5_level1_vs_simple_classifiers.csv")


def compute_b6_outer_fold_classifiers():
    """B6: Train LR and RF on 9 pre-match stats using outer folds (train+val -> test) at N=1000."""
    df_nf = pd.read_csv(ROOT / "results" / "phase3" / "dev_noise_floor_evaluations.csv")
    df_fc = pd.read_csv(ROOT / "results" / "phase3" / "folds_pairs_corrected.csv")

    p0_1k = df_nf[(df_nf["seed"] == 0) & (df_nf["budget"] == 1000)].copy()
    presets = sorted(p0_1k["preset"].unique().tolist())
    assert len(presets) == 14, f"Expected 14 presets, got {len(presets)}"

    piv_succ = p0_1k.pivot(index=["seq", "k"], columns="preset", values="success")
    piv_err = p0_1k.pivot(index=["seq", "k"], columns="preset", values="corner_err")

    all_pairs = sorted(piv_succ.index.tolist())
    stats_dict = {}
    for seq, k in all_pairs:
        img1, img2, _ = hpatches.load_pair(seq, int(k))
        stats_dict[(seq, int(k))] = normalize_stats(compute_pair_stats(img1, img2))

    lr_preds, rf_preds = [], []
    for fold_idx in range(5):
        with open(ROOT / "configs" / "folds" / f"fold{fold_idx}.json", "r", encoding="utf-8") as f:
            sp = json.load(f)
        tv_seqs = set(sp["train"] + sp["val"])
        te_seqs = set(sp["test"])

        tv_pairs = [p for p in all_pairs if p[0] in tv_seqs]
        te_pairs = [p for p in all_pairs if p[0] in te_seqs]

        X_tr = np.array([stats_dict[p] for p in tv_pairs])
        Y_tr = piv_succ.loc[tv_pairs, presets].to_numpy(dtype=int)
        X_te = np.array([stats_dict[p] for p in te_pairs])

        lr_probs = np.zeros((len(te_pairs), len(presets)), dtype=float)
        rf_probs = np.zeros((len(te_pairs), len(presets)), dtype=float)

        for j in range(len(presets)):
            y_j = Y_tr[:, j]
            if len(np.unique(y_j)) < 2:
                lr_probs[:, j] = float(y_j[0])
                rf_probs[:, j] = float(y_j[0])
                continue
            lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
            lr.fit(X_tr, y_j)
            lr_probs[:, j] = lr.predict_proba(X_te)[:, 1]

            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
            rf.fit(X_tr, y_j)
            rf_probs[:, j] = rf.predict_proba(X_te)[:, 1]

        lr_choices = np.argmax(lr_probs, axis=1)
        rf_choices = np.argmax(rf_probs, axis=1)

        for idx_p, (seq, k) in enumerate(te_pairs):
            p_lr = presets[int(lr_choices[idx_p])]
            p_rf = presets[int(rf_choices[idx_p])]
            lr_preds.append({
                "fold": fold_idx,
                "seq": seq,
                "k": int(k),
                "preset": p_lr,
                "success": float(piv_succ.loc[(seq, k), p_lr]),
                "corner_err": float(piv_err.loc[(seq, k), p_lr]),
            })
            rf_preds.append({
                "fold": fold_idx,
                "seq": seq,
                "k": int(k),
                "preset": p_rf,
                "success": float(piv_succ.loc[(seq, k), p_rf]),
                "corner_err": float(piv_err.loc[(seq, k), p_rf]),
            })

    df_lr = pd.DataFrame(lr_preds).sort_values(["fold", "seq", "k"]).reset_index(drop=True)
    df_rf = pd.DataFrame(rf_preds).sort_values(["fold", "seq", "k"]).reset_index(drop=True)
    assert len(df_lr) == 580 and len(df_rf) == 580

    df_l1 = df_fc[df_fc["method"] == "L1 Preset + Fixed-1000"].sort_values(["fold", "seq", "k"]).reset_index(drop=True)
    df_a1k = pd.DataFrame([
        {
            "fold": int(r["fold"]),
            "seq": r["seq"],
            "k": int(r["k"]),
            "success": float(piv_succ.loc[(r["seq"], int(r["k"])), "ALIKED"]),
            "corner_err": float(piv_err.loc[(r["seq"], int(r["k"])), "ALIKED"]),
        }
        for _, r in df_lr.iterrows()
    ])

    baselines = [("ALIKED-1000", df_a1k), ("Level 1 (L1 Preset + Fixed-1000)", df_l1)]
    rows = []
    for clf_name, clf_df in [("LogisticRegression", df_lr), ("RandomForest", df_rf)]:
        c_succ = float(clf_df["success"].mean() * 100.0)
        c_auc3 = float(stats_tools.auc_metric(clf_df["corner_err"].values, tau=3.0) * 100.0)
        al_share = float((clf_df["preset"] == "ALIKED").mean() * 100.0)
        for b_name, b_df in baselines:
            assert (clf_df[["seq", "k"]].values == b_df[["seq", "k"]].values).all()
            merged = pd.DataFrame({
                "seq": clf_df["seq"],
                "k": clf_df["k"],
                "err_a": clf_df["corner_err"],
                "err_b": b_df["corner_err"],
                "succ_a": clf_df["success"],
                "succ_b": b_df["success"],
            })
            boot = stats_tools.paired_sequence_bootstrap(merged, tau=3.0, n_resamples=10000, seed=42)
            b_succ = float(b_df["success"].mean() * 100.0)
            b_auc3 = float(stats_tools.auc_metric(b_df["corner_err"].values, tau=3.0) * 100.0)
            rows.append({
                "classifier": clf_name,
                "baseline": b_name,
                "n_pairs": len(clf_df),
                "n_sequences": int(clf_df["seq"].nunique()),
                "aliked_pick_pct": round(al_share, 2),
                "classifier_succ_3px_pct": round(c_succ, 4),
                "baseline_succ_3px_pct": round(b_succ, 4),
                "delta_succ_3px_pct": round(boot["obs_succ_diff"], 4),
                "delta_succ_ci95_low": round(boot["succ_ci"][0], 4),
                "delta_succ_ci95_high": round(boot["succ_ci"][1], 4),
                "succ_ci95_excludes_0": bool(boot["succ_ci"][0] > 0 or boot["succ_ci"][1] < 0),
                "classifier_auc_3px": round(c_auc3, 4),
                "baseline_auc_3px": round(b_auc3, 4),
                "delta_auc_3px": round(boot["obs_auc_diff"], 4),
                "delta_auc_ci95_low": round(boot["auc_ci"][0], 4),
                "delta_auc_ci95_high": round(boot["auc_ci"][1], 4),
                "auc_ci95_excludes_0": bool(boot["auc_ci"][0] > 0 or boot["auc_ci"][1] < 0),
            })

    pd.DataFrame(rows).to_csv(OUT_DIR / "b6_outer_fold_classifiers.csv", index=False)
    print("Saved b6_outer_fold_classifiers.csv")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    compute_b1_hpatches_bootstrap()
    compute_b2_and_b3_megadepth()
    compute_b4_sweep_and_seed_table()
    compute_b5_level1_vs_simple()
    compute_b6_outer_fold_classifiers()
    print("ALL EXTRA ANALYSES (B1-B6) COMPLETE.")


if __name__ == "__main__":
    main()
