"""CSV-only auxiliary metrics for R3 final reconciliation:
1. HPatches Proxy-Guided Cascade AUC@1px and AUC@5px (verified against Succ@3px & AUC@3px).
2. MegaDepth per-scene (0015, 0022) clustered bootstrap CIs for Primary Inlier Cascade (T=189/144).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results" / "phase2b"))

import megadepth as md
import stats_tools

CASCADES = {
    "C1": [("ALIKED", 500), ("SIFT", 2000), ("SIFT", 4000)],
    "C2": [("ALIKED", 500), ("ALIKED", 1000), ("SIFT", 4000)],
    "C3": [("SIFT", 1000), ("SIFT", 2000), ("SIFT", 4000)],
    "C4": [("ALIKED", 500), ("SIFT", 1000), ("ALIKED", 2000)],
    "C5": [("SIFT", 500), ("SIFT", 2000), ("SIFT", 4000)],
}
TAU_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2).tolist()


def _sim_hp_cascade(pairs_list, cascade_name, tau, data_map):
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


def _run_hp_cv_pool(data_map):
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
                    sim = _sim_hp_cascade([tv_pairs[i] for i in va_idx], c_name, tau, data_map)
                    cv_succ.append(sim["success"].mean())
                    cv_kp.append(sim["cum_kp"].mean())
                m_succ, m_kp = float(np.mean(cv_succ)), float(np.mean(cv_kp))
                u = m_succ - 0.1 * (m_kp / 4000.0)
                if u > best_u or (abs(u - best_u) < 1e-6 and m_kp < best_kp):
                    best_u, best_c, best_tau, best_kp = u, c_name, tau, m_kp

        te_sim = _sim_hp_cascade(te_pairs, best_c, best_tau, data_map)
        te_sim["fold"] = fold_idx
        fold_dfs.append(te_sim)
    return pd.concat(fold_dfs, ignore_index=True).sort_values(["fold", "seq", "k"]).reset_index(drop=True)


def compute_hpatches_proxy_aucs():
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

    out_rows = []
    for mode_key, dmap, ref_csv in [
        ("3-perm mean", map_mean, ROOT / "results" / "phase4" / "hpatches_v2_cascade_summary_robustness_3perm_mean.csv"),
        ("perm0", map_s0, ROOT / "results" / "phase4" / "hpatches_v2_cascade_summary_primary_seed0.csv"),
    ]:
        df_pool = _run_hp_cv_pool(dmap)
        df_ref = pd.read_csv(ref_csv)
        ref_row = df_ref[df_ref["Fold"] == "Pooled (All 5 Folds)"].iloc[0]
        errs = df_pool["corner_err"].values
        succ_pct = float(df_pool["success"].mean() * 100.0)
        auc1 = float(stats_tools.auc_metric(errs, tau=1.0) * 100.0)
        auc3 = float(stats_tools.auc_metric(errs, tau=3.0) * 100.0)
        auc5 = float(stats_tools.auc_metric(errs, tau=5.0) * 100.0)
        print(
            f"HP Proxy [{mode_key}]: sim succ={succ_pct:.2f} (ref={float(ref_row['Success_%']):.2f}), "
            f"auc1={auc1:.2f}, auc3={auc3:.2f} (ref={float(ref_row['AUC3_%']):.2f}), auc5={auc5:.2f}"
        )
        out_rows.append({
            "mode": mode_key,
            "n_pairs": len(df_pool),
            "succ_3px_pct": round(succ_pct, 4),
            "ref_succ_3px_pct": round(float(ref_row["Success_%"]), 4),
            "auc1": round(auc1, 4),
            "auc3": round(auc3, 4),
            "ref_auc3": round(float(ref_row["AUC3_%"]), 4),
            "auc5": round(auc5, 4),
        })
    out_p = ROOT / "results" / "r3_inlier_cascade" / "hpatches_proxy_cascade_aucs.csv"
    pd.DataFrame(out_rows).to_csv(out_p, index=False)
    print(f"Saved {out_p}")


def compute_megadepth_primary_per_scene():
    df2a = pd.read_csv(ROOT / "results" / "phase4b" / "megadepth_stage2a_priority_evaluations.csv")
    df_a500 = df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 500)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_a1000 = df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 1000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)
    df_s4000 = df2a[(df2a["preset"] == "SIFT") & (df2a["N"] == 4000)].sort_values(["fname", "i", "j"]).reset_index(drop=True)

    df_pairs = df_a500[["fname", "i", "j"]].copy().reset_index(drop=True)

    # Apply exact Primary Inlier-Count Cascade (T=189 on 0015, T=144 on 0022)
    inl1 = df_a500["n_inliers"].to_numpy(dtype=float)
    err1 = df_a500["pose_err"].to_numpy(dtype=float)
    kp1 = df_a500["actual_kp"].to_numpy(dtype=float)
    inl2 = df_s4000["n_inliers"].to_numpy(dtype=float)
    err2 = df_s4000["pose_err"].to_numpy(dtype=float)
    kp2 = df_s4000["actual_kp"].to_numpy(dtype=float)

    thresh = np.where(df_a500["fname"].str.startswith("0015"), 189.0, 144.0)
    esc = inl1 < thresh
    use_s2 = esc & (inl2 > inl1)
    casc_err = np.where(use_s2, err2, err1)
    casc_kp = np.where(esc, kp1 + kp2, kp1)

    df_prim = pd.DataFrame({
        "fname": df_a500["fname"],
        "i": df_a500["i"],
        "j": df_a500["j"],
        "pose_err": casc_err,
        "cum_kp": casc_kp,
        "succ10": (casc_err < 10.0).astype(float),
    })

    # Verify against results/r3_lightglue/r3_cascade_summary.csv
    ref_sum = pd.read_csv(ROOT / "results" / "r3_lightglue" / "r3_cascade_summary.csv").set_index("method")
    ref_pool = ref_sum.loc["Cascade Non-LG (AL500->SI4k) (Pooled, T=189/144)"]
    assert abs(df_prim["succ10"].mean() * 100.0 - float(ref_pool["succ_10deg_pct"])) < 1e-6
    assert abs(df_prim["cum_kp"].mean() - float(ref_pool["cum_kp"])) < 1e-6

    def _base_df(df_b):
        return pd.DataFrame({
            "fname": df_b["fname"],
            "i": df_b["i"],
            "j": df_b["j"],
            "pose_err": df_b["pose_err"].astype(float),
            "cum_kp": df_b["actual_kp"].astype(float),
            "succ10": (df_b["pose_err"].astype(float) < 10.0).astype(float),
        })

    base_dfs = {"ALIKED-1000": _base_df(df_a1000), "SIFT-4000": _base_df(df_s4000)}

    B = 10000
    rows = []
    for scene_id in ["0015", "0022"]:
        sc_pairs = df_pairs[df_pairs["fname"].str.startswith(scene_id)].copy()
        sc_pairs["sc_cid"] = sc_pairs.groupby(["fname", "i"]).ngroup()
        sc_clusters = np.arange(sc_pairs["sc_cid"].nunique())
        sc_p2c = sc_pairs.set_index(["fname", "i", "j"])["sc_cid"].to_dict()

        rng_sc = np.random.RandomState(42)
        sampled_sc = rng_sc.randint(0, len(sc_clusters), size=(B, len(sc_clusters)))

        t_sc = df_prim[df_prim["fname"].str.startswith(scene_id)].copy().reset_index(drop=True)
        t_sc["cluster_id"] = t_sc.apply(lambda r: sc_p2c[(r["fname"], int(r["i"]), int(r["j"]))], axis=1)
        t_c = [np.where(t_sc["cluster_id"].values == c)[0] for c in sc_clusters]
        t_err = t_sc["pose_err"].values
        t_kp = t_sc["cum_kp"].values
        t_succ = t_sc["succ10"].values

        for b_name, b_full in base_dfs.items():
            b_sc = b_full[b_full["fname"].str.startswith(scene_id)].copy().reset_index(drop=True)
            b_sc["cluster_id"] = b_sc.apply(lambda r: sc_p2c[(r["fname"], int(r["i"]), int(r["j"]))], axis=1)
            b_c = [np.where(b_sc["cluster_id"].values == c)[0] for c in sc_clusters]
            b_err = b_sc["pose_err"].values
            b_kp = b_sc["cum_kp"].values
            b_succ = b_sc["succ10"].values

            obs_succ = float(np.mean(t_succ) * 100.0 - np.mean(b_succ) * 100.0)
            obs_auc10 = float((md.pose_auc(t_err, (10,))[0] - md.pose_auc(b_err, (10,))[0]) * 100.0)
            obs_kp = float(np.mean(t_kp) - np.mean(b_kp))

            d_succ = np.zeros(B, dtype=float)
            d_auc10 = np.zeros(B, dtype=float)
            d_kp = np.zeros(B, dtype=float)
            for b_idx in range(B):
                cs = sampled_sc[b_idx]
                idx_t = np.concatenate([t_c[c] for c in cs])
                idx_b = np.concatenate([b_c[c] for c in cs])
                d_succ[b_idx] = (np.mean(t_succ[idx_t]) - np.mean(b_succ[idx_b])) * 100.0
                d_auc10[b_idx] = (md.pose_auc(t_err[idx_t], (10,))[0] - md.pose_auc(b_err[idx_b], (10,))[0]) * 100.0
                d_kp[b_idx] = np.mean(t_kp[idx_t]) - np.mean(b_kp[idx_b])

            s_ci = np.percentile(d_succ, [2.5, 97.5])
            a_ci = np.percentile(d_auc10, [2.5, 97.5])
            k_ci = np.percentile(d_kp, [2.5, 97.5])
            rows.append({
                "scene": scene_id,
                "n_pairs": len(sc_pairs),
                "n_ref_clusters": len(sc_clusters),
                "method": "Inlier-Only Primary (T=189/144)",
                "baseline": b_name,
                "method_succ10_pct": round(float(np.mean(t_succ) * 100.0), 2),
                "method_auc10": round(float(md.pose_auc(t_err, (10,))[0] * 100.0), 2),
                "method_cum_kp": round(float(np.mean(t_kp)), 2),
                "baseline_succ10_pct": round(float(np.mean(b_succ) * 100.0), 2),
                "baseline_auc10": round(float(md.pose_auc(b_err, (10,))[0] * 100.0), 2),
                "baseline_kp": round(float(np.mean(b_kp)), 2),
                "delta_succ10_pct": round(obs_succ, 2),
                "delta_succ_ci95_low": round(float(s_ci[0]), 2),
                "delta_succ_ci95_high": round(float(s_ci[1]), 2),
                "delta_auc10": round(obs_auc10, 2),
                "delta_auc_ci95_low": round(float(a_ci[0]), 2),
                "delta_auc_ci95_high": round(float(a_ci[1]), 2),
                "delta_kp": round(obs_kp, 1),
                "delta_kp_ci95_low": round(float(k_ci[0]), 1),
                "delta_kp_ci95_high": round(float(k_ci[1]), 1),
            })

    out_p = ROOT / "results" / "r3_inlier_cascade" / "megadepth_primary_per_scene_bootstrap.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"Saved {out_p}")


def compute_hpatches_inlier_tuning_summary():
    """Record exact per-fold tuning Succ@3px for T=0 (ALIKED-500), T=1, and Always-Escalate."""
    df_noise = pd.read_csv(ROOT / "results" / "phase3" / "dev_noise_floor_evaluations.csv")
    map_s0, map_mean = {}, {}
    for (seq, k, preset, budget), grp in df_noise.groupby(["seq", "k", "preset", "budget"]):
        g0 = grp[grp["seed"] == 0].iloc[0]
        map_s0[(seq, k, preset, budget)] = {
            "success": float(g0["success"]),
            "n_inliers": float(g0["n_inliers"]),
        }
        map_mean[(seq, k, preset, budget)] = {
            "success": float(grp["success"].mean()),
            "n_inliers": float(grp["n_inliers"].mean()),
        }

    rows = []
    for mode_key, dmap in [("3-perm mean", map_mean), ("perm0", map_s0)]:
        for fold_idx in range(5):
            with open(ROOT / "configs" / "folds" / f"fold{fold_idx}.json", "r", encoding="utf-8") as f:
                split = json.load(f)
            tv_pairs = [(s, k) for s in sorted(split["train"] + split["val"]) for k in range(2, 7)]
            s_t0 = float(np.mean([dmap[(s, k, "ALIKED", 500)]["success"] for s, k in tv_pairs]) * 100.0)
            s_t1 = float(np.mean([
                (dmap[(s, k, "SIFT", 4000)]["success"]
                 if (dmap[(s, k, "ALIKED", 500)]["n_inliers"] < 1.0 and dmap[(s, k, "SIFT", 4000)]["n_inliers"] > dmap[(s, k, "ALIKED", 500)]["n_inliers"])
                 else dmap[(s, k, "ALIKED", 500)]["success"])
                for s, k in tv_pairs
            ]) * 100.0)
            s_all = float(np.mean([
                (dmap[(s, k, "SIFT", 4000)]["success"]
                 if dmap[(s, k, "SIFT", 4000)]["n_inliers"] > dmap[(s, k, "ALIKED", 500)]["n_inliers"]
                 else dmap[(s, k, "ALIKED", 500)]["success"])
                for s, k in tv_pairs
            ]) * 100.0)
            rows.append({
                "mode": mode_key,
                "fold": fold_idx,
                "t0_al500_succ_pct": round(s_t0, 2),
                "t1_succ_pct": round(s_t1, 2),
                "always_esc_succ_pct": round(s_all, 2),
                "t0_minus_always_esc": round(s_t0 - s_all, 2),
                "abs_deficit": round(max(0.0, s_all - s_t0), 2),
            })
    out_p = ROOT / "results" / "r3_inlier_cascade" / "hpatches_inlier_tuning_summary.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    compute_hpatches_proxy_aucs()
    compute_megadepth_primary_per_scene()
    compute_hpatches_inlier_tuning_summary()
