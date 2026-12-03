"""
Read-only CSV analysis for Section D controls v2 (does NOT modify d_controls.py
or recompute features/matching). Reads only:
  results/phase4b/megadepth_stage2a_priority_evaluations.csv
Outputs:
  - Plain-text summary tables to stdout
  - results/phase5b/d_controls_v2_summary.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import megadepth as md

INPUT_CSV = ROOT / "results" / "phase4b" / "megadepth_stage2a_priority_evaluations.csv"
OUT_CSV = Path(__file__).resolve().parent / "d_controls_v2_summary.csv"


def eval_subset(
    mask: np.ndarray,
    stop_mask: np.ndarray,
    p_a500: np.ndarray,
    err_a500: np.ndarray,
    act_a500: np.ndarray,
    p_s4000: np.ndarray,
    err_s4000: np.ndarray,
    act_s4000: np.ndarray,
) -> dict:
    """Evaluate cascade outcomes on the boolean subset `mask`."""
    idx = np.flatnonzero(mask)
    st = stop_mask[idx]
    esc = ~st

    use_a500 = p_a500[idx] >= p_s4000[idx]
    err_esc = np.where(use_a500, err_a500[idx], err_s4000[idx])
    err = np.where(st, err_a500[idx], err_esc)
    kp = np.where(st, act_a500[idx], act_a500[idx] + act_s4000[idx])

    n_tot = len(idx)
    n_esc = int(esc.sum())
    esc_pct = float(n_esc / n_tot * 100.0)
    succ10 = float((err < 10.0).mean() * 100.0)
    auc10 = float(md.pose_auc(err)[1] * 100.0)
    cum_kp = float(kp.mean())

    return {
        "n_pairs": n_tot,
        "n_esc": n_esc,
        "esc_pct": round(esc_pct, 2),
        "Succ@10deg": round(succ10, 2),
        "AUC@10deg": round(auc10, 2),
        "Cum_KP": round(cum_kp, 2),
    }


def main() -> None:
    df2a = pd.read_csv(INPUT_CSV)
    df_a500 = (
        df2a[(df2a["preset"] == "ALIKED") & (df2a["N"] == 500)]
        .sort_values(["fname", "i", "j"])
        .reset_index(drop=True)
    )
    df_s4000 = (
        df2a[(df2a["preset"] == "SIFT") & (df2a["N"] == 4000)]
        .sort_values(["fname", "i", "j"])
        .reset_index(drop=True)
    )

    assert len(df_a500) == 1500 and len(df_s4000) == 1500
    assert (df_a500[["fname", "i", "j"]].values == df_s4000[["fname", "i", "j"]].values).all()

    p_a500 = df_a500["p_epi"].to_numpy(dtype=np.float64)
    err_a500 = df_a500["pose_err"].to_numpy(dtype=np.float64)
    act_a500 = df_a500["actual_kp"].to_numpy(dtype=np.float64)
    inl_a500 = df_a500["n_inliers"].to_numpy(dtype=np.float64)

    p_s4000 = df_s4000["p_epi"].to_numpy(dtype=np.float64)
    err_s4000 = df_s4000["pose_err"].to_numpy(dtype=np.float64)
    act_s4000 = df_s4000["actual_kp"].to_numpy(dtype=np.float64)

    mask_all = np.ones(len(df_a500), dtype=bool)
    mask_0015 = df_a500["fname"].str.startswith("0015").to_numpy()
    mask_0022 = df_a500["fname"].str.startswith("0022").to_numpy()
    assert int(mask_0015.sum()) == 600 and int(mask_0022.sum()) == 900

    # Normal Cascade C6 (tau=0.40): stop when P_epi >= 0.40, escalate when P_epi < 0.40
    stop_c6 = p_a500 >= 0.40
    stop_rate_0015 = float(np.mean(stop_c6[mask_0015]))
    stop_rate_0022 = float(np.mean(stop_c6[mask_0022]))

    # 1. Fixed-threshold Anti-Cascade: escalate when P_epi >= 0.40 (so stop when P_epi < 0.40)
    stop_anti_fixed = p_a500 < 0.40

    anti_rows = []
    for scene_lbl, m in [("0015", mask_0015), ("0022", mask_0022), ("Overall", mask_all)]:
        r = eval_subset(m, stop_anti_fixed, p_a500, err_a500, act_a500, p_s4000, err_s4000, act_s4000)
        anti_rows.append({
            "method": "Anti-Cascade (fixed P_epi>=0.40)",
            "scene": scene_lbl,
            "threshold": "P_epi >= 0.40",
            "escalation %": f"{r['esc_pct']:.2f} ({r['n_esc']}/{r['n_pairs']})",
            "Succ@10deg": r["Succ@10deg"],
            "AUC@10deg": r["AUC@10deg"],
            "Cum_KP": r["Cum_KP"],
        })

    # Reference: Normal Cascade C6 (tau=0.40)
    c6_rows = []
    for scene_lbl, m in [("0015", mask_0015), ("0022", mask_0022), ("Overall", mask_all)]:
        r = eval_subset(m, stop_c6, p_a500, err_a500, act_a500, p_s4000, err_s4000, act_s4000)
        c6_rows.append({
            "method": "Cascade C6 (ref, P_epi<0.40)",
            "scene": scene_lbl,
            "threshold": "P_epi < 0.40",
            "escalation %": f"{r['esc_pct']:.2f} ({r['n_esc']}/{r['n_pairs']})",
            "Succ@10deg": r["Succ@10deg"],
            "AUC@10deg": r["AUC@10deg"],
            "Cum_KP": r["Cum_KP"],
        })

    # 2. Inlier-count-only cascade (leak-free cross-scene + fixed 125)
    th_inl_from_0015 = float(np.percentile(inl_a500[mask_0015], (1.0 - stop_rate_0015) * 100.0))
    th_inl_from_0022 = float(np.percentile(inl_a500[mask_0022], (1.0 - stop_rate_0022) * 100.0))

    stop_inl_cross = np.zeros(len(df_a500), dtype=bool)
    stop_inl_cross[mask_0015] = inl_a500[mask_0015] >= th_inl_from_0022  # tuned on 0022 -> applied to 0015
    stop_inl_cross[mask_0022] = inl_a500[mask_0022] >= th_inl_from_0015  # tuned on 0015 -> applied to 0022

    stop_inl_125 = inl_a500 >= 125.0

    inl_rows = []
    cross_specs = [
        ("0015", mask_0015, f"{th_inl_from_0022:.2f} (from 0022)"),
        ("0022", mask_0022, f"{th_inl_from_0015:.2f} (from 0015)"),
        ("Overall", mask_all, f"{th_inl_from_0022:.2f}/{th_inl_from_0015:.2f} (cross)"),
    ]
    for scene_lbl, m, th_lbl in cross_specs:
        r = eval_subset(m, stop_inl_cross, p_a500, err_a500, act_a500, p_s4000, err_s4000, act_s4000)
        inl_rows.append({
            "method": "Inlier-Only (Cross-Scene)",
            "scene": scene_lbl,
            "threshold": th_lbl,
            "escalation %": f"{r['esc_pct']:.2f} ({r['n_esc']}/{r['n_pairs']})",
            "Succ@10deg": r["Succ@10deg"],
            "AUC@10deg": r["AUC@10deg"],
            "Cum_KP": r["Cum_KP"],
        })

    for scene_lbl, m in [("0015", mask_0015), ("0022", mask_0022), ("Overall", mask_all)]:
        r = eval_subset(m, stop_inl_125, p_a500, err_a500, act_a500, p_s4000, err_s4000, act_s4000)
        inl_rows.append({
            "method": "Inlier-Only (Fixed 125)",
            "scene": scene_lbl,
            "threshold": "125 (fixed)",
            "escalation %": f"{r['esc_pct']:.2f} ({r['n_esc']}/{r['n_pairs']})",
            "Succ@10deg": r["Succ@10deg"],
            "AUC@10deg": r["AUC@10deg"],
            "Cum_KP": r["Cum_KP"],
        })

    df_anti = pd.DataFrame(anti_rows + c6_rows)
    df_inl = pd.DataFrame(inl_rows)
    df_all = pd.concat([df_anti, df_inl], ignore_index=True)
    df_all.to_csv(OUT_CSV, index=False)

    print("=== 1. FIXED-THRESHOLD ANTI-CASCADE (escalate when P_epi >= 0.40) + C6 REFERENCE ===")
    print(df_anti.to_string(index=False))
    print("\n=== 2. INLIER-COUNT-ONLY CASCADE (SEPARATE SCENES 0015 / 0022 + OVERALL) ===")
    print(f"(Exact cross-scene percentile thresholds: from_0015={th_inl_from_0015:.4f}, from_0022={th_inl_from_0022:.4f})")
    print(df_inl.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
