"""
R3-2 Step 2: Cold-cache latency benchmark on the exact 150-pair MegaDepth subset
from scripts/run_timing_final.py (seed=0, n_pairs=150, warmup=5) for the primary
cross-scene accuracy-calibrated Inlier-Count Cascade (ALIKED-500 -> SIFT-4000,
T=189 on Scene 0015, T=144 on Scene 0022).

Times in the same session:
  - ALIKED-500 (GPU, control)
  - ALIKED-1000 (GPU, control)
  - ALIKED-1000+LG (CUDA, same-session reference for paired CI)
  - Inlier Cascade (AL500->SI4k, T=189/144) (GPU+CPU)

Saves per-pair progress and resumes automatically if interrupted.
Outputs (new directory):
  - results/r3_inlier_cascade/timing/timing_per_pair.csv
  - results/r3_inlier_cascade/timing/timing_summary.csv
  - results/r3_inlier_cascade/timing/paired_timing_ci.csv
  - results/r3_inlier_cascade/timing/timing_environment.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import kornia.feature as KF
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import megadepth as md  # noqa: E402
from eval_lightglue_r3 import estimate_pose_with_inliers  # noqa: E402
from run_timing_final import (  # noqa: E402
    _bootstrap_mean_ci,
    _collect_environment,
    _configure_aliked_gpu,
    _extract_cold_pool,
    _match_from_pools,
    _time_fixed_method,
)
from run_timing_r3_lightglue import _time_lg_fixed  # noqa: E402


def _time_inlier_cascade_al500_si4k(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    threshold: int,
    gpu_presets: set[str],
) -> dict:
    use_cuda = "ALIKED" in gpu_presets and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_total_0 = time.perf_counter()

    # Stage 1: ALIKED-500 (GPU)
    p0_al, e0_al = _extract_cold_pool(img0, "ALIKED", gpu_presets)
    p1_al, e1_al = _extract_cold_pool(img1, "ALIKED", gpu_presets)
    ext_ms = e0_al + e1_al

    pts0_1, pts1_1, kp1, match_ms = _match_from_pools(p0_al, p1_al, "ALIKED", 500)
    t_p1 = time.perf_counter()
    _, inl1 = estimate_pose_with_inliers(pts0_1, pts1_1, K0, K1)
    pose_ms = (time.perf_counter() - t_p1) * 1000.0

    cum_kp = kp1
    escalate = inl1 < threshold
    if escalate:
        # Stage 2: SIFT-4000 (CPU)
        p0_si, e0_si = _extract_cold_pool(img0, "SIFT", gpu_presets)
        p1_si, e1_si = _extract_cold_pool(img1, "SIFT", gpu_presets)
        ext_ms += e0_si + e1_si

        pts0_2, pts1_2, kp2, m2_ms = _match_from_pools(p0_si, p1_si, "SIFT", 4000)
        match_ms += m2_ms

        t_p2 = time.perf_counter()
        _, _ = estimate_pose_with_inliers(pts0_2, pts1_2, K0, K1)
        pose_ms += (time.perf_counter() - t_p2) * 1000.0
        cum_kp += kp2

    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
    return {
        "total_ms": total_ms,
        "extraction_ms": ext_ms,
        "matching_ms": match_ms,
        "ransac_pose_ms": pose_ms,
        "stage2_ran": bool(escalate),
        "cum_kp": cum_kp,
        "peak_vram_mb": float(peak_vram),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t-0015", type=int, default=189)
    parser.add_argument("--t-0022", type=int, default=144)
    parser.add_argument("--full-esc-pct", type=float, default=None, help="Full 1500-pair escalation % for post-stratification (auto-read from r3_cascade_summary.csv if omitted)")
    parser.add_argument("--n-pairs", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cv2-threads", type=int, default=12)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="results/r3_inlier_cascade/timing")
    args = parser.parse_args()

    if args.full_esc_pct is None:
        r3_sum = Path("results/r3_lightglue/r3_cascade_summary.csv")
        if r3_sum.exists():
            df_s = pd.read_csv(r3_sum)
            sub = df_s[df_s["method"].str.startswith("Cascade Non-LG (AL500->SI4k) (Pooled")]
            if len(sub) > 0:
                args.full_esc_pct = float(sub.iloc[0]["esc_pct"])
        if args.full_esc_pct is None:
            args.full_esc_pct = 83.66666666666667

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_pair_csv = out_dir / "timing_per_pair.csv"
    summary_csv = out_dir / "timing_summary.csv"
    paired_csv = out_dir / "paired_timing_ci.csv"
    env_json = out_dir / "timing_environment.json"

    env_info = _collect_environment(args.cv2_threads, args.torch_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_presets = {"ALIKED"} if device == "cuda" else set()
    _configure_aliked_gpu(device)
    lg_model = KF.LightGlue("aliked").to(device).eval()

    all_pairs = md.list_pairs()
    rng = np.random.RandomState(args.seed)
    timed_indices = rng.choice(len(all_pairs), size=args.n_pairs, replace=False)
    timed_set = set(int(x) for x in timed_indices)
    remaining = np.array([idx for idx in range(len(all_pairs)) if idx not in timed_set])
    warmup_indices = rng.choice(remaining, size=args.warmup, replace=False) if args.warmup > 0 else np.array([], dtype=int)

    warmup_pairs = [all_pairs[int(i)] for i in warmup_indices]
    timed_pairs = [all_pairs[int(i)] for i in timed_indices]

    print("=" * 72)
    print("R3-2 INLIER-COUNT CASCADE (AL500->SI4K) COLD-CACHE LATENCY BENCHMARK")
    print(f"  Device:       {device} ({env_info['gpu_model']}, CUDA {env_info['cuda_version']})")
    print(f"  torch / cv2:  {env_info['torch_version']} / {env_info['cv2_version']}")
    print(f"  Timed pairs:  {len(timed_pairs)} (seed={args.seed}), Warmup: {len(warmup_pairs)}")
    print(f"  Thresholds:   0015={args.t_0015}, 0022={args.t_0022} (full-set esc={args.full_esc_pct:.2f}%)")
    print(f"  Out dir:      {out_dir}")
    print("=" * 72, flush=True)

    def run_pair(p_idx, fname, i, j, warmup=False):
        t_ld0 = time.perf_counter()
        img0, K0 = md.load_image(fname, i)
        img1, K1 = md.load_image(fname, j)
        load_ms = (time.perf_counter() - t_ld0) * 1000.0
        scene = fname.split("_")[0]
        t_scene = args.t_0015 if scene == "0015" else args.t_0022

        outputs = [
            ("ALIKED-500", "GPU", _time_fixed_method(img0, img1, K0, K1, "ALIKED", 500, gpu_presets)),
            ("ALIKED-1000", "GPU", _time_fixed_method(img0, img1, K0, K1, "ALIKED", 1000, gpu_presets)),
            ("ALIKED-1000+LG", device.upper(), _time_lg_fixed(img0, img1, K0, K1, lg_model, 1000, device)),
            ("Inlier Cascade (AL500->SI4k, T=189/144)", "GPU+CPU", _time_inlier_cascade_al500_si4k(img0, img1, K0, K1, t_scene, gpu_presets)),
        ]
        if warmup:
            return []

        rows = []
        for m_name, m_dev, res in outputs:
            rows.append({
                "pair_idx": p_idx,
                "fname": fname,
                "i": i,
                "j": j,
                "scene": scene,
                "load_resize_ms": load_ms,
                "method": m_name,
                "device": m_dev,
                "total_ms": res["total_ms"],
                "extraction_ms": res["extraction_ms"],
                "matching_ms": res["matching_ms"],
                "ransac_pose_ms": res["ransac_pose_ms"],
                "stage2_ran": res["stage2_ran"],
                "cum_kp": res["cum_kp"],
                "peak_vram_mb": res["peak_vram_mb"],
            })
        return rows

    done_indices = set()
    if per_pair_csv.exists():
        df_ex = pd.read_csv(per_pair_csv)
        done_indices = set(df_ex["pair_idx"].astype(int).unique())
        print(f"Resuming: found {len(done_indices)}/{len(timed_pairs)} pairs already timed.")

    print(f"Running {len(warmup_pairs)} warm-up pairs (discarded)...")
    for w_idx, (fname, i, j) in enumerate(warmup_pairs):
        run_pair(w_idx, fname, i, j, warmup=True)

    t0 = time.perf_counter()
    for p_idx, (fname, i, j) in enumerate(timed_pairs):
        if p_idx in done_indices:
            continue
        rows = run_pair(p_idx, fname, i, j, warmup=False)
        pd.DataFrame(rows).to_csv(per_pair_csv, mode="a", header=not per_pair_csv.exists(), index=False)
        if (p_idx + 1) % 10 == 0 or (p_idx + 1) == len(timed_pairs):
            elapsed = time.perf_counter() - t0
            print(f"  [{p_idx + 1:3d}/{len(timed_pairs)}] elapsed={elapsed:.1f}s", flush=True)

    df_all = pd.read_csv(per_pair_csv)
    method_order = [
        "ALIKED-500",
        "ALIKED-1000",
        "ALIKED-1000+LG",
        "Inlier Cascade (AL500->SI4k, T=189/144)",
    ]
    summary_rows = []
    for m_name in method_order:
        sub = df_all[df_all["method"] == m_name]
        if len(sub) == 0:
            continue
        tot = sub["total_ms"].to_numpy(dtype=np.float64)
        ci_lo, ci_hi = _bootstrap_mean_ci(tot, n_boot=10000, seed=42)
        post_strat = np.nan
        if "Cascade" in m_name:
            stop_arr = sub[sub["stage2_ran"] == False]["total_ms"].to_numpy(dtype=np.float64)
            esc_arr = sub[sub["stage2_ran"] == True]["total_ms"].to_numpy(dtype=np.float64)
            if len(stop_arr) > 0 and len(esc_arr) > 0:
                p_esc = args.full_esc_pct / 100.0
                post_strat = float((1.0 - p_esc) * stop_arr.mean() + p_esc * esc_arr.mean())
        summary_rows.append({
            "method": m_name,
            "device": sub["device"].iloc[0],
            "n_pairs": len(sub),
            "mean_ms": float(np.mean(tot)),
            "mean_ci95_low_ms": ci_lo,
            "mean_ci95_high_ms": ci_hi,
            "median_ms": float(np.median(tot)),
            "p95_ms": float(np.percentile(tot, 95)),
            "post_strat_mean_ms": post_strat,
            "mean_extraction_ms": float(sub["extraction_ms"].mean()),
            "mean_matching_ms": float(sub["matching_ms"].mean()),
            "mean_ransac_pose_ms": float(sub["ransac_pose_ms"].mean()),
            "stage2_run_rate_pct": float(sub["stage2_ran"].mean() * 100.0),
            "mean_cum_kp": float(sub["cum_kp"].mean()),
            "peak_vram_mb": float(sub["peak_vram_mb"].max()),
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(summary_csv, index=False)

    # Paired bootstrap CI: Inlier Cascade - ALIKED-1000+LG
    casc_df = df_all[df_all["method"] == "Inlier Cascade (AL500->SI4k, T=189/144)"].sort_values("pair_idx")
    lg1k_df = df_all[df_all["method"] == "ALIKED-1000+LG"].sort_values("pair_idx")
    diff = casc_df["total_ms"].to_numpy(dtype=np.float64) - lg1k_df["total_ms"].to_numpy(dtype=np.float64)
    rng_b = np.random.RandomState(42)
    boot_m = np.array([rng_b.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    p_lo, p_hi = np.percentile(boot_m, [2.5, 97.5])
    df_paired = pd.DataFrame([{
        "comparison": "Inlier Cascade (AL500->SI4k, T=189/144) - ALIKED-1000+LG",
        "n_pairs": len(diff),
        "mean_diff_ms": float(diff.mean()),
        "ci95_low_ms": float(p_lo),
        "ci95_high_ms": float(p_hi),
    }])
    df_paired.to_csv(paired_csv, index=False)

    env_info.update({
        "t_0015": args.t_0015,
        "t_0022": args.t_0022,
        "full_esc_pct": args.full_esc_pct,
        "n_pairs": len(timed_pairs),
        "warmup_pairs": len(warmup_pairs),
        "seed": args.seed,
    })
    env_json.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n=== R3-2 INLIER CASCADE LATENCY SUMMARY (MS, EXCLUDING LOAD/RESIZE) ===")
    print(df_sum[["method", "device", "n_pairs", "mean_ms", "median_ms", "p95_ms", "post_strat_mean_ms", "stage2_run_rate_pct"]].round(2).to_string(index=False))
    print("\n=== PAIRED LATENCY CI VS ALIKED-1000+LG ===")
    print(df_paired.round(2).to_string(index=False))
    print(f"Saved: {per_pair_csv}, {summary_csv}, {paired_csv}, {env_json}")


if __name__ == "__main__":
    main()
