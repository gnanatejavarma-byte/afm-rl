"""
R3-1 Step 3: Cold-cache GPU latency benchmark on the exact 150-pair MegaDepth subset
from scripts/run_timing_final.py (seed=0, n_pairs=150, warmup=5).

Times in one session:
  - ALIKED-500 (no LG, sanity check)
  - ALIKED-1000 (no LG, sanity check)
  - ALIKED-500+LG
  - ALIKED-1000+LG
  - ALIKED-2000+LG
  - Cascade LG (ALIKED-500+LG -> ALIKED-2000+LG, escalating when stage-1 inliers < T)

Saves per-pair progress incrementally and resumes automatically if interrupted.
Outputs:
  - results/r3_lightglue/timing_r3/timing_per_pair.csv
  - results/r3_lightglue/timing_r3/timing_summary.csv
  - results/r3_lightglue/timing_r3/timing_environment.json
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
from eval_lightglue_r3 import estimate_pose_with_inliers, match_lightglue  # noqa: E402
from run_timing_final import (  # noqa: E402
    _bootstrap_mean_ci,
    _collect_environment,
    _configure_aliked_gpu,
    _extract_cold_pool,
    _time_fixed_method,
)


def _sync_cuda(use_cuda: bool) -> None:
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_lg_fixed(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    lg_model,
    n_kp: int,
    device: str,
) -> dict:
    use_cuda = device == "cuda" and torch.cuda.is_available()
    gpu_presets = {"ALIKED"} if use_cuda else set()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_total_0 = time.perf_counter()
    p0, e0 = _extract_cold_pool(img0, "ALIKED", gpu_presets)
    p1, e1 = _extract_cold_pool(img1, "ALIKED", gpu_presets)
    ext_ms = e0 + e1

    n0 = min(n_kp, len(p0["pts"]))
    n1 = min(n_kp, len(p1["pts"]))
    pts0, desc0 = p0["pts"][:n0], (p0["desc"][:n0] if n0 else None)
    pts1, desc1 = p1["pts"][:n1], (p1["desc"][:n1] if n1 else None)
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    _sync_cuda(use_cuda)
    t_m0 = time.perf_counter()
    m_pts0, m_pts1 = match_lightglue(lg_model, pts0, desc0, h0, w0, pts1, desc1, h1, w1, device)
    _sync_cuda(use_cuda)
    match_ms = (time.perf_counter() - t_m0) * 1000.0

    t_p0 = time.perf_counter()
    _, _ = estimate_pose_with_inliers(m_pts0, m_pts1, K0, K1)
    pose_ms = (time.perf_counter() - t_p0) * 1000.0
    total_ms = (time.perf_counter() - t_total_0) * 1000.0

    peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
    actual_kp = min(n0, n1)
    return {
        "total_ms": total_ms,
        "extraction_ms": ext_ms,
        "matching_ms": match_ms,
        "ransac_pose_ms": pose_ms,
        "stage2_ran": False,
        "cum_kp": actual_kp,
        "peak_vram_mb": float(peak_vram),
    }


def _time_lg_cascade(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    lg_model,
    threshold: int,
    device: str,
) -> dict:
    use_cuda = device == "cuda" and torch.cuda.is_available()
    gpu_presets = {"ALIKED"} if use_cuda else set()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_total_0 = time.perf_counter()
    # Stage 1: ALIKED-500 + LightGlue (cold extraction cached within pair, matching run_timing_final.py)
    p0, e0 = _extract_cold_pool(img0, "ALIKED", gpu_presets)
    p1, e1 = _extract_cold_pool(img1, "ALIKED", gpu_presets)
    ext_ms = e0 + e1

    n0_1 = min(500, len(p0["pts"]))
    n1_1 = min(500, len(p1["pts"]))
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    _sync_cuda(use_cuda)
    t_m1 = time.perf_counter()
    m1_0, m1_1 = match_lightglue(
        lg_model,
        p0["pts"][:n0_1],
        p0["desc"][:n0_1] if n0_1 else None,
        h0,
        w0,
        p1["pts"][:n1_1],
        p1["desc"][:n1_1] if n1_1 else None,
        h1,
        w1,
        device,
    )
    _sync_cuda(use_cuda)
    match_ms = (time.perf_counter() - t_m1) * 1000.0

    t_p1 = time.perf_counter()
    _, inl1 = estimate_pose_with_inliers(m1_0, m1_1, K0, K1)
    pose_ms = (time.perf_counter() - t_p1) * 1000.0

    cum_kp = min(n0_1, n1_1)
    escalate = inl1 < threshold
    if escalate:
        n0_2 = min(2000, len(p0["pts"]))
        n1_2 = min(2000, len(p1["pts"]))
        _sync_cuda(use_cuda)
        t_m2 = time.perf_counter()
        m2_0, m2_1 = match_lightglue(
            lg_model,
            p0["pts"][:n0_2],
            p0["desc"][:n0_2] if n0_2 else None,
            h0,
            w0,
            p1["pts"][:n1_2],
            p1["desc"][:n1_2] if n1_2 else None,
            h1,
            w1,
            device,
        )
        _sync_cuda(use_cuda)
        match_ms += (time.perf_counter() - t_m2) * 1000.0

        t_p2 = time.perf_counter()
        _, _ = estimate_pose_with_inliers(m2_0, m2_1, K0, K1)
        pose_ms += (time.perf_counter() - t_p2) * 1000.0
        cum_kp += min(n0_2, n1_2)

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
    parser.add_argument("--t-0015", type=int, default=None, help="Threshold T applied to Scene 0015 (auto-loaded from r3_cascade_pairs.csv if omitted)")
    parser.add_argument("--t-0022", type=int, default=None, help="Threshold T applied to Scene 0022 (auto-loaded from r3_cascade_pairs.csv if omitted)")
    parser.add_argument("--cascade-pairs", type=str, default="results/r3_lightglue/r3_cascade_pairs.csv")
    parser.add_argument("--n-pairs", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cv2-threads", type=int, default=12)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default="results/r3_lightglue/timing_r3")
    args = parser.parse_args()

    if args.t_0015 is None or args.t_0022 is None:
        cp_path = Path(args.cascade_pairs)
        if not cp_path.exists():
            raise FileNotFoundError(f"Pass --t-0015 and --t-0022 explicitly, or run analyze_cascade_r3.py first to generate {cp_path}")
        df_cp = pd.read_csv(cp_path)
        args.t_0015 = int(df_cp[df_cp["fname"].str.startswith("0015")]["t_applied"].iloc[0])
        args.t_0022 = int(df_cp[df_cp["fname"].str.startswith("0022")]["t_applied"].iloc[0])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_pair_csv = out_dir / "timing_per_pair.csv"
    summary_csv = out_dir / "timing_summary.csv"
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
    print("R3-1 COLD-CACHE GPU LATENCY BENCHMARK (LIGHTGLUE + SANITY CHECKS)")
    print(f"  Device:       {device} ({env_info['gpu_model']}, CUDA {env_info['cuda_version']})")
    print(f"  torch / cv2:  {env_info['torch_version']} / {env_info['cv2_version']}")
    print(f"  Timed pairs:  {len(timed_pairs)} (seed={args.seed}), Warmup: {len(warmup_pairs)}")
    print(f"  Cascade T:    0015={args.t_0015}, 0022={args.t_0022}")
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
            ("ALIKED-500+LG", device.upper(), _time_lg_fixed(img0, img1, K0, K1, lg_model, 500, device)),
            ("ALIKED-1000+LG", device.upper(), _time_lg_fixed(img0, img1, K0, K1, lg_model, 1000, device)),
            ("ALIKED-2000+LG", device.upper(), _time_lg_fixed(img0, img1, K0, K1, lg_model, 2000, device)),
            ("Cascade LG (500->2000)", device.upper(), _time_lg_cascade(img0, img1, K0, K1, lg_model, t_scene, device)),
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
        "ALIKED-500+LG",
        "ALIKED-1000+LG",
        "ALIKED-2000+LG",
        "Cascade LG (500->2000)",
    ]
    summary_rows = []
    for m_name in method_order:
        sub = df_all[df_all["method"] == m_name]
        if len(sub) == 0:
            continue
        tot = sub["total_ms"].to_numpy(dtype=np.float64)
        ci_lo, ci_hi = _bootstrap_mean_ci(tot, n_boot=10000, seed=42)
        summary_rows.append({
            "method": m_name,
            "device": sub["device"].iloc[0],
            "n_pairs": len(sub),
            "mean_ms": float(np.mean(tot)),
            "mean_ci95_low_ms": ci_lo,
            "mean_ci95_high_ms": ci_hi,
            "median_ms": float(np.median(tot)),
            "p95_ms": float(np.percentile(tot, 95)),
            "mean_extraction_ms": float(sub["extraction_ms"].mean()),
            "mean_matching_ms": float(sub["matching_ms"].mean()),
            "mean_ransac_pose_ms": float(sub["ransac_pose_ms"].mean()),
            "stage2_run_rate_pct": float(sub["stage2_ran"].mean() * 100.0),
            "mean_cum_kp": float(sub["cum_kp"].mean()),
            "peak_vram_mb": float(sub["peak_vram_mb"].max()),
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(summary_csv, index=False)
    env_info.update({
        "t_0015": args.t_0015,
        "t_0022": args.t_0022,
        "n_pairs": len(timed_pairs),
        "warmup_pairs": len(warmup_pairs),
        "seed": args.seed,
    })
    env_json.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n=== R3-1 LATENCY SUMMARY (MS, EXCLUDING LOAD/RESIZE) ===")
    print(df_sum[["method", "device", "n_pairs", "mean_ms", "median_ms", "p95_ms", "stage2_run_rate_pct"]].round(2).to_string(index=False))
    print(f"Saved: {per_pair_csv}, {summary_csv}, {env_json}")


if __name__ == "__main__":
    main()
