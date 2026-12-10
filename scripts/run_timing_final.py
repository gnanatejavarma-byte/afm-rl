"""Final cold-cache MegaDepth-1500 latency benchmark using exact accuracy-eval functions."""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import stable_baselines3
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import megadepth as md  # noqa: E402
import pipeline_utils as pu  # noqa: E402
from image_stats import compute_pair_stats, normalize_stats  # noqa: E402
from level2_env import (  # noqa: E402
    DEFAULT_LAMBDA,
    MATCH_NORM,
    MAX_STEPS,
    N_PRESETS,
    STEP_SIZES,
    build_level2_obs,
)
from megadepth_eval_env import compute_epipolar_proxy  # noqa: E402

try:
    import kornia
except ImportError:
    kornia = None

# Full 1,500-pair Stage-1 stop rate from results/phase5b/c3_sensitivity_table_all_cascades.csv
# (rows 46 and 70: C4 tau=0.40 and C6 tau=0.40 both have 59.4667% = 892/1500)
FULL_1500_STAGE1_STOP_RATE_PCT = 59.47

METHOD_DEFS = [
    ("SIFT-4000", "CPU"),
    ("ALIKED-500", "GPU"),
    ("ALIKED-1000", "GPU"),
    ("AFM-RL v1", "GPU+CPU"),
    ("Cascade C4 (fold-selected)", "GPU+CPU"),
    ("Cascade C6 (tau=0.40)", "GPU+CPU"),
    ("Always-Both", "GPU+CPU"),
]

SIFT_EXTRA_METHOD_DEFS = [
    ("SIFT-500", "CPU"),
    ("SIFT-1000", "CPU"),
    ("SIFT-2000", "CPU"),
]

C2_EXTRA_METHOD_DEFS = [
    ("Cascade C2 (fold4)", "GPU+CPU"),
]


def _sync_cuda(use_cuda: bool) -> None:
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def _configure_aliked_gpu(device: str) -> None:
    """Move pu's cached ALIKED model to CUDA with a forward pre-hook so pu._build_pool runs on GPU."""
    if device != "cuda" or not torch.cuda.is_available():
        return
    model = pu._get_learned_model("ALIKED").to(device).eval()

    def _to_device_hook(_mod, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            return (inputs[0].to(device),) + inputs[1:]
        return inputs

    if not getattr(model, "_timing_cuda_hook_registered", False):
        model.register_forward_pre_hook(_to_device_hook)
        model._timing_cuda_hook_registered = True


def _get_cpu_model_windows() -> str:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(val).strip()
    except Exception:
        return platform.processor() or "UNKNOWN"


def _get_power_plan_windows() -> str:
    if platform.system().lower() != "windows":
        return "N/A (non-Windows)"
    try:
        out = subprocess.check_output(
            ["powercfg", "/getactivescheme"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        ).strip()
        return out
    except Exception as exc:
        return f"UNKNOWN ({exc})"


def _collect_environment(cv2_threads_req: int, torch_threads_req: int | None) -> dict:
    if cv2_threads_req is not None:
        cv2.setNumThreads(cv2_threads_req)
    if torch_threads_req is not None:
        torch.set_num_threads(torch_threads_req)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": _get_cpu_model_windows(),
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "None",
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cv2_version": cv2.__version__,
        "kornia_version": getattr(kornia, "__version__", "unknown") if kornia else "missing",
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "cv2_num_threads": int(cv2.getNumThreads()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "power_plan": _get_power_plan_windows(),
    }


def _extract_cold_pool(img: np.ndarray, preset: str, gpu_presets: set[str]) -> tuple[dict, float]:
    """Run exact pool builder from pipeline_utils + 4000 cap matching get_megadepth_pool."""
    use_cuda = preset in gpu_presets and torch.cuda.is_available()
    _sync_cuda(use_cuda)
    t0 = time.perf_counter()
    p = pu._build_pool(img, preset)
    pts = p["pts"][:4000]
    desc = p["desc"][:4000] if p["desc"] is not None else None
    _sync_cuda(use_cuda)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {"pts": pts, "desc": desc}, dt_ms


def _match_from_pools(p0: dict, p1: dict, preset: str, n_kp: int) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run exact slicing + pu.match_ratio matching src/megadepth_eval_env.py:138-159."""
    t0 = time.perf_counter()
    n0 = min(n_kp, len(p0["pts"]))
    n1 = min(n_kp, len(p1["pts"]))
    d0 = p0["desc"][:n0] if n0 else None
    d1 = p1["desc"][:n1] if n1 else None
    good = pu.match_ratio(d0, d1, preset, matcher="BF", ratio=0.75)
    if good:
        pts0 = np.float32([p0["pts"][m.queryIdx] for m in good])
        pts1 = np.float32([p1["pts"][m.trainIdx] for m in good])
    else:
        pts0 = pts1 = np.zeros((0, 2), dtype=np.float32)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return pts0, pts1, min(n0, n1), dt_ms


def _run_stage_with_proxy(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    preset: str,
    n_kp: int,
    episode_pools: dict,
    gpu_presets: set[str],
) -> dict:
    """Execute extract (cold once per preset in episode) -> pu.match_ratio -> compute_epipolar_proxy."""
    ext_ms = 0.0
    if (0, preset) not in episode_pools:
        episode_pools[(0, preset)], e0 = _extract_cold_pool(img0, preset, gpu_presets)
        ext_ms += e0
    if (1, preset) not in episode_pools:
        episode_pools[(1, preset)], e1 = _extract_cold_pool(img1, preset, gpu_presets)
        ext_ms += e1

    pts0, pts1, actual_kp, match_ms = _match_from_pools(
        episode_pools[(0, preset)], episode_pools[(1, preset)], preset, n_kp
    )

    t0 = time.perf_counter()
    proxy_res = compute_epipolar_proxy(pts0, pts1, K0, K1)
    proxy_ms = (time.perf_counter() - t0) * 1000.0

    pool_size = min(len(episode_pools[(0, preset)]["pts"]), len(episode_pools[(1, preset)]["pts"]))
    return {
        "pts0": pts0,
        "pts1": pts1,
        "actual_kp": actual_kp,
        "pool_size": pool_size,
        "proxy_res": proxy_res,
        "ext_ms": ext_ms,
        "match_ms": match_ms,
        "proxy_ms": proxy_ms,
        "stage_ms": ext_ms + match_ms + proxy_ms,
    }


def _time_fixed_method(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    preset: str,
    n_kp: int,
    gpu_presets: set[str],
) -> dict:
    use_cuda = preset in gpu_presets and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_total_0 = time.perf_counter()
    p0, e0 = _extract_cold_pool(img0, preset, gpu_presets)
    p1, e1 = _extract_cold_pool(img1, preset, gpu_presets)
    ext_ms = e0 + e1

    pts0, pts1, actual_kp, match_ms = _match_from_pools(p0, p1, preset, n_kp)

    t_pose0 = time.perf_counter()
    _ = md.estimate_pose(pts0, pts1, K0, K1)
    pose_ms = (time.perf_counter() - t_pose0) * 1000.0
    total_ms = (time.perf_counter() - t_total_0) * 1000.0

    peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
    return {
        "total_ms": total_ms,
        "extraction_ms": ext_ms,
        "matching_ms": match_ms,
        "ransac_pose_ms": pose_ms,
        "stats_ms": 0.0,
        "policy_ms": 0.0,
        "stage1_ms": total_ms,
        "stage2_ms": 0.0,
        "stage3_ms": 0.0,
        "final_pose_ms": pose_ms,
        "stage2_ran": False,
        "stage3_ran": False,
        "stage1_stopped": np.nan,
        "stage1_proxy": np.nan,
        "chosen_preset": preset,
        "afm_fold": np.nan,
        "steps": 1,
        "cum_kp": actual_kp,
        "final_kp": actual_kp,
        "peak_vram_mb": float(peak_vram),
    }


def _time_afm_rl_v1(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    l1_model: PPO,
    l2_model: PPO,
    fold: int,
    gpu_presets: set[str],
) -> dict:
    """Execute exact MegaDepthEvalEnv + run_stage3_fixed pipeline using imported primitives."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    use_policy_cuda = torch.cuda.is_available() and ("cuda" in str(l2_model.device))
    t_total_0 = time.perf_counter()

    # 1. Image statistics (matches MegaDepthEvalEnv._stats on cache miss)
    t_s0 = time.perf_counter()
    pair_stats = normalize_stats(compute_pair_stats(img0, img1))
    stats_ms = (time.perf_counter() - t_s0) * 1000.0

    # 2. Level 1 preset selection
    _sync_cuda(use_policy_cuda)
    t_p0 = time.perf_counter()
    action_l1, _ = l1_model.predict(pair_stats, deterministic=True)
    _sync_cuda(use_policy_cuda)
    policy_ms = (time.perf_counter() - t_p0) * 1000.0

    preset = pu.PRESET_NAMES[int(action_l1)]
    preset_idx = pu.PRESET_NAMES.index(preset)

    # 3. Initial Level 2 step (n_kp = pu.N_START = 500) matching MegaDepthEvalEnv.reset_to
    episode_pools = {}
    n_kp = pu.N_START
    steps = 0
    s0 = _run_stage_with_proxy(img0, img1, K0, K1, preset, n_kp, episode_pools, gpu_presets)
    ext_ms = s0["ext_ms"]
    match_ms = s0["match_ms"]
    ransac_ms = s0["proxy_ms"]

    effective_kp = s0["actual_kp"]
    cum_kp = effective_kp
    pool_size = s0["pool_size"]
    last_acc = s0["proxy_res"]["proxy"]
    p_epi_step0 = float(last_acc)
    last_inlier_ratio = s0["proxy_res"]["inlier_ratio"]
    last_n_matches = min(len(s0["pts0"]), MATCH_NORM) / MATCH_NORM
    utility = last_acc - DEFAULT_LAMBDA * (effective_kp / pu.N_MAX)

    prev_utility = utility
    prev_acc = last_acc
    delta_acc = 0.0
    delta_utility = 0.0
    is_plateau = float(effective_kp >= pool_size)
    best_utility = utility
    gap_from_best = 0.0
    last_pts0, last_pts1 = s0["pts0"], s0["pts1"]

    t_obs0 = time.perf_counter()
    obs = build_level2_obs(
        pair_stats,
        preset_idx,
        N_PRESETS,
        n_kp,
        effective_kp,
        pool_size,
        last_acc,
        last_inlier_ratio,
        last_n_matches,
        steps,
        delta_acc,
        delta_utility,
        is_plateau,
        gap_from_best,
        MAX_STEPS,
    )
    policy_ms += (time.perf_counter() - t_obs0) * 1000.0

    # 4. Level 2 rollout loop matching MegaDepthEvalEnv.step
    while True:
        _sync_cuda(use_policy_cuda)
        t_step_p0 = time.perf_counter()
        action_l2, _ = l2_model.predict(obs, deterministic=True)
        _sync_cuda(use_policy_cuda)
        policy_ms += (time.perf_counter() - t_step_p0) * 1000.0

        steps += 1
        delta = STEP_SIZES[int(action_l2)]
        if delta is None:  # Action 3: STOP (no recompute, obs build only)
            break

        n_kp = int(np.clip(n_kp + delta, pu.N_MIN, pu.N_MAX))
        sr = _run_stage_with_proxy(img0, img1, K0, K1, preset, n_kp, episode_pools, gpu_presets)
        ext_ms += sr["ext_ms"]
        match_ms += sr["match_ms"]
        ransac_ms += sr["proxy_ms"]

        effective_kp = sr["actual_kp"]
        cum_kp += effective_kp
        pool_size = sr["pool_size"]
        last_acc = sr["proxy_res"]["proxy"]
        last_inlier_ratio = sr["proxy_res"]["inlier_ratio"]
        last_n_matches = min(len(sr["pts0"]), MATCH_NORM) / MATCH_NORM
        utility = last_acc - DEFAULT_LAMBDA * (effective_kp / pu.N_MAX)
        last_pts0, last_pts1 = sr["pts0"], sr["pts1"]

        if steps >= MAX_STEPS:
            break

        delta_acc = last_acc - prev_acc
        delta_utility = utility - prev_utility
        is_plateau = float(effective_kp >= pool_size)
        prev_utility = utility
        prev_acc = last_acc
        if utility > best_utility:
            best_utility = utility
        gap_from_best = utility - best_utility

        t_obs1 = time.perf_counter()
        obs = build_level2_obs(
            pair_stats,
            preset_idx,
            N_PRESETS,
            n_kp,
            effective_kp,
            pool_size,
            last_acc,
            last_inlier_ratio,
            last_n_matches,
            steps,
            delta_acc,
            delta_utility,
            is_plateau,
            gap_from_best,
            MAX_STEPS,
        )
        policy_ms += (time.perf_counter() - t_obs1) * 1000.0

    # 5. Final pose estimation (matches run_stage3_fixed.py:84)
    t_pose0 = time.perf_counter()
    _ = md.estimate_pose(last_pts0, last_pts1, K0, K1)
    pose_ms = (time.perf_counter() - t_pose0) * 1000.0
    ransac_ms += pose_ms

    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    return {
        "total_ms": total_ms,
        "extraction_ms": ext_ms,
        "matching_ms": match_ms,
        "ransac_pose_ms": ransac_ms,
        "stats_ms": stats_ms,
        "policy_ms": policy_ms,
        "stage1_ms": np.nan,
        "stage2_ms": np.nan,
        "stage3_ms": np.nan,
        "final_pose_ms": pose_ms,
        "stage2_ran": steps > 1,
        "stage3_ran": steps > 2,
        "stage1_stopped": int(steps == 1),
        "stage1_proxy": p_epi_step0,
        "chosen_preset": preset,
        "afm_fold": fold,
        "steps": steps,
        "cum_kp": cum_kp,
        "final_kp": effective_kp,
        "peak_vram_mb": float(peak_vram),
    }


def _time_cascade(
    img0: np.ndarray,
    img1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    stages: list[tuple[str, int]],
    tau: float | None,
    gpu_presets: set[str],
) -> dict:
    """
    Execute cascade or Always-Both following PROTOCOL_v2_FINAL.md lines 39-48 & paper Alg. 1:
    - Run stage k: extract (if preset not yet extracted for this pair) -> match_ratio -> compute_epipolar_proxy.
    - Stop early if tau is not None and proxy >= tau.
    - Return highest-proxy stage correspondences and estimate final pose via md.estimate_pose.
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    episode_pools = {}
    t_total_0 = time.perf_counter()

    stage_times = [0.0, 0.0, 0.0]
    ext_ms = 0.0
    match_ms = 0.0
    ransac_ms = 0.0
    cum_kp = 0
    best_proxy = -1.0
    best_pts0 = np.zeros((0, 2), dtype=np.float32)
    best_pts1 = np.zeros((0, 2), dtype=np.float32)
    best_kp = 0
    stage1_proxy = 0.0
    stages_run = 0

    for idx, (preset, n_kp) in enumerate(stages):
        sr = _run_stage_with_proxy(img0, img1, K0, K1, preset, n_kp, episode_pools, gpu_presets)
        stages_run += 1
        stage_times[idx] = sr["stage_ms"]
        ext_ms += sr["ext_ms"]
        match_ms += sr["match_ms"]
        ransac_ms += sr["proxy_ms"]
        cum_kp += sr["actual_kp"]

        p_cur = sr["proxy_res"]["proxy"]
        if idx == 0:
            stage1_proxy = float(p_cur)
        if p_cur > best_proxy:
            best_proxy = p_cur
            best_pts0, best_pts1 = sr["pts0"], sr["pts1"]
            best_kp = sr["actual_kp"]

        if tau is not None and p_cur >= tau:
            break

    t_pose0 = time.perf_counter()
    _ = md.estimate_pose(best_pts0, best_pts1, K0, K1)
    pose_ms = (time.perf_counter() - t_pose0) * 1000.0
    ransac_ms += pose_ms

    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    return {
        "total_ms": total_ms,
        "extraction_ms": ext_ms,
        "matching_ms": match_ms,
        "ransac_pose_ms": ransac_ms,
        "stats_ms": 0.0,
        "policy_ms": 0.0,
        "stage1_ms": stage_times[0],
        "stage2_ms": stage_times[1],
        "stage3_ms": stage_times[2],
        "final_pose_ms": pose_ms,
        "stage2_ran": stages_run >= 2,
        "stage3_ran": stages_run >= 3,
        "stage1_stopped": int(stages_run == 1) if tau is not None else 0,
        "stage1_proxy": stage1_proxy,
        "chosen_preset": "->".join(f"{p}-{n}" for p, n in stages[:stages_run]),
        "afm_fold": np.nan,
        "steps": stages_run,
        "cum_kp": cum_kp,
        "final_kp": best_kp,
        "peak_vram_mb": float(peak_vram),
    }


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final clean cold-cache MegaDepth-1500 latency benchmark (7 methods)."
    )
    parser.add_argument("--n-pairs", type=int, default=150, help="Timed pairs sampled with --seed (default: 150)")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up pairs discarded before timing (default: 5)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for fixed MegaDepth pair sample (default: 0)")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000, help="Bootstrap resamples for mean CI (default: 10000)")
    parser.add_argument("--cv2-threads", type=int, default=12, help="cv2.setNumThreads value (default: 12)")
    parser.add_argument("--torch-threads", type=int, default=None, help="Optional torch.set_num_threads override")
    parser.add_argument(
        "--methods",
        choices=["default", "sift_extra", "c2_extra"],
        default="default",
        help="Method suite: 'default' (7 methods), 'sift_extra' (SIFT-500/1000/2000), or 'c2_extra' (Cascade C2)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to timing_final, timing_final_sift_extra, or timing_final_c2_extra)",
    )
    args = parser.parse_args()

    default_out = (
        "results/final/timing_final_sift_extra"
        if args.methods == "sift_extra"
        else (
            "results/final/timing_final_c2_extra"
            if args.methods == "c2_extra"
            else "results/final/timing_final"
        )
    )
    out_dir = Path(args.out_dir if args.out_dir is not None else default_out)
    if args.methods in ("sift_extra", "c2_extra") and out_dir.resolve() == Path("results/final/timing_final").resolve():
        raise ValueError(f"Refusing to write --methods {args.methods} outputs into results/final/timing_final/")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.methods == "sift_extra":
        active_method_defs = SIFT_EXTRA_METHOD_DEFS
    elif args.methods == "c2_extra":
        active_method_defs = C2_EXTRA_METHOD_DEFS
    else:
        active_method_defs = METHOD_DEFS

    env_info = _collect_environment(args.cv2_threads, args.torch_threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_presets = {"ALIKED"} if (device == "cuda" and args.methods in ("default", "c2_extra")) else set()
    afm_models = []
    if args.methods in ("default", "c2_extra"):
        _configure_aliked_gpu(device)
    if args.methods == "default":

        # Load all 5 fold models for AFM-RL v1 (assigned cyclically fold = idx % 5)
        for fold in range(5):
            l1_m = PPO.load(f"checkpoints_v2/fold{fold}/level1_best/best_model.zip")
            l2_m = PPO.load(f"checkpoints_v2/fold{fold}/level2_14preset_best/best_model.zip")
            afm_models.append((l1_m, l2_m))

    # Fixed random sample of n_pairs (seed 0) + distinct discarded warm-up pairs
    all_pairs = md.list_pairs()
    rng = np.random.RandomState(args.seed)
    timed_indices = rng.choice(len(all_pairs), size=args.n_pairs, replace=False)
    timed_set = set(int(x) for x in timed_indices)
    remaining = np.array([idx for idx in range(len(all_pairs)) if idx not in timed_set])
    warmup_indices = rng.choice(remaining, size=args.warmup, replace=False) if args.warmup > 0 else np.array([], dtype=int)

    warmup_pairs = [all_pairs[int(i)] for i in warmup_indices]
    timed_pairs = [all_pairs[int(i)] for i in timed_indices]

    print("=" * 72)
    print(f"FINAL CLEAN MEGADEPTH-1500 LATENCY BENCHMARK (methods={args.methods})")
    print(f"  Timed pairs: {len(timed_pairs)} (seed={args.seed}), Warm-up discarded: {len(warmup_pairs)}")
    print(f"  Output dir:  {out_dir}")
    print(f"  CPU: {env_info['cpu_model']}")
    print(f"  GPU: {env_info['gpu_model']} (CUDA {env_info['cuda_version']})")
    print(f"  torch={env_info['torch_version']}, cv2={env_info['cv2_version']}")
    print(f"  Threads: torch={env_info['torch_num_threads']}, cv2={env_info['cv2_num_threads']}")
    print(f"  Power plan: {env_info['power_plan']}")
    print("=" * 72)

    def _run_all_methods_on_pair(p_idx: int, fname: str, i: int, j: int, warmup: bool) -> list[dict]:
        t_ld0 = time.perf_counter()
        img0, K0 = md.load_image(fname, i)
        img1, K1 = md.load_image(fname, j)
        load_resize_ms = (time.perf_counter() - t_ld0) * 1000.0

        if args.methods == "sift_extra":
            outputs = [
                ("SIFT-500", "CPU", _time_fixed_method(img0, img1, K0, K1, "SIFT", 500, gpu_presets)),
                ("SIFT-1000", "CPU", _time_fixed_method(img0, img1, K0, K1, "SIFT", 1000, gpu_presets)),
                ("SIFT-2000", "CPU", _time_fixed_method(img0, img1, K0, K1, "SIFT", 2000, gpu_presets)),
            ]
        elif args.methods == "c2_extra":
            c2_dev = "GPU+CPU" if device == "cuda" else "CPU"
            outputs = [
                (
                    "Cascade C2 (fold4)",
                    c2_dev,
                    _time_cascade(
                        img0, img1, K0, K1,
                        [("ALIKED", 500), ("ALIKED", 1000), ("SIFT", 4000)],
                        tau=0.40,
                        gpu_presets=gpu_presets,
                    ),
                ),
            ]
        else:
            fold = p_idx % 5
            l1_m, l2_m = afm_models[fold]

            outputs = [
                ("SIFT-4000", "CPU", _time_fixed_method(img0, img1, K0, K1, "SIFT", 4000, gpu_presets)),
                ("ALIKED-500", "GPU", _time_fixed_method(img0, img1, K0, K1, "ALIKED", 500, gpu_presets)),
                ("ALIKED-1000", "GPU", _time_fixed_method(img0, img1, K0, K1, "ALIKED", 1000, gpu_presets)),
                ("AFM-RL v1", "GPU+CPU", _time_afm_rl_v1(img0, img1, K0, K1, l1_m, l2_m, fold, gpu_presets)),
                (
                    "Cascade C4 (fold-selected)",
                    "GPU+CPU",
                    _time_cascade(
                        img0, img1, K0, K1,
                        [("ALIKED", 500), ("SIFT", 1000), ("ALIKED", 2000)],
                        tau=0.40,
                        gpu_presets=gpu_presets,
                    ),
                ),
                (
                    "Cascade C6 (tau=0.40)",
                    "GPU+CPU",
                    _time_cascade(
                        img0, img1, K0, K1,
                        [("ALIKED", 500), ("SIFT", 4000)],
                        tau=0.40,
                        gpu_presets=gpu_presets,
                    ),
                ),
                (
                    "Always-Both",
                    "GPU+CPU",
                    _time_cascade(
                        img0, img1, K0, K1,
                        [("ALIKED", 500), ("SIFT", 4000)],
                        tau=None,
                        gpu_presets=gpu_presets,
                    ),
                ),
            ]
        if warmup:
            return []

        rows = []
        scene = fname.split("_")[0]
        for m_name, m_dev, res in outputs:
            row = {
                "pair_idx": p_idx,
                "fname": fname,
                "i": i,
                "j": j,
                "scene": scene,
                "img0_h": int(img0.shape[0]),
                "img0_w": int(img0.shape[1]),
                "img1_h": int(img1.shape[0]),
                "img1_w": int(img1.shape[1]),
                "load_resize_ms": load_resize_ms,
                "method": m_name,
                "device": m_dev,
                "includes_load_resize": False,
                "includes_matching_and_ransac": True,
            }
            row.update(res)
            rows.append(row)
        return rows

    print(f"Running {len(warmup_pairs)} warm-up pairs (discarded)...")
    for w_idx, (fname, i, j) in enumerate(warmup_pairs):
        _run_all_methods_on_pair(w_idx, fname, i, j, warmup=True)

    print(f"Timing {len(timed_pairs)} MegaDepth-1500 pairs (1 run per pair)...")
    all_rows = []
    t_bench0 = time.perf_counter()
    for p_idx, (fname, i, j) in enumerate(timed_pairs):
        all_rows.extend(_run_all_methods_on_pair(p_idx, fname, i, j, warmup=False))
        if (p_idx + 1) % 15 == 0 or (p_idx + 1) == len(timed_pairs):
            elapsed = time.perf_counter() - t_bench0
            eta = (elapsed / (p_idx + 1)) * (len(timed_pairs) - (p_idx + 1))
            print(f"  [{p_idx + 1:3d}/{len(timed_pairs)}] elapsed={elapsed/60:.1f}m, eta={eta/60:.1f}m", flush=True)

    df_pairs = pd.DataFrame(all_rows)
    per_pair_csv = out_dir / "timing_per_pair.csv"
    df_pairs.to_csv(per_pair_csv, index=False)

    # Summary table
    load_vals = df_pairs.drop_duplicates("pair_idx")["load_resize_ms"].to_numpy(dtype=np.float64)
    load_ci_lo, load_ci_hi = _bootstrap_mean_ci(load_vals, n_boot=args.bootstrap_resamples, seed=42)

    summary_rows = []
    for m_name, m_dev in active_method_defs:
        sub = df_pairs[df_pairs["method"] == m_name]
        tot = sub["total_ms"].to_numpy(dtype=np.float64)
        ci_lo, ci_hi = _bootstrap_mean_ci(tot, n_boot=args.bootstrap_resamples, seed=42)
        s1_stop = float(sub["stage1_stopped"].mean() * 100.0) if sub["stage1_stopped"].notna().any() else np.nan
        s2_rate = float(sub["stage2_ran"].mean() * 100.0) if sub["stage2_ran"].notna().any() else np.nan
        summary_rows.append({
            "method": m_name,
            "device": m_dev,
            "n_pairs": len(sub),
            "includes_load_resize": False,
            "includes_matching_and_ransac": True,
            "mean_ms": float(np.mean(tot)),
            "mean_ci95_low_ms": ci_lo,
            "mean_ci95_high_ms": ci_hi,
            "std_ms": float(np.std(tot, ddof=1)),
            "median_ms": float(np.median(tot)),
            "p95_ms": float(np.percentile(tot, 95)),
            "mean_extraction_ms": float(sub["extraction_ms"].mean()),
            "mean_matching_ms": float(sub["matching_ms"].mean()),
            "mean_ransac_pose_ms": float(sub["ransac_pose_ms"].mean()),
            "mean_stats_ms": float(sub["stats_ms"].mean()),
            "mean_policy_ms": float(sub["policy_ms"].mean()),
            "mean_load_resize_excluded_ms": float(np.mean(load_vals)),
            "stage1_stop_rate_sample_pct": s1_stop,
            "stage1_stop_rate_1500_pct": FULL_1500_STAGE1_STOP_RATE_PCT if "Cascade" in m_name else np.nan,
            "stage2_run_rate_pct": s2_rate,
            "mean_cum_kp": float(sub["cum_kp"].mean()),
            "peak_vram_mb": float(sub["peak_vram_mb"].max()),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "timing_summary.csv"
    df_summary.to_csv(summary_csv, index=False)

    c6_sub = df_pairs[df_pairs["method"] == "Cascade C6 (tau=0.40)"]
    c4_sub = df_pairs[df_pairs["method"] == "Cascade C4 (fold-selected)"]
    c6_stop_pct = float(c6_sub["stage1_stopped"].mean() * 100.0) if len(c6_sub) > 0 else None
    c4_stop_pct = float(c4_sub["stage1_stopped"].mean() * 100.0) if len(c4_sub) > 0 else None
    env_info.update({
        "methods_mode": args.methods,
        "methods_list": [m for m, _ in active_method_defs],
        "n_pairs": len(timed_pairs),
        "warmup_pairs": len(warmup_pairs),
        "seed": args.seed,
        "load_resize_mean_ms": float(np.mean(load_vals)),
        "load_resize_ci95_ms": [load_ci_lo, load_ci_hi],
        "load_resize_median_ms": float(np.median(load_vals)),
        "load_resize_p95_ms": float(np.percentile(load_vals, 95)),
        "cascade_c6_stage1_stop_rate_sample_pct": c6_stop_pct,
        "cascade_c4_stage1_stop_rate_sample_pct": c4_stop_pct,
        "full_1500_stage1_stop_rate_pct": FULL_1500_STAGE1_STOP_RATE_PCT,
        "timed_pair_keys": [[fname, i, j] for fname, i, j in timed_pairs],
    })
    env_json = out_dir / "timing_environment.json"
    env_json.write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n=== IMAGE LOAD/RESIZE (EXCLUDED FROM METHOD TOTALS) ===")
    print(
        f"Mean={np.mean(load_vals):.2f} ms (95% CI [{load_ci_lo:.2f}, {load_ci_hi:.2f}]), "
        f"Median={np.median(load_vals):.2f} ms, p95={np.percentile(load_vals, 95):.2f} ms"
    )
    print("\n=== SUMMARY (ALL TOTALS INCLUDE MATCHING + RANSAC/POSE, EXCLUDE LOAD/RESIZE) ===")
    cols = ["method", "device", "mean_ms", "mean_ci95_low_ms", "mean_ci95_high_ms", "median_ms", "p95_ms", "stage1_stop_rate_sample_pct"]
    print(df_summary[cols].to_string(index=False))
    if c6_stop_pct is not None:
        print(
            f"\nStage-1 stop rate (Cascade C6): sample={c6_stop_pct:.2f}% "
            f"vs full 1,500 pairs={FULL_1500_STAGE1_STOP_RATE_PCT:.2f}%"
        )
    print(f"Saved: {per_pair_csv}, {summary_csv}, {env_json}")


if __name__ == "__main__":
    main()
