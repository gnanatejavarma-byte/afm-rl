"""
R3-1 Step 1: Evaluate ALIKED-500+LG, ALIKED-1000+LG, and ALIKED-2000+LG on MegaDepth-1500.
Uses pre-cached ALIKED pools (data/pool_cache_megadepth/ALIKED) and Kornia LightGlue on GPU.
Saves per-pair progress incrementally and resumes automatically if interrupted.

Outputs (new directory, never overwrites existing results):
  - results/r3_lightglue/lg_megadepth_pairs.csv
  - results/r3_lightglue/lg_baselines_summary.csv
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import kornia.feature as KF
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import megadepth as md  # noqa: E402
from megadepth_eval_env import get_megadepth_pool  # noqa: E402


def match_lightglue(lg_model, pts0, desc0, h0, w0, pts1, desc1, h1, w1, device):
    if desc0 is None or desc1 is None or len(pts0) < 2 or len(pts1) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)

    data = {
        "image0": {
            "keypoints": torch.from_numpy(pts0).float().unsqueeze(0).to(device),
            "descriptors": torch.from_numpy(desc0).float().unsqueeze(0).to(device),
            "image_size": torch.tensor([[w0, h0]], dtype=torch.float32, device=device),
        },
        "image1": {
            "keypoints": torch.from_numpy(pts1).float().unsqueeze(0).to(device),
            "descriptors": torch.from_numpy(desc1).float().unsqueeze(0).to(device),
            "image_size": torch.tensor([[w1, h1]], dtype=torch.float32, device=device),
        },
    }
    with torch.no_grad():
        out = lg_model(data)

    matches = out["matches"][0].detach().cpu().numpy()
    if len(matches) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)

    return pts0[matches[:, 0]].astype(np.float32), pts1[matches[:, 1]].astype(np.float32)


def estimate_pose_with_inliers(p0, p1, K0, K1, thr=0.5):
    """Exact md.estimate_pose_ex Essential-matrix RANSAC, also returning n_inliers."""
    if len(p0) < 5:
        return None, 0
    n0 = (p0.astype(np.float64) - K0[[0, 1], [2, 2]]) / K0[[0, 1], [0, 1]]
    n1 = (p1.astype(np.float64) - K1[[0, 1], [2, 2]]) / K1[[0, 1], [0, 1]]
    f = np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])
    E, mask = cv2.findEssentialMat(
        n0, n1, np.eye(3), method=cv2.RANSAC, prob=0.99999, threshold=thr / f
    )
    if E is None or mask is None:
        return None, 0
    n_inliers = int((mask.ravel() == 1).sum())
    best, ret = 0, None
    for e in np.split(E, len(E) // 3):
        n, R, t, _ = cv2.recoverPose(e, n0, n1, np.eye(3), 1e9, mask=mask)
        if n > best:
            best, ret = n, (R, t[:, 0])
    return ret, n_inliers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", type=int, nargs="+", default=[500, 1000, 2000])
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all 1500 pairs; >0 for smoke test")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--out-dir", type=str, default="results/r3_lightglue")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "None"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_csv = out_dir / "lg_megadepth_pairs.csv"
    summary_csv = out_dir / "lg_baselines_summary.csv"

    print("=" * 72)
    print("R3-1 LIGHTGLUE BASELINE EVALUATION ON MEGADEPTH-1500")
    print(f"  Device:    {device} ({gpu_name})")
    print(f"  torch:     {torch.__version__}")
    print(f"  Budgets:   {args.budgets}")
    print(f"  Max pairs: {args.max_pairs if args.max_pairs > 0 else 'ALL (1500)'}")
    print(f"  Out dir:   {out_dir}")
    print("=" * 72, flush=True)

    lg_model = KF.LightGlue("aliked").to(device).eval()

    all_pairs = md.list_pairs()
    if args.max_pairs > 0:
        all_pairs = all_pairs[: args.max_pairs]

    existing_keys = set()
    if pairs_csv.exists():
        df_ex = pd.read_csv(pairs_csv)
        for _, r in df_ex.iterrows():
            existing_keys.add((str(r["fname"]), int(r["i"]), int(r["j"]), int(r["req_n_kp"])))
        print(f"Resuming: found {len(existing_keys)} completed (pair, budget) rows in {pairs_csv}")

    t0 = time.perf_counter()
    batch = []
    processed_pairs = 0

    for idx, (fname, i, j) in enumerate(all_pairs):
        pending_budgets = [n for n in args.budgets if (fname, i, j, n) not in existing_keys]
        if not pending_budgets:
            continue

        d = md._scene(fname)
        img0, K0 = md.load_image(fname, i)
        img1, K1 = md.load_image(fname, j)
        T_gt = d["poses"][j] @ np.linalg.inv(d["poses"][i])
        path0 = str(d["image_paths"][i])
        path1 = str(d["image_paths"][j])
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        scene = fname.split("_")[0]

        p0 = get_megadepth_pool(img0, "ALIKED", path0)
        p1 = get_megadepth_pool(img1, "ALIKED", path1)

        for n_kp in pending_budgets:
            n0 = min(n_kp, len(p0["pts"]))
            n1 = min(n_kp, len(p1["pts"]))
            pts0 = p0["pts"][:n0]
            desc0 = p0["desc"][:n0] if n0 else None
            pts1 = p1["pts"][:n1]
            desc1 = p1["desc"][:n1] if n1 else None

            m_pts0, m_pts1 = match_lightglue(
                lg_model, pts0, desc0, h0, w0, pts1, desc1, h1, w1, device
            )
            pose_ret, n_inliers = estimate_pose_with_inliers(m_pts0, m_pts1, K0, K1)
            err = 180.0
            if pose_ret is not None:
                err = float(md.pose_error(T_gt, pose_ret[0], pose_ret[1]))

            batch.append({
                "fname": fname,
                "i": i,
                "j": j,
                "scene": scene,
                "method": f"ALIKED-{n_kp}+LG",
                "req_n_kp": n_kp,
                "actual_kp": float(min(n0, n1)),
                "n_matches": int(len(m_pts0)),
                "n_inliers": int(n_inliers),
                "pose_err": err,
                "succ_10deg": float(err < 10.0),
            })

        processed_pairs += 1
        if len(batch) >= args.save_every * len(args.budgets) or (idx + 1) == len(all_pairs):
            if batch:
                df_b = pd.DataFrame(batch)
                df_b.to_csv(pairs_csv, mode="a", header=not pairs_csv.exists(), index=False)
                batch = []
                elapsed = time.perf_counter() - t0
                print(f"  [{idx + 1:4d}/{len(all_pairs)}] saved checkpoint (elapsed {elapsed:.1f}s)", flush=True)

    df_all = pd.read_csv(pairs_csv)
    summary_rows = []
    for n_kp in args.budgets:
        grp = df_all[df_all["req_n_kp"] == n_kp]
        if len(grp) == 0:
            continue
        auc5, auc10, auc20 = [x * 100.0 for x in md.pose_auc(grp["pose_err"].values, (5, 10, 20))]
        summary_rows.append({
            "method": f"ALIKED-{n_kp}+LG",
            "device": device.upper(),
            "n_pairs": len(grp),
            "succ_10deg_pct": float(grp["succ_10deg"].mean() * 100.0),
            "auc5": auc5,
            "auc10": auc10,
            "auc20": auc20,
            "mean_kp": float(grp["actual_kp"].mean()),
            "mean_matches": float(grp["n_matches"].mean()),
            "mean_inliers": float(grp["n_inliers"].mean()),
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(summary_csv, index=False)
    print("\n=== LIGHTGLUE BASELINES SUMMARY ===")
    print(df_sum.round(2).to_string(index=False))
    print(f"\nSaved: {pairs_csv}, {summary_csv} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
