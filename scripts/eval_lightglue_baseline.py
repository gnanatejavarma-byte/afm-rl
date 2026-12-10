"""
Task 4: Evaluate ALIKED + LightGlue (500 and 1000 keypoints) as a learned-matcher
baseline on:
  1. HPatches (all 116 sequences = 580 test pairs, exact same 5-fold split & RANSAC protocol)
  2. MegaDepth-1500 (all 1,500 pairs, exact same Essential-matrix pose protocol)
  3. Optional cold-cache timing on the 150-pair MegaDepth timing subset (tagged CPU or GPU
     honestly; never mixed with GPU numbers if run on CPU).

Outputs:
  - results/final/extra_analyses/b9_lightglue_hpatches_pairs.csv
  - results/final/extra_analyses/b9_lightglue_megadepth_pairs.csv
  - results/final/extra_analyses/b9_lightglue_summary.csv
"""

import argparse
import sys
import time
from pathlib import Path

import kornia.feature as KF
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import hpatches  # noqa: E402
import megadepth as md  # noqa: E402
import pipeline_utils as pu  # noqa: E402
from megadepth_eval_env import get_megadepth_pool  # noqa: E402
from metrics import evaluate_matches, get_ransac_seed  # noqa: E402
from update_sweep_cell import auc_metric  # noqa: E402


def match_lightglue(lg_model, pts0, desc0, h0, w0, pts1, desc1, h1, w1, device):
    """Run Kornia LightGlue on pre-extracted ALIKED keypoints & descriptors."""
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

    m_pts0 = pts0[matches[:, 0]].astype(np.float32)
    m_pts1 = pts1[matches[:, 1]].astype(np.float32)
    return m_pts0, m_pts1


def eval_hpatches(lg_model, device, budgets=(500, 1000)):
    print("\n" + "=" * 70)
    print("LIGHTGLUE BASELINE: HPATCHES (5 FOLDS, 580 TEST PAIRS)")
    print("=" * 70)
    rows = []

    for fold in range(5):
        split_file = str(ROOT / "configs" / "folds" / f"fold{fold}.json")
        seqs = sorted(hpatches.load_split(split_file)["test"])
        pairs = hpatches.list_pairs(seqs)

        for seq, k in tqdm(pairs, desc=f"HPatches Fold {fold}", leave=False):
            img1, img2, H = hpatches.load_pair(seq, k)
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]
            p1, _ = pu.get_pool(img1, "ALIKED", key=(seq, 1))
            p2, _ = pu.get_pool(img2, "ALIKED", key=(seq, k))

            for n_kp in budgets:
                n1 = min(n_kp, len(p1["pts"]))
                n2 = min(n_kp, len(p2["pts"]))
                pts1 = p1["pts"][:n1]
                desc1 = p1["desc"][:n1] if n1 else None
                pts2 = p2["pts"][:n2]
                desc2 = p2["desc"][:n2] if n2 else None

                m_pts1, m_pts2 = match_lightglue(
                    lg_model, pts1, desc1, h1, w1, pts2, desc2, h2, w2, device
                )
                r_seed = get_ransac_seed(seq, k, f"ALIKED_LG_{n_kp}")
                m = evaluate_matches(m_pts1, m_pts2, H, img1.shape, ransac_seed=r_seed)
                rows.append({
                    "fold": fold,
                    "seq": seq,
                    "k": k,
                    "method": f"ALIKED-{n_kp} + LightGlue",
                    "req_n_kp": n_kp,
                    "actual_kp": float(min(n1, n2)),
                    "n_matches": int(len(m_pts1)),
                    "corner_err": float(m["corner_err"]),
                    "success": float(m["h_ok"]),
                })

    df = pd.DataFrame(rows)
    summary_rows = []
    for method, grp in df.groupby("method", sort=False):
        summary_rows.append({
            "dataset": "HPatches-580",
            "method": method,
            "device": device.upper(),
            "n_pairs": len(grp),
            "primary_succ_pct": float(grp["success"].mean() * 100.0),
            "auc1": auc_metric(grp["corner_err"].values, 1.0) * 100.0,
            "auc3": auc_metric(grp["corner_err"].values, 3.0) * 100.0,
            "auc5": auc_metric(grp["corner_err"].values, 5.0) * 100.0,
            "auc10": np.nan,
            "auc20": np.nan,
            "mean_kp": float(grp["actual_kp"].mean()),
            "mean_matches": float(grp["n_matches"].mean()),
        })
    return df, summary_rows


def eval_megadepth(lg_model, device, budgets=(500, 1000)):
    print("\n" + "=" * 70)
    print("LIGHTGLUE BASELINE: MEGADEPTH-1500 (1,500 PAIRS)")
    print("=" * 70)
    pairs = md.list_pairs()
    rows = []

    for fname, i, j in tqdm(pairs, desc="MegaDepth-1500"):
        d = md._scene(fname)
        img0, K0 = md.load_image(fname, i)
        img1, K1 = md.load_image(fname, j)
        T = d["poses"][j] @ np.linalg.inv(d["poses"][i])
        path0 = str(d["image_paths"][i])
        path1 = str(d["image_paths"][j])
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]

        p0 = get_megadepth_pool(img0, "ALIKED", path0)
        p1 = get_megadepth_pool(img1, "ALIKED", path1)

        for n_kp in budgets:
            n0 = min(n_kp, len(p0["pts"]))
            n1 = min(n_kp, len(p1["pts"]))
            pts0 = p0["pts"][:n0]
            desc0 = p0["desc"][:n0] if n0 else None
            pts1 = p1["pts"][:n1]
            desc1 = p1["desc"][:n1] if n1 else None

            m_pts0, m_pts1 = match_lightglue(
                lg_model, pts0, desc0, h0, w0, pts1, desc1, h1, w1, device
            )
            err = float("inf")
            if len(m_pts0) >= 5:
                est = md.estimate_pose_ex(m_pts0.astype(np.float64), m_pts1.astype(np.float64), K0, K1)
                if est is not None:
                    err = float(md.pose_error(T, est[0], est[1]))

            rows.append({
                "fname": fname,
                "i": i,
                "j": j,
                "method": f"ALIKED-{n_kp} + LightGlue",
                "req_n_kp": n_kp,
                "actual_kp": float(min(n0, n1)),
                "n_matches": int(len(m_pts0)),
                "pose_err": err,
                "succ_10deg": float(err < 10.0),
            })

    df = pd.DataFrame(rows)
    summary_rows = []
    for method, grp in df.groupby("method", sort=False):
        auc5, auc10, auc20 = [x * 100.0 for x in md.pose_auc(grp["pose_err"].values, (5, 10, 20))]
        summary_rows.append({
            "dataset": "MegaDepth-1500",
            "method": method,
            "device": device.upper(),
            "n_pairs": len(grp),
            "primary_succ_pct": float(grp["succ_10deg"].mean() * 100.0),
            "auc1": np.nan,
            "auc3": np.nan,
            "auc5": auc5,
            "auc10": auc10,
            "auc20": auc20,
            "mean_kp": float(grp["actual_kp"].mean()),
            "mean_matches": float(grp["n_matches"].mean()),
        })
    return df, summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", type=int, nargs="+", default=[500, 1000])
    parser.add_argument("--skip-hpatches", action="store_true")
    parser.add_argument("--skip-megadepth", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="results/final/extra_analyses")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} (torch {torch.__version__})")

    t0 = time.time()
    lg_model = KF.LightGlue("aliked").to(device).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []

    if not args.skip_hpatches:
        df_hp, s_hp = eval_hpatches(lg_model, device, budgets=tuple(args.budgets))
        df_hp.to_csv(out_dir / "b9_lightglue_hpatches_pairs.csv", index=False)
        all_summaries.extend(s_hp)

    if not args.skip_megadepth:
        df_md, s_md = eval_megadepth(lg_model, device, budgets=tuple(args.budgets))
        df_md.to_csv(out_dir / "b9_lightglue_megadepth_pairs.csv", index=False)
        all_summaries.extend(s_md)

    df_sum = pd.DataFrame(all_summaries)
    sum_path = out_dir / "b9_lightglue_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    print("\n=== LightGlue Baseline Summary ===")
    print(df_sum.round(2).to_string(index=False))
    print(f"\nSaved summary to {sum_path} (elapsed {(time.time() - t0)/60:.2f} min)")


if __name__ == "__main__":
    main()
