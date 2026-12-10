"""
Compute the 5-fold pooled latency for Fold-Selected Cascade (4x C4 + 1x C2)
from results/final/timing_final/timing_summary.csv and
results/final/timing_final_c2_extra/timing_summary.csv.

Refuses to silently mix CPU-only C2 timings with GPU+CPU C4 timings.
"""

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c4-summary", type=str, default="results/final/timing_final/timing_summary.csv")
    parser.add_argument("--c2-summary", type=str, default="results/final/timing_final_c2_extra/timing_summary.csv")
    parser.add_argument("--out-csv", type=str, default="results/final/timing_final_c2_extra/pooled_cascade_latency.csv")
    args = parser.parse_args()

    df_c4_all = pd.read_csv(args.c4_summary)
    df_c2_all = pd.read_csv(args.c2_summary)

    c4 = df_c4_all[df_c4_all["method"] == "Cascade C4 (fold-selected)"].iloc[0]
    c2 = df_c2_all[df_c2_all["method"] == "Cascade C2 (fold4)"].iloc[0]

    if c4["device"] != c2["device"]:
        print(
            f"WARNING: Device mismatch! C4 ran on '{c4['device']}' while C2 ran on '{c2['device']}'.\n"
            "Do NOT pool CPU-only C2 latency with GPU+CPU C4 latency in Table II.\n"
            "Run `scripts/run_timing_final.py --methods c2_extra` on the RTX 3050 GPU machine for valid pooling."
        )
        return

    pooled_mean = 0.8 * float(c4["mean_ms"]) + 0.2 * float(c2["mean_ms"])
    pooled_med = 0.8 * float(c4["median_ms"]) + 0.2 * float(c2["median_ms"])
    pooled_p95 = 0.8 * float(c4["p95_ms"]) + 0.2 * float(c2["p95_ms"])

    out_df = pd.DataFrame([
        {
            "component": "Cascade C4 (Folds 0-3, weight 0.8)",
            "device": c4["device"],
            "mean_ms": float(c4["mean_ms"]),
            "median_ms": float(c4["median_ms"]),
            "p95_ms": float(c4["p95_ms"]),
            "mean_cum_kp": float(c4["mean_cum_kp"]),
        },
        {
            "component": "Cascade C2 (Fold 4, weight 0.2)",
            "device": c2["device"],
            "mean_ms": float(c2["mean_ms"]),
            "median_ms": float(c2["median_ms"]),
            "p95_ms": float(c2["p95_ms"]),
            "mean_cum_kp": float(c2["mean_cum_kp"]),
        },
        {
            "component": "Pooled 5-Fold Cascade (0.8*C4 + 0.2*C2)",
            "device": c4["device"],
            "mean_ms": pooled_mean,
            "median_ms": pooled_med,
            "p95_ms": pooled_p95,
            "mean_cum_kp": 0.8 * float(c4["mean_cum_kp"]) + 0.2 * float(c2["mean_cum_kp"]),
        },
    ])
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(out_df.round(2).to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
