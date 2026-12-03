"""Compute corrected cumulative keypoints (cum_kp_corrected) without overwriting original CSVs."""

import glob
from pathlib import Path
import pandas as pd


def compute_cum_kp_corrected(df: pd.DataFrame) -> pd.Series:
    """Return cum_kp - final_kp when last action in actions_str is '3' (STOP), else cum_kp."""
    def _fix_row(row):
        actions_val = row.get("actions_str", "")
        if pd.isna(actions_val):
            return float(row["cum_kp"])
        tokens = [t.strip() for t in str(actions_val).split(";") if t.strip() != ""]
        if tokens and tokens[-1] == "3":
            return float(row["cum_kp"]) - float(row["final_kp"])
        return float(row["cum_kp"])

    return df.apply(_fix_row, axis=1)


def main() -> None:
    targets = []
    phase3_csv = Path("results/phase3/folds_pairs.csv")
    if phase3_csv.exists():
        targets.append(phase3_csv)
    for p in sorted(glob.glob("results/sweep/*/fold*/test_pairs.csv")):
        targets.append(Path(p))

    for src in targets:
        dst = src.with_name(f"{src.stem}_corrected{src.suffix}")
        df = pd.read_csv(src)
        df["cum_kp_corrected"] = compute_cum_kp_corrected(df)
        df.to_csv(dst, index=False)
        print(f"Wrote {len(df)} rows: {src} -> {dst}")

    phase3_corrected = Path("results/phase3/folds_pairs_corrected.csv")
    if phase3_corrected.exists():
        df_p3 = pd.read_csv(phase3_corrected)
        print("\n=== 5-Fold Phase 3 Verification ===")
        for method in [
            "Full AFM-RL (Strict STOP)",
            "ALIKED+L2",
            "SIFT+L2 (Strict STOP)",
        ]:
            sub = df_p3[df_p3["method"] == method]
            print(
                f"{method}: n={len(sub)}, "
                f"old_cum_kp={sub['cum_kp'].mean():.2f}, "
                f"cum_kp_corrected={sub['cum_kp_corrected'].mean():.2f}"
            )

    print("\n=== Sweep Per-(Config, Fold) Verification (Full AFM-RL Strict STOP) ===")
    for p in sorted(glob.glob("results/sweep/*/fold*/test_pairs_corrected.csv")):
        path = Path(p)
        cfg = path.parent.parent.name
        fold = path.parent.name
        df_s = pd.read_csv(path)
        sub = df_s[df_s["method"] == "Full AFM-RL (Strict STOP)"]
        print(
            f"{cfg} {fold}: n={len(sub)}, "
            f"old_cum_kp={sub['cum_kp'].mean():.2f}, "
            f"cum_kp_corrected={sub['cum_kp_corrected'].mean():.2f}"
        )


if __name__ == "__main__":
    main()
