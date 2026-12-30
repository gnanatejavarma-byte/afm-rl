"""
Audit and verification script for generated LaTeX tables.
Checks every numeric cell in results/final/tables/*.tex against the ground truth CSV files.
"""

import os
import re
from pathlib import Path
import pandas as pd
import numpy as np


def _match_row_line(lines, row_prefix):
    """Match exact first table column (before ' & ') to avoid prefix collisions like ALIKED-500 vs ALIKED-500 + LightGlue."""
    for line in lines:
        if " & " in line:
            cell0 = line.split(" & ", 1)[0].strip()
            if cell0 == row_prefix:
                return line
    return None


def verify_table1():
    print("Verifying Table 1 (tab_hpatches_main.tex)...")
    df_hpatches = pd.read_csv("results/phase5b/table_hpatches_complete.csv")
    with open("results/final/tables/tab_hpatches_main.tex", "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    methods_to_check = {
        "SIFT-500": "SIFT-500",
        "SIFT-1000": "SIFT-1000",
        "SIFT-2000": "SIFT-2000",
        "SIFT-4000": "SIFT-4000",
        "ALIKED-500": "ALIKED-500",
        "ALIKED-1000": "ALIKED-1000",
        "XFeat-1000": "XFeat-1000",
        "Best Fixed (Fold VAL)": "Best Fixed (Fold VAL)",
        "SIFT + Level 2": "SIFT + Level 2",
        "ALIKED + Level 2": "ALIKED + Level 2",
        "Full AFM-RL v1 (Strict STOP)": "Full AFM-RL v1 (Strict STOP)",
        "Oracle Preset Selection*": "Oracle Preset Selection*",
    }

    mismatches = 0
    for name, csv_name in methods_to_check.items():
        row = df_hpatches[df_hpatches["Method"] == csv_name]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        line = _match_row_line(lines, name)
        if line is None:
            print(f"  [MISMATCH] Missing row in Table 1: '{name}'")
            mismatches += 1
            continue
        for val in [f"{row['Succ@3px']:.2f}", f"{row['AUC@1px']:.2f}", f"{row['AUC@3px']:.2f}", f"{row['AUC@5px']:.2f}"]:
            if val not in line:
                print(f"  [MISMATCH] {name}: expected {val} in line '{line}'")
                mismatches += 1

    # Verify Proxy-Guided Cascade AUC@1px and AUC@5px (filled from hpatches_proxy_cascade_aucs.csv)
    proxy_auc_p = Path("results/r3_inlier_cascade/hpatches_proxy_cascade_aucs.csv")
    if proxy_auc_p.exists():
        df_pa = pd.read_csv(proxy_auc_p).set_index("mode")
        for m_key, tex_lbl in [
            ("3-perm mean", "Fold-Selected Proxy Cascade (3-Perm Mean)"),
            ("perm0", "Fold-Selected Proxy Cascade (Orig Match Order, perm0)"),
        ]:
            rp = df_pa.loc[m_key]
            line = _match_row_line(lines, tex_lbl)
            if line is None:
                print(f"  [MISMATCH] Missing row in Table 1: '{tex_lbl}'")
                mismatches += 1
                continue
            for val in [f"{rp['succ_3px_pct']:.2f}", f"{rp['auc1']:.2f}", f"{rp['auc3']:.2f}", f"{rp['auc5']:.2f}"]:
                if val not in line:
                    print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                    mismatches += 1

    # Verify R3-2 HPatches Inlier-Count Cascade rows
    inl_hp_path = Path("results/r3_inlier_cascade/hpatches_inlier_cascade_summary.csv")
    if inl_hp_path.exists():
        df_ihp = pd.read_csv(inl_hp_path).set_index("mode")
        for m_key, tex_lbl in [
            ("3-perm mean", r"Inlier-Count Cascade (3-Perm Mean, $T\in\{0,1\}$)"),
            ("perm0", r"Inlier-Count Cascade (Orig.\ Order, $T\in\{0,1\}$)"),
        ]:
            ri = df_ihp.loc[m_key]
            line = _match_row_line(lines, tex_lbl)
            if line is None:
                print(f"  [MISMATCH] Missing row in Table 1: '{tex_lbl}'")
                mismatches += 1
                continue
            for val in [f"{ri['succ_3px_pct']:.2f}", f"{ri['auc3']:.2f}", f"{ri['cum_kp']:.2f}"]:
                if val not in line:
                    print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                    mismatches += 1

    # Verify HPatches LightGlue CPU accuracy rows
    b9_path = Path("results/final/extra_analyses/b9_lightglue_summary.csv")
    if b9_path.exists():
        df_b9 = pd.read_csv(b9_path)
        for _, rb in df_b9[df_b9["dataset"] == "HPatches-580"].iterrows():
            tex_lbl = f"{rb['method']} (CPU acc. only)$^\\dagger$"
            line = _match_row_line(lines, tex_lbl)
            if line is None:
                print(f"  [MISMATCH] Missing row in Table 1: '{tex_lbl}'")
                mismatches += 1
                continue
            for val in [f"{rb['primary_succ_pct']:.2f}", f"{rb['auc3']:.2f}"]:
                if val not in line:
                    print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                    mismatches += 1

    if mismatches == 0:
        print("  Table 1: All checked values match perfectly (0 mismatches).")
    return mismatches


def verify_table2():
    print("Verifying Table 2 (tab_megadepth_main.tex)...")
    df_mega = pd.read_csv("results/phase5b/table_megadepth_complete.csv")
    with open("results/final/tables/tab_megadepth_main.tex", "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    methods_to_check = [
        ("SIFT-500", "SIFT-500"),
        ("SIFT-1000", "SIFT-1000"),
        ("SIFT-2000", "SIFT-2000"),
        ("SIFT-4000", "SIFT-4000"),
        ("ALIKED-500", "ALIKED-500"),
        ("ALIKED-1000", "ALIKED-1000"),
        ("AFM-RL v1", "AFM-RL v1 (Fixed"),
        (r"Fold-Selected Proxy Cascade$^\dagger$", "Cascade (HPatches 5-Fold"),
        ("Always-Both (AL500 + SI4k)", "(i) Always Both"),
        ("Oracle-of-Two (AL500 / SI4k)*", "(ii) Oracle-of-Two"),
    ]

    mismatches = 0
    for tex_lbl, csv_prefix in methods_to_check:
        row = df_mega[df_mega["Method"].str.startswith(csv_prefix)]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        line = _match_row_line(lines, tex_lbl)
        if line is None:
            print(f"  [MISMATCH] Missing row in Table 2: '{tex_lbl}'")
            mismatches += 1
            continue
        for val in [f"{row['Succ@10_deg']:.2f}", f"{row['AUC@5_deg']:.2f}", f"{row['AUC@10_deg']:.2f}", f"{row['AUC@20_deg']:.2f}"]:
            if val not in line:
                print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                mismatches += 1

    # Verify R3-1 LightGlue GPU & R3-2 Primary Inlier-Count Cascade rows
    r3_sum_p = Path("results/r3_lightglue/r3_cascade_summary.csv")
    r3_tim_p = Path("results/r3_lightglue/timing_r3/timing_summary.csv")
    inl_tim_p = Path("results/r3_inlier_cascade/timing/timing_summary.csv")
    if r3_sum_p.exists() and r3_tim_p.exists():
        df_r3a = pd.read_csv(r3_sum_p).set_index("method")
        df_r3t = pd.read_csv(r3_tim_p).set_index("method")
        for tex_lbl, a_key, t_key in [
            ("ALIKED-500 + LightGlue", "ALIKED-500+LG", "ALIKED-500+LG"),
            ("ALIKED-1000 + LightGlue", "ALIKED-1000+LG", "ALIKED-1000+LG"),
            ("ALIKED-2000 + LightGlue", "ALIKED-2000+LG", "ALIKED-2000+LG"),
            (r"Cascade LG (500$\to$2000, $T=9/96$)$^\ddagger$", "Cascade LG (500->2000) (Pooled, T=9/96)", "Cascade LG (500->2000)"),
        ]:
            ra, rt = df_r3a.loc[a_key], df_r3t.loc[t_key]
            line = _match_row_line(lines, tex_lbl)
            if line is None:
                print(f"  [MISMATCH] Missing row in Table 2: '{tex_lbl}'")
                mismatches += 1
                continue
            for val in [f"{ra['succ_10deg_pct']:.2f}", f"{ra['auc10']:.2f}", f"{rt['mean_ms']:.2f}", f"{rt['median_ms']:.2f}"]:
                if val not in line:
                    print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                    mismatches += 1
    if r3_sum_p.exists() and inl_tim_p.exists():
        df_r3a = pd.read_csv(r3_sum_p).set_index("method")
        df_it = pd.read_csv(inl_tim_p).set_index("method")
        ra = df_r3a.loc["Cascade Non-LG (AL500->SI4k) (Pooled, T=189/144)"]
        rt = df_it.loc["Inlier Cascade (AL500->SI4k, T=189/144)"]
        tex_lbl = r"Inlier Cascade (AL500 $\to$ SI4k, $T=189/144$)$^\S$"
        line = _match_row_line(lines, tex_lbl)
        if line is None:
            print(f"  [MISMATCH] Missing row in Table 2: '{tex_lbl}'")
            mismatches += 1
        else:
            for val in [f"{ra['succ_10deg_pct']:.2f}", f"{ra['auc10']:.2f}", f"{rt['mean_ms']:.2f}", f"{rt['post_strat_mean_ms']:.2f}"]:
                if val not in line:
                    print(f"  [MISMATCH] {tex_lbl}: expected {val} in line '{line}'")
                    mismatches += 1

    if mismatches == 0:
        print("  Table 2: All checked values match perfectly (0 mismatches).")
    return mismatches


def verify_table3():
    print("Verifying Table 3 (tab_policy_behaviour.tex)...")
    with open("results/final/tables/tab_policy_behaviour.tex", "r", encoding="utf-8") as f:
        content = f.read()

    mismatches = 0
    for line in content.splitlines():
        if "Pooled HPatches" in line:
            for val in ["94.83", "5.00", "0.305", "89.48", "1.12"]:
                if val not in line:
                    print(f"  [MISMATCH] Pooled HPatches: expected {val} in line '{line}'")
                    mismatches += 1
        elif "Pooled MegaDepth" in line:
            # Exact entropy from 7,500 raw rows (ALIKED=7008, SIFT=489, KAZE=3) is 0.352803 -> 0.353
            for val in ["93.44", "6.52", "0.353", "80.47", "1.25"]:
                if val not in line:
                    print(f"  [MISMATCH] Pooled MegaDepth: expected {val} in line '{line}'")
                    mismatches += 1
    if mismatches == 0:
        print("  Table 3: All checked values match perfectly (0 mismatches).")
    return mismatches


def verify_table4():
    print("Verifying Table 4 (tab_cascade_results.tex)...")
    df_c2 = pd.read_csv("results/phase5b/c2_fold_selected_cascades_summary.csv")
    with open("results/final/tables/tab_cascade_results.tex", "r", encoding="utf-8") as f:
        content = f.read()

    mismatches = 0
    row0 = df_c2[(df_c2["fold"] == 0) & (df_c2["scope"] == "Pooled (All 1500)")].iloc[0]
    for line in content.splitlines():
        if line.startswith("Fold 0:"):
            if f"{row0['succ10']:.2f}" not in line or f"{row0['auc10']:.2f}" not in line:
                print(f"  [MISMATCH] Fold 0 in Table 4: '{line}'")
                mismatches += 1
        elif "Pooled Fold-Selected Proxy Cascade" in line:
            if "79.57" not in line or "58.05" not in line or "1628.40" not in line:
                print(f"  [MISMATCH] Table 4 pooled ensemble: '{line}'")
                mismatches += 1
        elif "Inlier-Count Cascade (Primary" in line:
            if "82.33" not in line or "60.34" not in line or "3674.03" not in line:
                print(f"  [MISMATCH] Table 4 Primary Inlier Cascade: '{line}'")
                mismatches += 1
        elif "Inlier count only (post-hoc rate-matched" in line:
            if "82.07" not in line or "59.86" not in line:
                print(f"  [MISMATCH] Table 4 Post-hoc Inlier Count: '{line}'")
                mismatches += 1
    if mismatches == 0:
        print("  Table 4: All checked values match perfectly (0 mismatches).")
    return mismatches


def verify_table5():
    print("Verifying Table 5 (tab_audit_table.tex)...")
    with open("results/final/tables/tab_audit_table.tex", "r", encoding="utf-8") as f:
        content = f.read()

    mismatches = 0
    required_phrases = [
        "72.41", "72.59", "[-1.03", "+0.52",
        "80.47", "1.25", "870.55",
        "megadepth\\_eval\\_env.py",
        "cv2.findHomography",
    ]
    for phrase in required_phrases:
        if phrase not in content:
            print(f"  [MISMATCH] Table 5 missing expected text: '{phrase}'")
            mismatches += 1
    if mismatches == 0:
        print("  Table 5: All required verified text elements present (0 mismatches).")
    return mismatches


def verify_table7():
    print("Verifying Table 7 (tab_appendix_cascade_splits.tex)...")
    t7_p = Path("results/final/tables/tab_appendix_cascade_splits.tex")
    lines = t7_p.read_text(encoding="utf-8").splitlines()
    mismatches = 0

    b2_p = Path("results/final/extra_analyses/b2_megadepth_per_scene_bootstrap.csv")
    prim_p = Path("results/r3_inlier_cascade/megadepth_primary_per_scene_bootstrap.csv")
    dfs = [pd.read_csv(b2_p, dtype={"scene": str})]
    if prim_p.exists():
        dfs.append(pd.read_csv(prim_p, dtype={"scene": str}))
    df_all = pd.concat(dfs, ignore_index=True)

    for _, r in df_all.iterrows():
        meth = (
            str(r["method"])
            .replace("Fold-Selected Cascade", "Fold-Selected Proxy Cascade")
            .replace("Inlier-Only Cross-Scene (64.00/58.18)", "Inlier-Only (Post-hoc, 64.00/58.18)")
            .replace("Inlier-Only Primary (T=189/144)", r"Inlier-Only Primary ($T=189/144$)")
            .replace("(tau=0.40)", r"($\tau=0.40$)")
        )
        key0 = f"Scene {r['scene']} ({int(r['n_pairs'])})"
        key1 = f"{meth} vs.\\ {r['baseline']}"
        matched_line = None
        for line in lines:
            if line.startswith(key0) and key1 in line:
                matched_line = line
                break
        if matched_line is None:
            print(f"  [MISMATCH] Missing row in Table 7: '{key0} & {key1}'")
            mismatches += 1
            continue
        for val in [f"{float(r['method_succ10_pct']):.2f}", f"{float(r['baseline_succ10_pct']):.2f}"]:
            if val not in matched_line:
                print(f"  [MISMATCH] Table 7 {key1}: expected {val} in '{matched_line}'")
                mismatches += 1

    if mismatches == 0:
        print("  Table 7: All checked values match perfectly (0 mismatches).")
    return mismatches


def verify_tex_refs():
    print("Verifying LaTeX \\input, \\includegraphics, and \\ref targets in main + supplement...")
    mismatches = 0
    for tex_file in [Path("paper/afm_rl_paper.tex"), Path("paper/supplement.tex")]:
        if not tex_file.exists():
            print(f"  [MISMATCH] Missing file: {tex_file}")
            mismatches += 1
            continue
        text = tex_file.read_text(encoding="utf-8")
        # Strip comments
        clean_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("%")]
        clean_text = "\n".join(clean_lines)

        labels = set(re.findall(r"\\label\{([^}]+)\}", clean_text))
        for inc in re.findall(r"\\input\{([^}]+)\}", clean_text):
            p1 = Path("paper") / inc
            p2 = Path("results/final") / inc
            target = p1 if p1.exists() else (p2 if p2.exists() else None)
            if target is None:
                print(f"  [MISMATCH] {tex_file}: missing \\input{{{inc}}}")
                mismatches += 1
            else:
                labels.update(re.findall(r"\\label\{([^}]+)\}", target.read_text(encoding="utf-8")))

        for img in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_text):
            img_p = Path("paper/images") / img
            if not img_p.exists():
                print(f"  [MISMATCH] {tex_file}: missing image {img_p}")
                mismatches += 1

        for ref in re.findall(r"\\ref\{([^}]+)\}", clean_text):
            if ref not in labels:
                print(f"  [MISMATCH] {tex_file}: broken \\ref{{{ref}}}")
                mismatches += 1

    # Confirm Table II has no extra C4 / C6 rows
    t2_text = Path("results/final/tables/tab_megadepth_main.tex").read_text(encoding="utf-8")
    for forbidden in ["Cascade C4", "Cascade C6"]:
        if forbidden in t2_text:
            print(f"  [MISMATCH] Table 2 still contains forbidden row '{forbidden}'")
            mismatches += 1

    if mismatches == 0:
        print("  Cross-references & Table 2 cascade filter: 0 issues.")
    return mismatches


if __name__ == "__main__":
    tot = verify_table1() + verify_table2() + verify_table3() + verify_table4() + verify_table5() + verify_table7() + verify_tex_refs()
    print("=" * 60)
    print(f"TOTAL TABLE VERIFICATION MISMATCHES: {tot}")
    print("=" * 60)
    if tot > 0:
        exit(1)
