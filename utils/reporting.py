"""
Results formatting, table printing, and CSV export.
Matches the table format used in the paper (Tables I–V).
"""

import os
import csv
import numpy as np


def print_fixed_missing_table(results_dict, dataset="MOSEI"):
    """
    Print Table I / II style output.
    results_dict: {combo_key: (acc2, f1)}
    """
    combos = ["t", "v", "a", "t,v", "t,a", "v,a", "t,v,a"]
    header = f"\n{'═'*52}\n  FIXED MODALITY MISSING — CMU-{dataset.upper()}\n{'═'*52}"
    print(header)
    print(f"  {'Combo':<10} {'ACC2':>8} {'F1':>8}")
    print(f"  {'─'*28}")

    acc_vals, f1_vals = [], []
    for c in combos:
        acc2, f1 = results_dict.get(c, (0.0, 0.0))
        print(f"  {c:<10} {acc2:>7.1f}% {f1:>7.1f}%")
        acc_vals.append(acc2)
        f1_vals.append(f1)

    avg_acc = round(np.mean(acc_vals), 1)
    avg_f1  = round(np.mean(f1_vals), 1)
    print(f"  {'─'*28}")
    print(f"  {'Average':<10} {avg_acc:>7.1f}% {avg_f1:>7.1f}%")
    print(f"  {'═'*28}")
    print(f"\n  Paper reports for HVDER on CMU-{dataset.upper()}:")
    if dataset.upper() == "MOSEI":
        print(f"    Average ACC2/F1 = 76.8 / 75.4")
    else:
        print(f"    Average ACC2/F1 = 73.4 / 72.9")
    return avg_acc, avg_f1


def print_random_missing_table(results_dict, dataset="MOSEI"):
    """
    Print Table III / IV style output.
    results_dict: {mr: (acc2, f1)}
    """
    header = f"\n{'═'*52}\n  RANDOM MODALITY MISSING — CMU-{dataset.upper()}\n{'═'*52}"
    print(header)
    print(f"  {'MR':<8} {'ACC2':>8} {'F1':>8}   (paper HVDER)")
    print(f"  {'─'*36}")

    # Paper reference numbers (Tables III / IV)
    paper_ref_mosei = {
        0.0: (86.1, 85.8), 0.1: (84.2, 83.8), 0.2: (82.4, 81.5),
        0.3: (81.6, 80.5), 0.4: (79.4, 78.1), 0.5: (77.0, 75.4),
        0.6: (76.0, 74.2), 0.7: (75.4, 72.5),
    }
    paper_ref_mosi = {
        0.0: (85.2, 84.8), 0.1: (82.0, 81.4), 0.2: (80.1, 79.4),
        0.3: (78.2, 77.6), 0.4: (75.2, 74.3), 0.5: (71.8, 71.1),
        0.6: (69.0, 68.1), 0.7: (68.0, 67.2),
    }
    ref = paper_ref_mosei if dataset.upper() == "MOSEI" else paper_ref_mosi

    acc_vals, f1_vals = [], []
    for mr, (acc2, f1) in sorted(results_dict.items()):
        r_acc, r_f1 = ref.get(round(mr, 1), ("—", "—"))
        ref_str = f"{r_acc}/{r_f1}" if isinstance(r_acc, float) else "—"
        print(f"  {mr:<8.1f} {acc2:>7.1f}% {f1:>7.1f}%   [{ref_str}]")
        acc_vals.append(acc2)
        f1_vals.append(f1)

    avg_acc = round(np.mean(acc_vals), 1)
    avg_f1  = round(np.mean(f1_vals), 1)
    print(f"  {'─'*36}")
    print(f"  {'Average':<8} {avg_acc:>7.1f}% {avg_f1:>7.1f}%")
    print(f"  {'═'*36}")


def print_ablation_table(ablation_results, dataset="MOSI"):
    """Print Table V style ablation."""
    header = f"\n{'═'*64}\n  ABLATION STUDY — CMU-{dataset.upper()}\n{'═'*64}"
    print(header)
    print(f"  {'Configuration':<35} {'ACC2':>7} {'F1':>7}")
    print(f"  {'─'*50}")
    for config_name, (acc2, f1) in ablation_results.items():
        marker = " ◀ best" if config_name == "Full HVDER" else ""
        print(f"  {config_name:<35} {acc2:>6.1f}% {f1:>6.1f}%{marker}")
    print(f"  {'═'*50}")


def save_results_csv(results, filepath, mode="fixed"):
    """Save results to CSV for analysis."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="") as f:
        if mode == "fixed":
            writer = csv.writer(f)
            writer.writerow(["combo", "acc2", "f1"])
            for combo, (acc2, f1) in results.items():
                writer.writerow([combo, acc2, f1])
        elif mode == "random":
            writer = csv.writer(f)
            writer.writerow(["missing_rate", "acc2", "f1"])
            for mr, (acc2, f1) in sorted(results.items()):
                writer.writerow([mr, acc2, f1])
    print(f"  Results saved to {filepath}")
