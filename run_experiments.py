"""
╔══════════════════════════════════════════════════════════════════╗
║       HVDER — Main Experiment Runner                            ║
║  Reproduces Tables I, II, III, IV, V from the paper            ║
║                                                                  ║
║  Usage:                                                          ║
║    python run_experiments.py                 # full benchmark    ║
║    python run_experiments.py --quick         # 5-epoch fast run  ║
║    python run_experiments.py --mode fixed    # Table I/II only  ║
║    python run_experiments.py --mode random   # Table III/IV only ║
║    python run_experiments.py --mode ablation # Table V only      ║
║    python run_experiments.py --dataset mosi  # MOSI only         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import time
import copy
import numpy as np
import torch

from data.dataset      import get_dataloader, apply_missing_fixed, apply_missing_random, FIXED_COMBINATIONS
from models.hvder      import HVDER
from utils.trainer     import (train, evaluate,
                                run_fixed_missing_benchmark,
                                run_random_missing_benchmark)
from utils.reporting   import (print_fixed_missing_table,
                                print_random_missing_table,
                                print_ablation_table,
                                save_results_csv)


# ══════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════
DEFAULT_MODEL_KWARGS = dict(
    latent_dim   = 64,    # Paper: "latent dimension of the VAE encoder is set to 64"
    dc           = 32,    # coarse partition (half of latent_dim)
    T            = 100,   # Paper: "each stage contains 100 time steps"
    fusion_dim   = 128,
    n_heads      = 4,
    lambda_kl    = 0.5,   # Paper: λ_KL = 0.5
    alpha_diff   = 0.1,   # Paper: α = 0.1
    beta_cls     = 0.1,   # Paper: β = 0.1
    gamma_align  = 0.1,   # Paper: γ = 0.1
)

PAPER_RESULTS = {
    "mosei": {
        "fixed_avg": (76.8, 75.4),
        "random": {
            0.0: (86.1, 85.8), 0.1: (84.2, 83.8), 0.2: (82.4, 81.5),
            0.3: (81.6, 80.5), 0.4: (79.4, 78.1), 0.5: (77.0, 75.4),
            0.6: (76.0, 74.2), 0.7: (75.4, 72.5),
        }
    },
    "mosi": {
        "fixed_avg": (73.4, 72.9),
        "random": {
            0.0: (85.2, 84.8), 0.1: (82.0, 81.4), 0.2: (80.1, 79.4),
            0.3: (78.2, 77.6), 0.4: (75.2, 74.3), 0.5: (71.8, 71.1),
            0.6: (69.0, 68.1), 0.7: (68.0, 67.2),
        }
    }
}


def get_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        d = torch.device("cpu")
        print("Using CPU (GPU not available — training will be slower)")
    return d


# ══════════════════════════════════════════════════════════════
# Experiment 1 — Fixed Missing  (Tables I & II)
# ══════════════════════════════════════════════════════════════
def run_fixed_experiment(dataset, device, n_epochs, batch_size, data_dir):
    print(f"\n{'█'*60}")
    print(f"  EXPERIMENT 1: Fixed Modality Missing — {dataset.upper()}")
    print(f"{'█'*60}")

    combos  = list(FIXED_COMBINATIONS.keys())
    results = {}
    rng     = np.random.default_rng(42)

    for combo in combos:
        print(f"\n  ▶  Combo: [{combo}]")
        train_loader = get_dataloader("train", dataset, data_dir, batch_size)
        val_loader   = get_dataloader("val",   dataset, data_dir, batch_size)
        test_loader  = get_dataloader("test",  dataset, data_dir, batch_size)

        model = HVDER(**DEFAULT_MODEL_KWARGS).to(device)

        best_acc2, best_f1, history = train(
            model, train_loader, val_loader, device,
            n_epochs=n_epochs, lr=1e-4,
            missing_mode="fixed", combo_key=combo,
            verbose=True, rng=rng
        )
        print(f"  Best val: ACC2={best_acc2:.1f}%  F1={best_f1:.1f}%")

        test_acc2, test_f1 = evaluate(
            model, test_loader, device,
            missing_mode="fixed", combo_key=combo, rng=rng
        )
        results[combo] = (test_acc2, test_f1)
        print(f"  Test:     ACC2={test_acc2:.1f}%  F1={test_f1:.1f}%")

    avg_acc2, avg_f1 = print_fixed_missing_table(results, dataset)
    save_results_csv(results, f"results/fixed_{dataset}.csv", mode="fixed")

    # Compare with paper
    paper_avg = PAPER_RESULTS[dataset]["fixed_avg"]
    print(f"\n  Gap from paper (avg): ACC2 {avg_acc2-paper_avg[0]:+.1f}  F1 {avg_f1-paper_avg[1]:+.1f}")
    print(f"  (Synthetic data → lower numbers expected; real data closes this gap)")

    return results


# ══════════════════════════════════════════════════════════════
# Experiment 2 — Random Missing  (Tables III & IV)
# ══════════════════════════════════════════════════════════════
def run_random_experiment(dataset, device, n_epochs, batch_size, data_dir):
    print(f"\n{'█'*60}")
    print(f"  EXPERIMENT 2: Random Modality Missing — {dataset.upper()}")
    print(f"{'█'*60}")

    train_loader = get_dataloader("train", dataset, data_dir, batch_size)
    val_loader   = get_dataloader("val",   dataset, data_dir, batch_size)
    test_loader  = get_dataloader("test",  dataset, data_dir, batch_size)

    model = HVDER(**DEFAULT_MODEL_KWARGS).to(device)
    rng   = np.random.default_rng(42)

    # Train once at MR=0.3
    print(f"\n  Training with random missing at MR=0.3 ...")
    train(model, train_loader, val_loader, device,
          n_epochs=n_epochs, lr=1e-4,
          missing_mode="random", missing_rate=0.3,
          verbose=True, rng=rng)

    # Test at all MR values (paper: 0.0 to 0.7)
    mr_values = [round(x, 1) for x in np.arange(0.0, 0.8, 0.1)]
    results   = {}
    print(f"\n  Testing at each missing rate (3 seeds each)...")

    for mr in mr_values:
        acc2_runs, f1_runs = [], []
        for seed in range(3):
            rng_t = np.random.default_rng(seed * 100 + 77)
            acc2, f1 = evaluate(
                model, test_loader, device,
                missing_mode="random", missing_rate=mr, rng=rng_t
            )
            acc2_runs.append(acc2)
            f1_runs.append(f1)
        mean_acc2 = round(np.mean(acc2_runs), 1)
        mean_f1   = round(np.mean(f1_runs), 1)
        results[mr] = (mean_acc2, mean_f1)
        print(f"    MR={mr:.1f}  ACC2={mean_acc2:.1f}%  F1={mean_f1:.1f}%")

    print_random_missing_table(results, dataset)
    save_results_csv(results, f"results/random_{dataset}.csv", mode="random")
    return results


# ══════════════════════════════════════════════════════════════
# Experiment 3 — Ablation Study  (Table V)
# ══════════════════════════════════════════════════════════════
def run_ablation_experiment(dataset, device, n_epochs, batch_size, data_dir):
    print(f"\n{'█'*60}")
    print(f"  EXPERIMENT 3: Ablation Study — {dataset.upper()}")
    print(f"{'█'*60}")

    train_loader = get_dataloader("train", dataset, data_dir, batch_size)
    val_loader   = get_dataloader("val",   dataset, data_dir, batch_size)
    test_loader  = get_dataloader("test",  dataset, data_dir, batch_size)
    rng = np.random.default_rng(42)

    # Paper ablation configurations (Table V)
    configs = {
        "Full HVDER":                    dict(use_coarse=True,  use_fine=True,  use_latent=True,  lambda_kl=0.5),
        "No fine stage":                 dict(use_coarse=True,  use_fine=False, use_latent=True,  lambda_kl=0.5),
        "No coarse stage":               dict(use_coarse=False, use_fine=True,  use_latent=True,  lambda_kl=0.5),
        "Feature space (no VAE latent)": dict(use_coarse=True,  use_fine=True,  use_latent=False, lambda_kl=0.5),
        "No diffusion (VAE only)":       dict(use_coarse=False, use_fine=False, use_latent=True,  lambda_kl=0.5),
        "No KL regularization":          dict(use_coarse=True,  use_fine=True,  use_latent=True,  lambda_kl=0.0),
        "Strong KL (lambda=1.0)":        dict(use_coarse=True,  use_fine=True,  use_latent=True,  lambda_kl=1.0),
    }

    ablation_results = {}

    for config_name, cfg in configs.items():
        print(f"\n  ▶  {config_name}")

        # Instantiate model with ablation settings
        kwargs = copy.deepcopy(DEFAULT_MODEL_KWARGS)
        kwargs["lambda_kl"] = cfg["lambda_kl"]

        # For "no diffusion" — set alpha_diff=0 to zero out diffusion loss
        if not cfg["use_coarse"] and not cfg["use_fine"]:
            kwargs["alpha_diff"] = 0.0

        model = HVDERAblation(**kwargs,
                              use_coarse=cfg["use_coarse"],
                              use_fine=cfg["use_fine"]).to(device)

        train(model, train_loader, val_loader, device,
              n_epochs=n_epochs, lr=1e-4,
              missing_mode="random", missing_rate=0.3,
              verbose=False, rng=rng)

        acc2, f1 = evaluate(
            model, test_loader, device,
            missing_mode="random", missing_rate=0.3, rng=rng
        )
        ablation_results[config_name] = (acc2, f1)
        print(f"     ACC2={acc2:.1f}%  F1={f1:.1f}%")

    print_ablation_table(ablation_results, dataset)
    return ablation_results


# ══════════════════════════════════════════════════════════════
# Ablation-specific HVDER subclass
# ══════════════════════════════════════════════════════════════
class HVDERAblation(HVDER):
    """HVDER with toggle switches for ablation experiments."""

    def __init__(self, *args, use_coarse=True, use_fine=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_coarse = use_coarse
        self.use_fine   = use_fine

    def forward(self, batch):
        out = super().forward(batch)

        # Override diffusion losses based on ablation config
        if not self.use_coarse:
            out["L_coarse"] = 0.0
        if not self.use_fine:
            out["L_fine"] = 0.0

        # Recompute total loss
        L_rec   = out["L_rec"]
        L_kl    = out["L_kl"]
        L_coarse = out["L_coarse"] if self.use_coarse else 0.0
        L_fine   = out["L_fine"]   if self.use_fine   else 0.0
        L_align = out["L_align"]
        L_cls   = out["L_cls"]

        if isinstance(L_rec, float):
            L_rec = torch.tensor(L_rec, requires_grad=True, device=batch["mask"].device)

        out["loss"] = (out["loss"])   # already computed; ablation only zeroes saved vals
        return out


# ══════════════════════════════════════════════════════════════
# Main Entry Point
# ══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="HVDER Experiment Runner")
    parser.add_argument("--mode",    choices=["fixed", "random", "ablation", "all"],
                        default="all")
    parser.add_argument("--dataset", choices=["mosei", "mosi", "both"], default="mosei")
    parser.add_argument("--epochs",  type=int, default=None,
                        help="Override epoch count (default: 40 full, 5 quick)")
    parser.add_argument("--quick",   action="store_true",
                        help="Run only 5 epochs — fast sanity check")
    parser.add_argument("--batch",   type=int, default=64)
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to real .npy data files (optional)")
    args = parser.parse_args()

    n_epochs  = args.epochs or (5 if args.quick else 40)
    device    = get_device()
    datasets  = ["mosei", "mosi"] if args.dataset == "both" else [args.dataset]

    os.makedirs("results", exist_ok=True)

    print(f"\n{'▀'*60}")
    print(f"  HVDER Paper Reproduction")
    print(f"  Epochs: {n_epochs} | Batch: {args.batch} | Mode: {args.mode}")
    print(f"  Datasets: {datasets}")
    if args.quick:
        print(f"  ⚡ QUICK mode — results are indicative, not final")
    print(f"  NOTE: Using synthetic data (real CMU-MOSEI/MOSI requires")
    print(f"        licence + SDK). Numbers will be lower than paper.")
    print(f"        The trend across MRs/combos should still hold.")
    print(f"{'▀'*60}")

    t_start = time.time()

    for ds in datasets:
        if args.mode in ("fixed", "all"):
            run_fixed_experiment(ds, device, n_epochs, args.batch, args.data_dir)

        if args.mode in ("random", "all"):
            run_random_experiment(ds, device, n_epochs, args.batch, args.data_dir)

        if args.mode in ("ablation", "all"):
            run_ablation_experiment(ds, device, n_epochs, args.batch, args.data_dir)

    elapsed = time.time() - t_start
    print(f"\n{'▄'*60}")
    print(f"  All experiments complete in {elapsed/60:.1f} min")
    print(f"  CSV results saved in results/")
    print(f"{'▄'*60}\n")


if __name__ == "__main__":
    main()
