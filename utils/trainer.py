"""
Training engine and evaluation utilities for HVDER.
Implements:
  - Training loop with early stopping
  - Fixed-modality-missing evaluation (paper Table I / II)
  - Random-modality-missing evaluation (paper Table III / IV)
  - Metrics: ACC2, F1-score
"""

import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from data.dataset import (
    apply_missing_fixed, apply_missing_random,
    FIXED_COMBINATIONS, get_dataloader
)


# ══════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred):
    """Returns (acc2 %, f1 %) rounded to 1 decimal."""
    acc = accuracy_score(y_true, y_pred) * 100
    f1  = f1_score(y_true, y_pred, average="binary", zero_division=0) * 100
    return round(acc, 1), round(f1, 1)


# ══════════════════════════════════════════════════════════════
# One Training Epoch
# ══════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, optimizer, device,
                    missing_mode="random", missing_rate=0.3,
                    combo_key=None, rng=None):
    """
    missing_mode : 'random' | 'fixed'
    missing_rate : used when mode='random'
    combo_key    : used when mode='fixed', e.g. 't,v'
    """
    model.train()
    total_loss = 0.0
    loss_parts = dict(L_rec=0, L_kl=0, L_coarse=0, L_fine=0, L_align=0, L_cls=0)
    n_batches  = 0

    for batch in loader:
        B = batch["mask"].shape[0]

        # Apply missing pattern
        if missing_mode == "fixed" and combo_key:
            batch["mask"] = apply_missing_fixed(batch["mask"], combo_key)
        else:
            batch["mask"] = apply_missing_random(B, missing_rate, rng=rng)

        # Move to device
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()
        out = model(batch)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += out["loss"].item()
        for k in loss_parts:
            loss_parts[k] += out[k]
        n_batches += 1

    avg = total_loss / max(n_batches, 1)
    avg_parts = {k: v / max(n_batches, 1) for k, v in loss_parts.items()}
    return avg, avg_parts


# ══════════════════════════════════════════════════════════════
# Evaluation (one pass over a loader)
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(model, loader, device,
             missing_mode="random", missing_rate=0.3,
             combo_key=None, rng=None, use_diffusion=False):
    """
    Runs inference and returns (acc2, f1).
    use_diffusion: if True, use full DDPM completion (slow but most faithful to paper).
                   if False, use deterministic VAE encoder (fast approximation).
    """
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        B = batch["mask"].shape[0]

        if missing_mode == "fixed" and combo_key:
            batch["mask"] = apply_missing_fixed(batch["mask"], combo_key)
        else:
            batch["mask"] = apply_missing_random(B, missing_rate, rng=rng)

        labels = batch["label"].numpy()

        if use_diffusion:
            preds, _ = model.predict(batch, device=device)
            preds = preds.cpu().numpy()
        else:
            # Fast path: use VAE mean (no sampling), skip diffusion
            batch = {k: v.to(device) for k, v in batch.items()}
            out   = model(batch)
            preds = (out["y_pred"].cpu() >= 0.5).long().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    return compute_metrics(all_labels, all_preds)


# ══════════════════════════════════════════════════════════════
# Full Training Loop
# ══════════════════════════════════════════════════════════════
def train(model, train_loader, val_loader, device,
          n_epochs=80, lr=1e-4, patience=10,
          missing_mode="random", missing_rate=0.3,
          combo_key=None, verbose=True, rng=None):
    """
    Trains HVDER with early stopping on validation ACC2.
    Returns: best_val_acc2, best_val_f1, training_history dict
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5)

    best_val_acc2 = 0.0
    best_val_f1   = 0.0
    best_state    = None
    no_improve    = 0
    history       = {"train_loss": [], "val_acc2": [], "val_f1": []}

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        loss, parts = train_one_epoch(
            model, train_loader, optimizer, device,
            missing_mode, missing_rate, combo_key, rng)

        val_acc2, val_f1 = evaluate(
            model, val_loader, device,
            missing_mode, missing_rate, combo_key, rng=rng, use_diffusion=False)

        scheduler.step(val_acc2)
        history["train_loss"].append(loss)
        history["val_acc2"].append(val_acc2)
        history["val_f1"].append(val_f1)

        if val_acc2 > best_val_acc2:
            best_val_acc2 = val_acc2
            best_val_f1   = val_f1
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1

        if verbose and (epoch % 5 == 0 or epoch == 1):
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{n_epochs} | loss={loss:.4f} "
                  f"| val ACC2={val_acc2:.1f}% F1={val_f1:.1f}% "
                  f"| best={best_val_acc2:.1f}% | {elapsed:.1f}s")

        if no_improve >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return best_val_acc2, best_val_f1, history


# ══════════════════════════════════════════════════════════════
# Fixed-missing benchmark  (paper Tables I and II)
# ══════════════════════════════════════════════════════════════
def run_fixed_missing_benchmark(model_class, model_kwargs,
                                dataset, device, data_dir=None,
                                n_epochs=40, batch_size=64,
                                verbose=True):
    """
    Trains + tests HVDER for each of the 7 fixed modality combinations.
    Returns: dict {combo_key: (test_acc2, test_f1)}
    """
    results = {}
    combos  = list(FIXED_COMBINATIONS.keys())

    for combo in combos:
        if verbose:
            print(f"\n{'─'*60}")
            print(f"  Fixed missing: [{combo}]  (dataset={dataset})")
            print(f"{'─'*60}")

        train_loader = get_dataloader("train", dataset, data_dir, batch_size)
        val_loader   = get_dataloader("val",   dataset, data_dir, batch_size)
        test_loader  = get_dataloader("test",  dataset, data_dir, batch_size)

        model = model_class(**model_kwargs).to(device)
        rng   = np.random.default_rng(42)

        train(model, train_loader, val_loader, device,
              n_epochs=n_epochs, missing_mode="fixed",
              combo_key=combo, verbose=verbose, rng=rng)

        test_acc2, test_f1 = evaluate(
            model, test_loader, device,
            missing_mode="fixed", combo_key=combo, rng=rng)

        results[combo] = (test_acc2, test_f1)
        if verbose:
            print(f"  Test  ACC2={test_acc2:.1f}%  F1={test_f1:.1f}%")

    return results


# ══════════════════════════════════════════════════════════════
# Random-missing benchmark  (paper Tables III and IV)
# ══════════════════════════════════════════════════════════════
def run_random_missing_benchmark(model, train_loader, val_loader, test_loader,
                                 device, dataset, mr_values=None,
                                 n_epochs=40, n_seeds=3, verbose=True):
    """
    Trains once (MR=0.3 general), then tests at each MR level with 3 seeds.
    Returns: dict {mr: (mean_acc2, mean_f1)}
    """
    if mr_values is None:
        mr_values = [round(x, 1) for x in np.arange(0.0, 0.8, 0.1)]

    # Train model (general random missing at MR=0.3)
    rng = np.random.default_rng(42)
    if verbose:
        print(f"\n{'─'*60}")
        print(f"  Training for random-missing benchmark (dataset={dataset})")
        print(f"{'─'*60}")

    train(model, train_loader, val_loader, device,
          n_epochs=n_epochs, missing_mode="random",
          missing_rate=0.3, verbose=verbose, rng=rng)

    # Test at each MR
    results = {}
    for mr in mr_values:
        acc2_runs, f1_runs = [], []
        for seed in range(n_seeds):
            rng_test = np.random.default_rng(seed * 100 + 77)
            acc2, f1 = evaluate(
                model, test_loader, device,
                missing_mode="random", missing_rate=mr, rng=rng_test)
            acc2_runs.append(acc2)
            f1_runs.append(f1)

        mean_acc2 = round(np.mean(acc2_runs), 1)
        mean_f1   = round(np.mean(f1_runs), 1)
        results[mr] = (mean_acc2, mean_f1)

        if verbose:
            print(f"  MR={mr:.1f}  →  ACC2={mean_acc2:.1f}%  F1={mean_f1:.1f}%")

    return results
