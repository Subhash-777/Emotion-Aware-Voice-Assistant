"""
model_training.py
=================
Located at: emotion_assistant_project/model_training.py

Trains two MLP regression models to predict continuous arousal scores.

OPTION A — sklearn MLPRegressor  (fast baseline, ~2 min)
OPTION B — PyTorch MLP           (production-grade, preferred)

Both models predict: â ∈ [-1.0, +1.0]  (continuous arousal score)

Architecture (PyTorch):
  Input  → Linear(D, 256) → BatchNorm1d → ReLU → Dropout(0.3)
  Hidden → Linear(256,128) → BatchNorm1d → ReLU → Dropout(0.3)
  Hidden → Linear(128, 64) → BatchNorm1d → ReLU → Dropout(0.2)
  Output → Linear(64, 1)   → (no activation — linear regression output)

Forward pass equations:
  z⁽¹⁾ = W⁽¹⁾X + b⁽¹⁾
  a⁽¹⁾ = ReLU(BN(z⁽¹⁾))
  â    = W⁽ᵒᵘᵗ⁾a⁽ᴸ⁾ + b⁽ᵒᵘᵗ⁾   ← linear output, no activation

Loss: L = (1/N) Σᵢ (âᵢ − aᵢ)²   [MSELoss]

Saves:
  models/mlp_regressor_best.pth    — best PyTorch checkpoint
  models/mlp_sklearn.pkl           — sklearn backup
  outputs/training_loss_curve.png  — train vs val loss per epoch

Run:
    python model_training.py                      # trains both models
    python model_training.py --model pytorch      # PyTorch only
    python model_training.py --model sklearn      # sklearn only
"""

import os
import sys
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from copy import deepcopy
from colorama import Fore, Style, init as colorama_init
from tabulate import tabulate

# ── sklearn ────────────────────────────────────────────────────────────────
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── PyTorch ────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Training hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE         = 64
MAX_EPOCHS         = 200
EARLY_STOP_PATIENCE= 25
LR                 = 0.001
WEIGHT_DECAY       = 1e-3
VAL_SPLIT          = 0.15     # 10% of training set → validation
RANDOM_SEED        = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# PYTORCH DATASET WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

class ArousalDataset(Dataset):
    """
    Simple PyTorch Dataset wrapping numpy feature matrices.

    Args:
        X : np.ndarray, shape (N, D)
        y : np.ndarray, shape (N,)
    """
    def __init__(self, X: np.ndarray, y: np.ndarray,label_noise: float = 0.0):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_orig      = y.copy()
        self.label_noise = label_noise

        # Add Gaussian noise to labels at construction time
        if label_noise > 0.0:
            y_noisy = y + np.random.normal(0, label_noise, size=y.shape)
            y_noisy = np.clip(y_noisy, -1.0, 1.0)   # keep in valid range
        else:
            y_noisy = y
            
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # (N,1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ══════════════════════════════════════════════════════════════════════════════
# PYTORCH MLP ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class ArousalMLP(nn.Module):
    """
    Multi-Layer Perceptron for continuous arousal regression.

    Architecture:
      Input  : Linear(input_dim → 256) → BatchNorm1d(256) → ReLU → Dropout(0.3)
      Hidden1: Linear(256 → 128)       → BatchNorm1d(128) → ReLU → Dropout(0.3)
      Hidden2: Linear(128 → 64)        → BatchNorm1d(64)  → ReLU → Dropout(0.2)
      Output : Linear(64 → 1)          → (no activation)

    Output range: unbounded real number, clipped to [-1.0, +1.0] post-inference.
    """

    def __init__(self, input_dim: int):
        super(ArousalMLP, self).__init__()
        self.input_dim = input_dim

        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
        )
        self.block3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )
        self.output_layer = nn.Linear(64, 1)

        # Weight initialisation — He (Kaiming) uniform for ReLU activations
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
          z¹ = W¹x + b¹
          a¹ = ReLU(BN(z¹))
          ...
          â  = Wᵒᵘᵗ·a³ + bᵒᵘᵗ    (linear output — no activation)
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.output_layer(x)
        return x                   # shape: (batch, 1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Inference mode: clamp output to [-1.0, +1.0]."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
        return torch.clamp(out, -1.0, 1.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_summary(self) -> str:
        lines = [
            f"ArousalMLP — {self.count_parameters():,} trainable parameters",
            f"  Input   : Linear({self.input_dim}, 256) → BN → ReLU → Dropout(0.3)",
            f"  Hidden1 : Linear(256, 128) → BN → ReLU → Dropout(0.3)",
            f"  Hidden2 : Linear(128,  64) → BN → ReLU → Dropout(0.2)",
            f"  Output  : Linear(64, 1)  [linear — no activation]",
        ]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# EARLY STOPPING CALLBACK
# ══════════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    """
    Monitors validation loss. Stops training if no improvement
    for `patience` consecutive epochs. Saves best model state.
    """

    def __init__(self, patience: int = EARLY_STOP_PATIENCE, delta: float = 1e-5):
        self.patience    = patience
        self.delta       = delta
        self.counter     = 0
        self.best_loss   = np.inf
        self.best_state  = None
        self.best_epoch  = 0
        self.should_stop = False

    def step(self, val_loss: float, model: nn.Module, epoch: int):
        if val_loss < self.best_loss - self.delta:
            self.best_loss  = val_loss
            self.best_state = deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.counter    = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ══════════════════════════════════════════════════════════════════════════════
# OPTION B — PYTORCH TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train_pytorch_mlp(
    X_train   : np.ndarray,
    y_train   : np.ndarray,
    input_dim : int,
    device    : torch.device,
) -> tuple[ArousalMLP, dict]:
    """
    Full PyTorch training loop with:
      - Adam optimizer (lr=0.001, weight_decay=1e-4)
      - ReduceLROnPlateau scheduler (patience=10, factor=0.5)
      - Early stopping (patience=20)
      - 90/10 train/validation split within training set
      - Best checkpoint restored after training

    Returns:
        (trained_model, history_dict)

        history_dict keys:
            train_loss : list[float]  — MSE per epoch
            val_loss   : list[float]
            lr_history : list[float]
            best_epoch : int
    """
    print(f"\n{Fore.CYAN}  [Option B] PyTorch MLP Training{Style.RESET_ALL}")
    print(f"  Device     : {Fore.GREEN}{device}{Style.RESET_ALL}")
    print(f"  Input dim  : {input_dim}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Max epochs : {MAX_EPOCHS}")
    print(f"  Early stop : patience={EARLY_STOP_PATIENCE}")

    # ── Build dataset and split ───────────────────────────────────────────
    full_dataset = ArousalDataset(X_train, y_train, label_noise=0.05)
    n_val   = int(len(full_dataset) * VAL_SPLIT)
    n_train = len(full_dataset) - n_val

    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    print(f"  Train samples : {n_train}  |  Val samples : {n_val}")

    # ── Model, loss, optimizer, scheduler ────────────────────────────────
    model = ArousalMLP(input_dim=input_dim).to(device)
    print(f"\n  {model.architecture_summary()}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, verbose=False,
        min_lr=1e-6
    )
    early_stop = EarlyStopping(patience=EARLY_STOP_PATIENCE)

    history = {
        "train_loss": [],
        "val_loss"  : [],
        "lr_history": [],
        "best_epoch": 0,
    }

    print(f"\n  {'Epoch':<8} {'Train MSE':<14} {'Val MSE':<14} "
          f"{'LR':<12} {'Best':<6}")
    print(f"  {'─'*55}")

    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):

        # ── Training phase ────────────────────────────────────────────────
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss   = criterion(y_pred, y_batch)
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validation phase ──────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred  = model(X_batch)
                val_losses.append(criterion(y_pred, y_batch).item())

        train_mse = float(np.mean(train_losses))
        val_mse   = float(np.mean(val_losses))
        current_lr= float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_mse)
        history["val_loss"].append(val_mse)
        history["lr_history"].append(current_lr)

        # ── Scheduler step ────────────────────────────────────────────────
        scheduler.step(val_mse)

        # ── Early stopping check ──────────────────────────────────────────
        early_stop.step(val_mse, model, epoch)
        is_best = (epoch == early_stop.best_epoch)
        best_marker = f"{Fore.GREEN}★{Style.RESET_ALL}" if is_best else " "

        # ── Print progress every 10 epochs ────────────────────────────────
        if epoch % 10 == 0 or epoch == 1 or is_best:
            print(f"  {epoch:<8} {train_mse:<14.6f} {val_mse:<14.6f} "
                  f"{current_lr:<12.6f} {best_marker}")

        if early_stop.should_stop:
            print(f"\n  {Fore.YELLOW}[Early Stop]{Style.RESET_ALL} "
                  f"No improvement for {EARLY_STOP_PATIENCE} epochs. "
                  f"Stopped at epoch {epoch}.")
            break

    # ── Restore best weights ───────────────────────────────────────────────
    early_stop.restore_best(model)
    history["best_epoch"] = early_stop.best_epoch
    elapsed = time.time() - start_time

    print(f"\n  {Fore.GREEN}Training complete{Style.RESET_ALL}")
    print(f"  Best epoch    : {early_stop.best_epoch}")
    print(f"  Best val MSE  : {early_stop.best_loss:.6f}")
    print(f"  Best val RMSE : {np.sqrt(early_stop.best_loss):.4f}")
    print(f"  Training time : {elapsed:.1f}s "
          f"({elapsed/60:.1f} min)")

    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# OPTION A — SKLEARN MLPREGRESSOR
# ══════════════════════════════════════════════════════════════════════════════

def train_sklearn_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> MLPRegressor:
    """
    Fast baseline model using sklearn's MLPRegressor.
    Useful for quick benchmarking and as a CPU-only fallback.

    Architecture: (256, 128, 64)  — mirrors PyTorch model
    Uses adam solver with adaptive learning rate and early stopping.
    """
    print(f"\n{Fore.CYAN}  [Option A] sklearn MLPRegressor{Style.RESET_ALL}")
    print(f"  Architecture : (256, 128, 64)")
    print(f"  Solver       : adam")
    print(f"  Max iter     : 500  |  Early stop: val_fraction=0.1")

    model = MLPRegressor(
        hidden_layer_sizes  = (256, 128, 64),
        activation          = "relu",
        solver              = "adam",
        alpha               = 0.001,          # L2 regularization
        batch_size          = 64,
        learning_rate       = "adaptive",
        learning_rate_init  = 0.001,
        max_iter            = 500,
        early_stopping      = True,
        validation_fraction = 0.1,
        n_iter_no_change    = 20,
        random_state        = RANDOM_SEED,
        verbose             = False,
        tol                 = 1e-5,
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  {Fore.GREEN}Training complete{Style.RESET_ALL}")
    print(f"  Iterations ran    : {model.n_iter_}")
    print(f"  Best val loss     : {model.best_validation_score_:.6f}")
    print(f"  Training time     : {elapsed:.1f}s ({elapsed/60:.1f} min)")

    return model


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION HELPER (quick train-time check)
# ══════════════════════════════════════════════════════════════════════════════

def quick_evaluate(
    model,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device = None,
    label: str = "Set",
) -> dict:
    """
    Quick MSE/MAE/R² evaluation — used during training for sanity check.
    Full evaluation with plots is done in evaluate_model.py (Section 6).
    """
    if isinstance(model, ArousalMLP):
        model.eval()
        with torch.no_grad():
            X_t  = torch.tensor(X, dtype=torch.float32).to(device)
            pred = model.predict(X_t).cpu().numpy().flatten()
    else:
        pred = model.predict(X)

    pred = np.clip(pred, -1.0, 1.0)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    mae  = float(mean_absolute_error(y, pred))
    r2   = float(r2_score(y, pred))

    print(f"  {label:<10} | RMSE: {rmse:.4f}  MAE: {mae:.4f}  R²: {r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2, "predictions": pred}


# ══════════════════════════════════════════════════════════════════════════════
# LOSS CURVE PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_loss_curve(history: dict, model_type: str = "pytorch"):
    """
    Plots training vs validation MSE loss per epoch.
    Marks best epoch with a vertical dashed line.
    Saves: outputs/training_loss_curve.png
    """
    train_loss = history["train_loss"]
    val_loss   = history["val_loss"]
    best_epoch = history.get("best_epoch", np.argmin(val_loss) + 1)
    epochs     = range(1, len(train_loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("MLP Arousal Regressor — Training Curves",
                 color="#e6edf3", fontsize=14, fontweight="bold", y=1.01)

    # ── Left: Raw MSE loss ────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor("#161b22")
    ax1.plot(epochs, train_loss, color="#58a6ff", linewidth=1.8,
             label="Train MSE", alpha=0.9)
    ax1.plot(epochs, val_loss, color="#f85149", linewidth=1.8,
             label="Val MSE", alpha=0.9)
    ax1.axvline(best_epoch, color="#3fb950", linestyle="--",
                linewidth=1.5, label=f"Best epoch ({best_epoch})")
    ax1.scatter([best_epoch], [val_loss[best_epoch - 1]],
                color="#3fb950", zorder=5, s=80, marker="*")

    ax1.set_xlabel("Epoch", color="#8b949e", fontsize=11)
    ax1.set_ylabel("MSE Loss", color="#8b949e", fontsize=11)
    ax1.set_title("MSE Loss per Epoch",
                  color="#e6edf3", fontsize=12, fontweight="bold")
    ax1.tick_params(colors="#8b949e")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#e6edf3", fontsize=9)

    # ── Right: RMSE loss (sqrt of MSE — same unit as arousal score) ───────
    ax2 = axes[1]
    ax2.set_facecolor("#161b22")
    train_rmse = [np.sqrt(v) for v in train_loss]
    val_rmse   = [np.sqrt(v) for v in val_loss]

    ax2.plot(epochs, train_rmse, color="#58a6ff", linewidth=1.8,
             label="Train RMSE", alpha=0.9)
    ax2.plot(epochs, val_rmse, color="#f85149", linewidth=1.8,
             label="Val RMSE", alpha=0.9)
    ax2.axvline(best_epoch, color="#3fb950", linestyle="--",
                linewidth=1.5, label=f"Best epoch ({best_epoch})")
    ax2.axhline(0.20, color="#e3b341", linestyle=":",
                linewidth=1.2, alpha=0.7, label="Target RMSE < 0.20")

    ax2.fill_between(epochs, train_rmse, val_rmse,
                     alpha=0.07, color="#58a6ff",
                     label="Train–Val gap")

    ax2.set_xlabel("Epoch", color="#8b949e", fontsize=11)
    ax2.set_ylabel("RMSE (arousal units)", color="#8b949e", fontsize=11)
    ax2.set_title("RMSE per Epoch  [same scale as arousal ∈ [-1,+1]]",
                  color="#e6edf3", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="#8b949e")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#e6edf3", fontsize=9)

    plt.tight_layout(pad=2.0)
    out_path = OUTPUTS_DIR / "training_loss_curve.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    print(f"  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out_path}")


def plot_sklearn_loss(model: MLPRegressor):
    """Plots sklearn loss curve from model.loss_curve_ attribute."""
    loss_curve = model.loss_curve_
    val_scores = getattr(model, "validation_scores_", None)
    epochs     = range(1, len(loss_curve) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.plot(epochs, loss_curve, color="#58a6ff", linewidth=1.8,
            label="Train loss (MSE)", alpha=0.9)
    if val_scores is not None:
        # sklearn reports negative MSE as validation score
        val_loss = [-s for s in val_scores]
        ax.plot(epochs, val_loss, color="#f85149", linewidth=1.8,
                label="Val loss (MSE)", alpha=0.9)

    ax.set_xlabel("Iteration", color="#8b949e", fontsize=11)
    ax.set_ylabel("MSE Loss",  color="#8b949e", fontsize=11)
    ax.set_title("sklearn MLPRegressor — Training Loss",
                 color="#e6edf3", fontsize=12, fontweight="bold")
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#161b22", edgecolor="#30363d",
              labelcolor="#e6edf3", fontsize=9)

    plt.tight_layout()
    out_path = OUTPUTS_DIR / "training_loss_curve_sklearn.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    print(f"  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# SAVE PYTORCH CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════════

def save_pytorch_checkpoint(
    model     : ArousalMLP,
    history   : dict,
    input_dim : int,
    metrics   : dict,
):
    """
    Saves a complete checkpoint including:
      - Model state dict (weights)
      - Architecture config (for reconstruction at inference time)
      - Training history
      - Quick evaluation metrics

    Saves: models/mlp_regressor_best.pth
    """
    checkpoint = {
        "model_state_dict" : model.state_dict(),
        "input_dim"        : input_dim,
        "architecture"     : {
            "layers"    : [input_dim, 256, 128, 64, 1],
            "activation": "relu",
            "dropout"   : [0.3, 0.3, 0.2],
            "batch_norm": True,
        },
        "training_history" : history,
        "best_epoch"       : history["best_epoch"],
        "best_val_loss"    : min(history["val_loss"]),
        "metrics"          : metrics,
        "hyperparameters"  : {
            "batch_size"         : BATCH_SIZE,
            "max_epochs"         : MAX_EPOCHS,
            "learning_rate"      : LR,
            "weight_decay"       : WEIGHT_DECAY,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "val_split"          : VAL_SPLIT,
        },
    }

    pth_path = MODELS_DIR / "mlp_regressor_best.pth"
    torch.save(checkpoint, str(pth_path))

    # Also save just the state dict for lightweight loading
    state_path = MODELS_DIR / "mlp_state_only.pth"
    torch.save(model.state_dict(), str(state_path))

    print(f"  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {pth_path}")
    print(f"  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {state_path}")

    # Save model info JSON for dashboard API
    model_info = {
        "model_type"    : "ArousalMLP (PyTorch)",
        "input_dim"     : input_dim,
        "parameters"    : model.count_parameters(),
        "architecture"  : model.architecture_summary(),
        "best_epoch"    : history["best_epoch"],
        "best_val_rmse" : float(np.sqrt(min(history["val_loss"]))),
        "train_metrics" : metrics.get("train", {}),
        "test_metrics"  : metrics.get("test", {}),
    }
    info_path = MODELS_DIR / "model_info.json"
    with open(str(info_path), "w") as f:
        json.dump(model_info, f, indent=2)
    print(f"  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {info_path}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD PYTORCH MODEL — used by inference modules
# ══════════════════════════════════════════════════════════════════════════════

def load_pytorch_model(
    checkpoint_path: str | Path = None,
    device: torch.device = None,
) -> tuple[ArousalMLP, dict]:
    """
    Loads the best PyTorch checkpoint from models/mlp_regressor_best.pth.
    Reconstructs the model architecture from saved config.

    Used by:
        realtime_inference.py
        evaluate_model.py
        backend/main_api.py

    Returns:
        (model, checkpoint_dict)
    """
    if checkpoint_path is None:
        checkpoint_path = MODELS_DIR / "mlp_regressor_best.pth"

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Run model_training.py first."
        )

    checkpoint = torch.load(str(checkpoint_path),
                            map_location=device,
                            weights_only=False)
    input_dim = checkpoint["input_dim"]
    model     = ArousalMLP(input_dim=input_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Full Training Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main(train_model: str = "both"):
    """
    Args:
        train_model : "pytorch" | "sklearn" | "both"
    """
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  MODEL TRAINING PIPELINE")
    print(f"  Target: Continuous Arousal Regression â ∈ [-1.0, +1.0]")
    print(f"{'═'*60}{Style.RESET_ALL}")

    # ── Detect device ─────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  PyTorch device : {Fore.GREEN}{device}{Style.RESET_ALL}")
    if device.type == "cuda":
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")

    # ── Load engineered features ──────────────────────────────────────────
    eng_train = DATA_DIR / "features_train_engineered.npy"
    eng_test  = DATA_DIR / "features_test_engineered.npy"

    # Fall back to raw features if engineering hasn't been run yet
    if eng_train.exists():
        X_train = np.load(str(eng_train))
        X_test  = np.load(str(eng_test))
        print(f"  {Fore.GREEN}[INFO]{Style.RESET_ALL} Loading engineered features "
              f"(post-scaler/PCA)")
    else:
        X_train = np.load(str(DATA_DIR / "features_train.npy"))
        X_test  = np.load(str(DATA_DIR / "features_test.npy"))
        print(f"  {Fore.YELLOW}[WARN]{Style.RESET_ALL} Engineered features not found. "
              f"Using raw features. Run feature_engineering.py for best results.")

    y_train = np.load(str(DATA_DIR / "labels_train.npy"))
    y_test  = np.load(str(DATA_DIR / "labels_test.npy"))

    input_dim = X_train.shape[1]

    print(f"\n  Feature matrix:")
    print(f"    X_train : {X_train.shape}   y_train : {y_train.shape}")
    print(f"    X_test  : {X_test.shape}    y_test  : {y_test.shape}")
    print(f"    Input dim for model : {input_dim}")

    metrics = {}

    # ══════════════════════════════════════════════════════════════════════
    # OPTION B — PyTorch (preferred)
    # ══════════════════════════════════════════════════════════════════════
    if train_model in ("pytorch", "both"):
        print(f"\n{Fore.CYAN}{'─'*60}")
        print(f"  TRAINING: PyTorch ArousalMLP")
        print(f"{'─'*60}{Style.RESET_ALL}")

        pt_model, history = train_pytorch_mlp(
            X_train, y_train, input_dim, device
        )

        # Quick evaluation
        print(f"\n  Quick Evaluation:")
        train_metrics = quick_evaluate(
            pt_model, X_train, y_train, device, label="Train"
        )
        test_metrics = quick_evaluate(
            pt_model, X_test, y_test, device, label="Test"
        )

        # Overfitting check
        gap = train_metrics["r2"] - test_metrics["r2"]
        if gap > 0.15:
            print(f"\n  {Fore.YELLOW}[OVERFIT WARNING]{Style.RESET_ALL} "
                  f"Train R² - Test R² = {gap:.3f} > 0.15")
            print(f"  Suggestion: Increase dropout to 0.4 or "
                  f"weight_decay to 1e-3")
        else:
            print(f"\n  {Fore.GREEN}[OK]{Style.RESET_ALL} "
                  f"Generalisation gap = {gap:.3f} ≤ 0.15")

        metrics["train"] = {k: round(v, 4)
                             for k, v in train_metrics.items()
                             if k != "predictions"}
        metrics["test"]  = {k: round(v, 4)
                             for k, v in test_metrics.items()
                             if k != "predictions"}

        # Save checkpoint
        print(f"\n  Saving PyTorch checkpoint...")
        save_pytorch_checkpoint(pt_model, history, input_dim, metrics)

        # Plot loss curves
        plot_loss_curve(history, model_type="pytorch")

    # ══════════════════════════════════════════════════════════════════════
    # OPTION A — sklearn (baseline/backup)
    # ══════════════════════════════════════════════════════════════════════
    if train_model in ("sklearn", "both"):
        print(f"\n{Fore.CYAN}{'─'*60}")
        print(f"  TRAINING: sklearn MLPRegressor (baseline)")
        print(f"{'─'*60}{Style.RESET_ALL}")

        sk_model = train_sklearn_mlp(X_train, y_train)

        print(f"\n  Quick Evaluation:")
        quick_evaluate(sk_model, X_train, y_train, label="Train")
        quick_evaluate(sk_model, X_test,  y_test,  label="Test")

        # Save sklearn model
        sk_path = MODELS_DIR / "mlp_sklearn.pkl"
        joblib.dump(sk_model, str(sk_path))
        print(f"\n  {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {sk_path}")

        # Plot sklearn loss curve
        plot_sklearn_loss(sk_model)

    # ── Final Summary ──────────────────────────────────────────────────────
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'═'*60}{Style.RESET_ALL}")

    if "test" in metrics:
        rows = [
            ["RMSE", f"{metrics['test']['rmse']:.4f}",
             f"{Fore.GREEN}✓{Style.RESET_ALL}" if metrics['test']['rmse'] < 0.20
             else f"{Fore.YELLOW}△{Style.RESET_ALL}"],
            ["MAE",  f"{metrics['test']['mae']:.4f}", ""],
            ["R²",   f"{metrics['test']['r2']:.4f}",
             f"{Fore.GREEN}✓{Style.RESET_ALL}" if metrics['test']['r2'] > 0.65
             else f"{Fore.YELLOW}△{Style.RESET_ALL}"],
        ]
        print(tabulate(rows, headers=["Metric", "Test Value", "Status"],
                       tablefmt="rounded_outline"))

    print(f"\n  Saved artifacts:")
    print(f"    models/mlp_regressor_best.pth")
    print(f"    models/mlp_sklearn.pkl")
    print(f"    models/model_info.json")
    print(f"    outputs/training_loss_curve.png")
    print(f"\n{Fore.GREEN}[DONE]{Style.RESET_ALL} "
          f"Ready for Section 6 — evaluate_model.py\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train MLP arousal regression models"
    )
    parser.add_argument(
        "--model",
        choices=["pytorch", "sklearn", "both"],
        default="both",
        help="Which model(s) to train (default: both)"
    )
    args = parser.parse_args()
    main(train_model=args.model)