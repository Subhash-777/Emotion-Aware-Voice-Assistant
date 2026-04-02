"""
apply_fixes.py
==============
Run once to patch:
  1. feature_extraction.py  — disable augmented data
  2. model_training.py      — fix dropout, weight_decay, label noise

Run:  python apply_fixes.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def patch_file(filepath: Path, replacements: list[tuple[str, str]],
               label: str):
    text = filepath.read_text(encoding="utf-8")
    original = text
    for old, new in replacements:
        if old not in text:
            print(f"  [WARN] Pattern not found in {label}: {old[:60]!r}")
        text = text.replace(old, new)
    if text == original:
        print(f"  [SKIP] {label} — no changes made (already patched?)")
    else:
        filepath.write_text(text, encoding="utf-8")
        print(f"  [OK]   {label} patched and saved.")


# ════════════════════════════════════════════════════════════
# PATCH 1 — feature_extraction.py
# Disable augmented data so features_train.npy uses train.csv only
# ════════════════════════════════════════════════════════════
fe_path = ROOT / "feature_extraction.py"
patch_file(fe_path, [
    (
        "use_augmented = True,        # uses train_augmented.csv if available",
        "use_augmented = False,       # use clean train.csv only (no augmented)"
    ),
    # alternate form in case spacing differs
    (
        "use_augmented      = True,",
        "use_augmented      = False,",
    ),
], "feature_extraction.py")


# ════════════════════════════════════════════════════════════
# PATCH 2 — model_training.py
# ════════════════════════════════════════════════════════════
mt_path = ROOT / "model_training.py"

model_patches = [

    # ── Fix 1: Weight decay ────────────────────────────────
    (
        "WEIGHT_DECAY        = 1e-4",
        "WEIGHT_DECAY        = 1e-3   # 10× stronger L2 penalty"
    ),

    # ── Fix 2: Block 1 dropout 0.3 → 0.5 ─────────────────
    (
        """        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )""",
        """        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.5),        # increased from 0.3
        )"""
    ),

    # ── Fix 3: Block 2 dropout 0.3 → 0.4 ─────────────────
    (
        """        self.block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
        )""",
        """        self.block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.4),        # increased from 0.3
        )"""
    ),

    # ── Fix 4: Block 3 dropout 0.2 → 0.3 ─────────────────
    (
        """        self.block3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
        )""",
        """        self.block3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.3),        # increased from 0.2
        )"""
    ),

    # ── Fix 5: Add label noise to ArousalDataset ──────────
    (
        """class ArousalDataset(Dataset):
    \"\"\"
    Simple PyTorch Dataset wrapping numpy feature matrices.

    Args:
        X : np.ndarray, shape (N, D)
        y : np.ndarray, shape (N,)
    \"\"\"
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # (N,1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]""",

        """class ArousalDataset(Dataset):
    \"\"\"
    Simple PyTorch Dataset wrapping numpy feature matrices.

    Args:
        X          : np.ndarray, shape (N, D)
        y          : np.ndarray, shape (N,)
        label_noise: float — std of Gaussian noise added to labels (0 = off)
    \"\"\"
    def __init__(self, X: np.ndarray, y: np.ndarray,
                 label_noise: float = 0.0):
        self.X = torch.tensor(X, dtype=torch.float32)
        if label_noise > 0.0:
            y_noisy = y + np.random.normal(0, label_noise, size=y.shape)
            y_noisy = np.clip(y_noisy, -1.0, 1.0)
        else:
            y_noisy = y
        self.y = torch.tensor(y_noisy, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]"""
    ),

    # ── Fix 6: Use label noise when building dataset ───────
    (
        "    full_dataset = ArousalDataset(X_train, y_train)",
        "    full_dataset = ArousalDataset(X_train, y_train, label_noise=0.05)"
    ),

    # ── Fix 7: Fix matplotlib star marker ─────────────────
    (
        'color="#3fb950", zorder=5, s=60, marker="★")',
        'color="#3fb950", zorder=5, s=80, marker="*")'
    ),
]

patch_file(mt_path, model_patches, "model_training.py")


# ════════════════════════════════════════════════════════════
# VERIFY — print dropout values from patched file
# ════════════════════════════════════════════════════════════
print("\n  Verifying model_training.py dropout values:")
mt_text = mt_path.read_text(encoding="utf-8")
for line in mt_text.splitlines():
    if "Dropout" in line and "nn.Dropout" in line:
        print(f"    {line.strip()}")

print("\n  Verifying feature_extraction.py use_augmented:")
fe_text = fe_path.read_text(encoding="utf-8")
for line in fe_text.splitlines():
    if "use_augmented" in line and "main" not in line.lower():
        print(f"    {line.strip()}")

print("\n[DONE] All patches applied. Run sequence:")
print("  1. python feature_extraction.py")
print("  2. python feature_engineering.py")
print("  3. python model_training.py --model pytorch")