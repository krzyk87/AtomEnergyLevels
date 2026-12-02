import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


TARGET_COLUMN = "Level_cm-1"
ALL_SHELLS = ["n_valence", "l_valence"]
FEATURE_COLUMNS = ["J"] + ALL_SHELLS

@dataclass
class TrainConfig:
    test_size: float = 0.15 # 0.1
    val_size: float = 0.17  # 0.3
    lr: float = 0.0001
    batch_size: int = 16
    epochs: int = 25000
    patience: int = 500
    min_delta: float = 0.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

CFG = TrainConfig()

DATA_PATH = Path("./data/K_I_inaczej.csv")
ARTIFACTS_DIR = Path("./artifacts_torch")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "moj_model.pt"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

df = pd.read_csv(DATA_PATH)

print("Podgląd danych:")
print(df.head())
print(f"\nKształt: {df.shape}")

missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
if missing:
    raise ValueError(f"Brak kolumn w CSV: {missing}. Dostępne: {list(df.columns)}")

X = df[FEATURE_COLUMNS].values.astype(np.float32)
y = df[TARGET_COLUMN].values.astype(np.float32)


X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=CFG.test_size, random_state=SEED
)


X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=CFG.val_size, random_state=SEED
)

print(f"\nPodział danych  (n={len(y)} łącznie):")
for subset_name, y_subset in [("train", y_train), ("val", y_val), ("test", y_test)]:
    vals = np.sort(y_subset)
    print(f"  {subset_name:5s} ({len(vals):3d} próbek): "
          f"min={vals[0]:.2f}  max={vals[-1]:.2f}  mean={vals.mean():.2f}")
    print("    " + "  ".join(f"{v:.2f}" for v in vals))

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

print("Train mean:", X_train.mean())
print("Train std:", X_train.std())


train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1))
test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1))

train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False)


class MLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

device = torch.device(CFG.device)
model = MLP(in_features=X_train.shape[1]).to(device)

criterion = torch.nn.SmoothL1Loss(beta=20.0)
optimizer = torch.optim.Adam(model.parameters(), lr=CFG.lr, weight_decay=1e-4)


class EarlyStopping:
    def __init__(self, patience=50, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.bad_epochs = 0
        self.best_state = None

    def step(self, val_loss, model: nn.Module) -> bool:

        if self.best is None or val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.bad_epochs = 0

            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        else:
            self.bad_epochs += 1
            return self.bad_epochs >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

early = EarlyStopping(patience=CFG.patience, min_delta=CFG.min_delta)


history = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}

def run_epoch(loader, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_abs = 0.0
    n = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            preds = model(xb)
            loss = criterion(preds, yb)

            if train:
                loss.backward()
                optimizer.step()

        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_abs += torch.abs(preds - yb).sum().item()
        n += bs

    mean_loss = total_loss / n
    mean_mae = total_abs / n
    return mean_loss, mean_mae

for epoch in range(1, CFG.epochs + 1):
    train_loss, train_mae = run_epoch(train_loader, train=True)
    val_loss, val_mae = run_epoch(val_loader, train=False)

    history["loss"].append(train_loss)
    history["mae"].append(train_mae)
    history["val_loss"].append(val_loss)
    history["val_mae"].append(val_mae)

    if epoch % 50 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:5d} | "
            f"loss {train_loss:.6f} mae {train_mae:.6f} | "
            f"val_loss {val_loss:.6f} val_mae {val_mae:.6f}"
        )

    if early.step(val_loss, model):
        print(f"Early stopping at epoch {epoch}. Best val_loss={early.best:.6f}")
        break

early.restore_best(model)


test_loss, test_mae = run_epoch(test_loader, train=False)
print("\nWyniki na zbiorze testowym:")
print(f"  loss (mse): {test_loss:.4f}")
print(f"  mae:        {test_mae:.4f}")


model.eval()
with torch.no_grad():
    sample_x = torch.from_numpy(X_test[:5]).to(device)
    sample_preds = model(sample_x).cpu().numpy().flatten()

print("\nPrzykładowe predykcje:")
for i, pred in enumerate(sample_preds):
    print(f"  Próbka {i}: predykcja = {pred:.4f}, rzeczywista = {y_test[i]}")


plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history["loss"], label="trening")
plt.plot(history["val_loss"], label="walidacja")
plt.title("Loss (MSE)")
plt.xlabel("Epoka")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history["mae"], label="trening")
plt.plot(history["val_mae"], label="walidacja")
plt.title("MAE")
plt.xlabel("Epoka")
plt.legend()

plt.tight_layout()
plt.show()


with torch.no_grad():
    preds_all = model(torch.from_numpy(X_test).to(device)).cpu().numpy().flatten()

plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds_all, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", label="ideał")
plt.xlabel("Rzeczywista energia (cm⁻¹)")
plt.ylabel("Predykcja (cm⁻¹)")
plt.title("Predykcja vs Rzeczywistość")
plt.legend()
plt.tight_layout()
plt.show()

errors = np.abs(preds_all - y_test)
idx = np.argsort(errors)[::-1][:5]
print("\nNajwiększe błędy:")
for i in idx:
    print(
        f"  Rzeczywista: {y_test[i]:.2f}  "
        f"Predykcja: {preds_all[i]:.2f}  "
        f"Błąd: {errors[i]:.2f} cm⁻¹"
    )


torch.save(
    {
        "model_state_dict": model.state_dict(),
        "in_features": X_train.shape[1],
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "seed": SEED,
    },
    MODEL_PATH
)
print(f"\nModel zapisany: {MODEL_PATH}")

with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
print(f"Scaler zapisany: {SCALER_PATH}")

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(
        {"feature_columns": FEATURE_COLUMNS, "target_column": TARGET_COLUMN},
        f,
        ensure_ascii=False,
        indent=2,
    )
print(f"Metadata zapisane: {METADATA_PATH}")