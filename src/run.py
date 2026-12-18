"""Project 2 (Kavyashree_C_D): Kannada handwritten digit recognition + maze RL.

Single entry point: `python src/run.py` (or `python src/run.py --demo` for canvas).
Strict rules enforced:
- Stratified train/val split from Kannada-MNIST train; test and Dig-MNIST evaluated once at end.
- Scaler and PCA fit strictly on training split only (zero leakage).
- GPU (RTX 4060 CUDA) used for PyTorch ANN, PCA+ANN, and SmallCNN.
- 100-minute hard timer, 15-trial Optuna early stopping, checkpoints + run log.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

from demo import SmallCNN, launch_demo
from rl_maze import run_rl_experiment


optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
MAX_TRAIN_SECONDS = 100 * 60
PATIENCE_TRIALS = 15


class OptunaEarlyStopper:
    """Stop Optuna study after `patience` consecutive trials with no improvement."""

    def __init__(self, patience: int = PATIENCE_TRIALS, deadline: float | None = None) -> None:
        self.patience = patience
        self.deadline = deadline
        self.best_value: float | None = None
        self.no_improve = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            study.stop()
            return
        if trial.value is None:
            return
        if self.best_value is None or trial.value > self.best_value + 1e-6:
            self.best_value = trial.value
            self.no_improve = 0
        else:
            self.no_improve += 1
        if self.no_improve >= self.patience:
            study.stop()


class MLPClassifierNet(nn.Module):
    """Simple PyTorch MLP for raw 784-d or PCA-reduced Kannada digits."""

    def __init__(self, in_dim: int, hidden1: int, hidden2: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def log_event(log_path: Path, event: dict) -> None:
    event["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def check_gpu() -> str:
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception as exc:
        smi = f"nvidia-smi unavailable ({exc})"
    return f"{smi} | torch.cuda.is_available={torch.cuda.is_available()}"


def ensure_dataset(data_dir: Path) -> None:
    """Ensure Kannada-MNIST and Dig-MNIST .npz files exist in data_dir."""
    needed = [
        "X_kannada_MNIST_train.npz",
        "y_kannada_MNIST_train.npz",
        "X_kannada_MNIST_test.npz",
        "y_kannada_MNIST_test.npz",
        "X_dig_MNIST.npz",
        "y_dig_MNIST.npz",
    ]
    if all((data_dir / f).exists() for f in needed):
        return
    import kagglehub
    root = Path(kagglehub.dataset_download("higgstachyon/kannada-mnist"))
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in needed:
        matches = list(root.rglob(fname))
        if not matches:
            raise FileNotFoundError(f"Could not locate {fname} inside downloaded {root}")
        (data_dir / fname).write_bytes(matches[0].read_bytes())


def _load_npz(path: Path) -> np.ndarray:
    with np.load(path) as d:
        return d[d.files[0]]


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    lr: float,
    weight_decay: float,
    batch_size: int = 256,
    max_epochs: int = 30,
    patience: int = 5,
) -> tuple[nn.Module, float]:
    """Train PyTorch classifier with early stopping on validation accuracy."""
    torch.manual_seed(SEED)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(X_train) > batch_size)

    X_val_t = torch.from_numpy(X_val).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for start in range(0, len(X_val_t), 1024):
                logits = model(X_val_t[start:start + 1024])
                preds.append(logits.argmax(dim=1).cpu().numpy())
            val_preds = np.concatenate(preds)
        val_acc = float(accuracy_score(y_val, val_preds))

        if val_acc > best_acc + 1e-4:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, best_acc


def predict_torch(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), 1024):
            xb = torch.from_numpy(X[start:start + 1024]).to(device)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kavyashree_C_D: Kannada-MNIST + Maze RL")
    parser.add_argument("--demo", action="store_true", help="Launch Tkinter digit drawing demo")
    parser.add_argument("--no-resume", action="store_true", help="Ignore checkpoint and retrain")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    if args.demo:
        launch_demo(root_dir)
        return

    t0 = time.monotonic()
    deadline = t0 + MAX_TRAIN_SECONDS

    data_dir = root_dir / "data"
    models_dir = root_dir / "models"
    results_dir = root_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_log.jsonl"
    ckpt_path = results_dir / "checkpoint.json"

    if args.no_resume and ckpt_path.exists():
        ckpt_path.unlink()

    gpu_info = check_gpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU check: {gpu_info} | using device={device}")
    log_event(log_path, {"stage": "startup", "gpu": gpu_info, "device": str(device), "budget_minutes": 100})

    ensure_dataset(data_dir)
    X_full = (_load_npz(data_dir / "X_kannada_MNIST_train.npz").astype(np.float32) / 255.0)
    y_full = _load_npz(data_dir / "y_kannada_MNIST_train.npz").astype(np.int64)
    X_test = (_load_npz(data_dir / "X_kannada_MNIST_test.npz").astype(np.float32) / 255.0)
    y_test = _load_npz(data_dir / "y_kannada_MNIST_test.npz").astype(np.int64)
    X_dig = (_load_npz(data_dir / "X_dig_MNIST.npz").astype(np.float32) / 255.0)
    y_dig = _load_npz(data_dir / "y_dig_MNIST.npz").astype(np.int64)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=10000, random_state=SEED)
    train_idx, val_idx = next(splitter.split(X_full, y_full))

    X_tr_img, y_tr = X_full[train_idx], y_full[train_idx]
    X_va_img, y_va = X_full[val_idx], y_full[val_idx]

    X_tr_flat = X_tr_img.reshape(len(X_tr_img), -1)
    X_va_flat = X_va_img.reshape(len(X_va_img), -1)
    X_te_flat = X_test.reshape(len(X_test), -1)
    X_dg_flat = X_dig.reshape(len(X_dig), -1)

    data_info = {
        "train_rows": int(len(X_tr_img)),
        "val_rows": int(len(X_va_img)),
        "kannada_test_rows": int(len(X_test)),
        "dig_mnist_rows": int(len(X_dig)),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_tr, return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "dig_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_dig, return_counts=True))},
    }
    print("Dataset check:", json.dumps(data_info, indent=2))
    log_event(log_path, {"stage": "data_check", **data_info})

    # Fit full-rank PCA strictly on training images once; slicing [:k] gives exact k-component PCA
    pca_full = PCA(n_components=150, svd_solver="full", random_state=SEED)
    X_tr_pca_all = pca_full.fit_transform(X_tr_flat).astype(np.float32)
    X_va_pca_all = pca_full.transform(X_va_flat).astype(np.float32)
    X_te_pca_all = pca_full.transform(X_te_flat).astype(np.float32)
    X_dg_pca_all = pca_full.transform(X_dg_flat).astype(np.float32)
    joblib.dump(pca_full, models_dir / "pca_150.joblib")

    checkpoint = {}
    if ckpt_path.exists() and not args.no_resume:
        checkpoint = json.loads(ckpt_path.read_text())

    # Subsample 25,000 train rows ONLY during KNN Optuna validation search if needed? No, 50k is fast enough (~2s/trial).
    test_predictions: dict[str, np.ndarray] = {}
    dig_predictions: dict[str, np.ndarray] = {}
    val_accs: dict[str, float] = {}

    def _run_knn_family(model_name: str, weighted: bool, use_pca: bool) -> None:
        save_path = models_dir / f"{model_name}.joblib"
        if model_name in checkpoint.get("completed", {}) and save_path.exists():
            print(f"[Resume] Loading cached {model_name}")
            saved = joblib.load(save_path)
            model = saved["model"]
            k_pca = saved.get("k_pca")
            val_accs[model_name] = checkpoint["completed"][model_name]["val_acc"]
            X_te_in = X_te_pca_all[:, :k_pca] if use_pca else X_te_flat
            X_dg_in = X_dg_pca_all[:, :k_pca] if use_pca else X_dg_flat
            test_predictions[model_name] = model.predict(X_te_in)
            dig_predictions[model_name] = model.predict(X_dg_in)
            return

        if time.monotonic() >= deadline:
            return

        t_m = time.monotonic()
        weights = "distance" if weighted else "uniform"

        def objective(trial: optuna.Trial) -> float:
            n_nb = trial.suggest_int("n_neighbors", 1, 13, step=2)
            metric = trial.suggest_categorical("metric", ["euclidean", "manhattan"])
            if use_pca:
                k_pca = trial.suggest_categorical("k_pca", [20, 30, 50, 75, 100, 150])
                X_tr_in, X_va_in = X_tr_pca_all[:, :k_pca], X_va_pca_all[:, :k_pca]
            else:
                X_tr_in, X_va_in = X_tr_flat, X_va_flat
            clf = KNeighborsClassifier(n_neighbors=n_nb, weights=weights, metric=metric, n_jobs=-1)
            clf.fit(X_tr_in, y_tr)
            return float(accuracy_score(y_va, clf.predict(X_va_in)))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=20, callbacks=[OptunaEarlyStopper(PATIENCE_TRIALS, deadline)])
        if not [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]:
            raise RuntimeError(f"No completed trials for {model_name}")
        bp = study.best_params
        k_pca = bp.get("k_pca")
        X_tr_in = X_tr_pca_all[:, :k_pca] if use_pca else X_tr_flat
        X_te_in = X_te_pca_all[:, :k_pca] if use_pca else X_te_flat
        X_dg_in = X_dg_pca_all[:, :k_pca] if use_pca else X_dg_flat
        best_clf = KNeighborsClassifier(
            n_neighbors=bp["n_neighbors"], weights=weights, metric=bp["metric"], n_jobs=-1
        )
        best_clf.fit(X_tr_in, y_tr)
        joblib.dump({"model": best_clf, "k_pca": k_pca}, save_path)

        val_acc = float(study.best_value)
        val_accs[model_name] = val_acc
        test_predictions[model_name] = best_clf.predict(X_te_in)
        dig_predictions[model_name] = best_clf.predict(X_dg_in)

        elapsed = round(time.monotonic() - t_m, 2)
        checkpoint.setdefault("completed", {})[model_name] = {
            "val_acc": round(val_acc, 4), "elapsed_sec": elapsed, "best_params": bp, "n_trials": len(study.trials)
        }
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": model_name, "val_acc": val_acc, "elapsed_sec": elapsed, "best_params": bp})
        print(f"{model_name:14s} | Val Acc: {val_acc:.4f} | trials: {len(study.trials)} | {elapsed}s")

    _run_knn_family("KNN", weighted=False, use_pca=False)
    _run_knn_family("Weighted_KNN", weighted=True, use_pca=False)
    _run_knn_family("PCA_KNN", weighted=True, use_pca=True)

    # PyTorch ANN and PCA_ANN
    def _run_ann_family(model_name: str, use_pca: bool) -> None:
        save_path = models_dir / f"{model_name}.pt"
        if model_name in checkpoint.get("completed", {}) and save_path.exists():
            print(f"[Resume] Loading cached {model_name}")
            ckpt = torch.load(save_path, map_location=device, weights_only=True)
            bp = ckpt["best_params"]
            k_pca = bp.get("k_pca")
            in_dim = k_pca if use_pca else 784
            net = MLPClassifierNet(in_dim, bp["h1"], bp["h2"], bp["dropout"]).to(device)
            net.load_state_dict(ckpt["state_dict"])
            val_accs[model_name] = checkpoint["completed"][model_name]["val_acc"]
            test_predictions[model_name] = predict_torch(net, X_te_pca_all[:, :k_pca] if use_pca else X_te_flat, device)
            dig_predictions[model_name] = predict_torch(net, X_dg_pca_all[:, :k_pca] if use_pca else X_dg_flat, device)
            return

        if time.monotonic() >= deadline:
            return

        t_m = time.monotonic()

        def objective(trial: optuna.Trial) -> float:
            k_pca = trial.suggest_categorical("k_pca", [30, 50, 75, 100, 150]) if use_pca else None
            h1 = trial.suggest_categorical("h1", [128, 256, 512])
            h2 = trial.suggest_categorical("h2", [64, 128, 256])
            dropout = trial.suggest_float("dropout", 0.1, 0.45)
            lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
            wd = trial.suggest_float("wd", 1e-5, 1e-3, log=True)
            X_tr_in = X_tr_pca_all[:, :k_pca] if use_pca else X_tr_flat
            X_va_in = X_va_pca_all[:, :k_pca] if use_pca else X_va_flat
            net = MLPClassifierNet(X_tr_in.shape[1], h1, h2, dropout).to(device)
            _, val_acc = train_torch_model(net, X_tr_in, y_tr, X_va_in, y_va, device, lr=lr, weight_decay=wd, max_epochs=25, patience=4)
            return val_acc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=25, callbacks=[OptunaEarlyStopper(PATIENCE_TRIALS, deadline)])
        if not [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]:
            raise RuntimeError(f"No completed trials for {model_name}")
        bp = study.best_params
        k_pca = bp.get("k_pca")
        X_tr_in = X_tr_pca_all[:, :k_pca] if use_pca else X_tr_flat
        X_va_in = X_va_pca_all[:, :k_pca] if use_pca else X_va_flat
        net = MLPClassifierNet(X_tr_in.shape[1], bp["h1"], bp["h2"], bp["dropout"]).to(device)
        net, best_val_acc = train_torch_model(
            net, X_tr_in, y_tr, X_va_in, y_va, device, lr=bp["lr"], weight_decay=bp["wd"], max_epochs=35, patience=6
        )
        torch.save({"state_dict": net.state_dict(), "best_params": bp}, save_path)

        val_accs[model_name] = best_val_acc
        test_predictions[model_name] = predict_torch(net, X_te_pca_all[:, :k_pca] if use_pca else X_te_flat, device)
        dig_predictions[model_name] = predict_torch(net, X_dg_pca_all[:, :k_pca] if use_pca else X_dg_flat, device)

        elapsed = round(time.monotonic() - t_m, 2)
        checkpoint.setdefault("completed", {})[model_name] = {
            "val_acc": round(best_val_acc, 4), "elapsed_sec": elapsed, "best_params": bp, "n_trials": len(study.trials)
        }
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": model_name, "val_acc": best_val_acc, "elapsed_sec": elapsed, "best_params": bp})
        print(f"{model_name:14s} | Val Acc: {best_val_acc:.4f} | trials: {len(study.trials)} | {elapsed}s")

    _run_ann_family("ANN", use_pca=False)
    _run_ann_family("PCA_ANN", use_pca=True)

    # Small CNN (PyTorch CUDA) - saves to models/cnn_model.pt for demo.py
    cnn_name = "Small_CNN"
    cnn_path = models_dir / "cnn_model.pt"
    X_tr_4d = X_tr_img[:, None, :, :]
    X_va_4d = X_va_img[:, None, :, :]
    X_te_4d = X_test[:, None, :, :]
    X_dg_4d = X_dig[:, None, :, :]

    if cnn_name in checkpoint.get("completed", {}) and cnn_path.exists():
        print(f"[Resume] Loading cached {cnn_name}")
        ckpt = torch.load(cnn_path, map_location=device, weights_only=True)
        cnn = SmallCNN(num_classes=10).to(device)
        cnn.load_state_dict(ckpt["state_dict"])
        val_accs[cnn_name] = checkpoint["completed"][cnn_name]["val_acc"]
        test_predictions[cnn_name] = predict_torch(cnn, X_te_4d, device)
        dig_predictions[cnn_name] = predict_torch(cnn, X_dg_4d, device)
    elif time.monotonic() < deadline:
        t_m = time.monotonic()

        def cnn_obj(trial: optuna.Trial) -> float:
            lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
            wd = trial.suggest_float("wd", 1e-5, 1e-3, log=True)
            bs = trial.suggest_categorical("batch_size", [128, 256])
            net = SmallCNN(num_classes=10).to(device)
            _, val_acc = train_torch_model(net, X_tr_4d, y_tr, X_va_4d, y_va, device, lr=lr, weight_decay=wd, batch_size=bs, max_epochs=20, patience=4)
            return val_acc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(cnn_obj, n_trials=20, callbacks=[OptunaEarlyStopper(PATIENCE_TRIALS, deadline)])
        if not [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]:
            raise RuntimeError(f"No completed trials for {cnn_name}")
        bp = study.best_params
        cnn = SmallCNN(num_classes=10).to(device)
        cnn, best_val_acc = train_torch_model(
            cnn, X_tr_4d, y_tr, X_va_4d, y_va, device, lr=bp["lr"], weight_decay=bp["wd"], batch_size=bp["batch_size"], max_epochs=30, patience=6
        )
        torch.save({"state_dict": cnn.state_dict(), "best_params": bp}, cnn_path)
        val_accs[cnn_name] = best_val_acc
        test_predictions[cnn_name] = predict_torch(cnn, X_te_4d, device)
        dig_predictions[cnn_name] = predict_torch(cnn, X_dg_4d, device)

        elapsed = round(time.monotonic() - t_m, 2)
        checkpoint.setdefault("completed", {})[cnn_name] = {
            "val_acc": round(best_val_acc, 4), "elapsed_sec": elapsed, "best_params": bp, "n_trials": len(study.trials)
        }
        ckpt_path.write_text(json.dumps(checkpoint, indent=2))
        log_event(log_path, {"stage": "train", "model": cnn_name, "val_acc": best_val_acc, "elapsed_sec": elapsed, "best_params": bp})
        print(f"{cnn_name:14s} | Val Acc: {best_val_acc:.4f} | trials: {len(study.trials)} | {elapsed}s")

    # Evaluate once on Kannada-MNIST test and Dig-MNIST
    rows = []
    for name in test_predictions:
        tp, dp = test_predictions[name], dig_predictions[name]
        rows.append({
            "Model": name,
            "Val_Acc": round(val_accs[name], 4),
            "KannadaTest_Acc": round(float(accuracy_score(y_test, tp)), 4),
            "KannadaTest_MacroF1": round(float(f1_score(y_test, tp, average="macro")), 4),
            "DigMNIST_Acc": round(float(accuracy_score(y_dig, dp)), 4),
            "DigMNIST_MacroF1": round(float(f1_score(y_dig, dp, average="macro")), 4),
        })

    if not rows:
        raise RuntimeError("No models completed before deadline.")
    metrics_df = pd.DataFrame(rows).sort_values("KannadaTest_Acc", ascending=False)
    metrics_df.to_csv(results_dir / "metrics_table.csv", index=False)
    print("\n=== Final Test Results (Kannada-MNIST + Dig-MNIST, Evaluated Once) ===")
    print(metrics_df.to_string(index=False))

    # Plot 1: Accuracy comparison (Kannada-MNIST vs Dig-MNIST)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    melted = metrics_df.melt(id_vars="Model", value_vars=["KannadaTest_Acc", "DigMNIST_Acc"])
    sns.barplot(data=melted, x="Model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0, 1.02)
    ax.set_title("Kannada Digit Recognition: Kannada-MNIST Test vs Dig-MNIST")
    ax.set_ylabel("Accuracy")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: PCA cumulative explained variance
    fig, ax = plt.subplots(figsize=(7, 4))
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    ax.plot(np.arange(1, len(cum_var) + 1), cum_var * 100.0, linewidth=2)
    ax.set_title("PCA Cumulative Explained Variance (Fit on Training Split Only)")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(results_dir / "pca_variance.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion matrices for best model (Kannada-MNIST Test & Dig-MNIST)
    best_name = str(metrics_df.iloc[0]["Model"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, (title, y_true, y_pred) in zip(
        axes,
        [
            (f"{best_name} — Kannada-MNIST Test", y_test, test_predictions[best_name]),
            (f"{best_name} — Dig-MNIST", y_dig, dig_predictions[best_name]),
        ],
    ):
        cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
        ax.set_title(title)
        ax.set_xlabel("Predicted Digit")
        ax.set_ylabel("True Digit")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # RL Maze simulation
    rl_summary = run_rl_experiment(results_dir)
    total_sec = round(time.monotonic() - t0, 2)
    (results_dir / "run_summary.json").write_text(json.dumps({
        "data_info": data_info,
        "best_model": best_name,
        "rl": rl_summary,
        "total_runtime_seconds": total_sec,
    }, indent=2))
    log_event(log_path, {"stage": "complete", "total_runtime_seconds": total_sec})
    print(f"\nCompleted Project 2 in {total_sec}s. Run `python src/run.py --demo` for drawing window.")


if __name__ == "__main__":
    main()
