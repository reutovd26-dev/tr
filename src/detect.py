"""Обнаружение аномалий: загрузка модели, расчёт ошибок реконструкции, порог."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import Config
from .data import ALL_FEATURES, FEATURES, TIME_FEATURES, WindowScaler, build_windows, split_time
from .model import build_model


def load_model_bundle(path: str | Path) -> dict:
    """Загружает чекпоинт и восстанавливает модель и скейлер."""
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(
        arch=bundle["arch"],
        n_features=len(bundle["features"]),
        window=int(bundle["window"]),
        latent_dim=int(bundle["latent_dim"]),
        hidden_dims=tuple(bundle["hidden_dims"]),
        dropout=float(bundle["dropout"]),
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    bundle["model"] = model
    bundle["scaler"] = WindowScaler.from_dict(bundle["scaler"])
    return bundle


def compute_scores(
    df: pd.DataFrame,
    bundle: dict,
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """Ошибка реконструкции для каждой точки ряда (окно заканчивается в точке)."""
    model = bundle["model"]
    window = int(bundle["window"])
    scaler = bundle["scaler"]
    flatten = bundle["arch"] == "mlp"

    values = df[ALL_FEATURES].to_numpy(dtype=np.float64)
    scores = np.full(len(df), np.nan)

    if len(values) < window:
        return scores

    X = build_windows(values, window)
    X = scaler.transform(X).astype(np.float32)
    if flatten:
        X = X.reshape(len(X), -1)

    model = model.to(device)
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start : start + batch_size]).to(device)
            recon = model(batch)
            dims = tuple(range(1, batch.ndim))
            mse = ((recon - batch) ** 2).mean(dim=dims)
            errors.append(mse.cpu().numpy())

    scores[window - 1 :] = np.concatenate(errors)
    return scores


def select_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    mode: str = "auto",
    quantile: float = 0.995,
) -> tuple[float, str]:
    """Подбирает порог: по F1 на валидации (auto) или по квантилю."""
    mask = np.isfinite(scores)
    s = scores[mask]
    y = labels[mask]

    if len(s) == 0:
        return 0.0, "empty"

    if mode == "quantile" or y.sum() == 0:
        return float(np.quantile(s, quantile)), "quantile"

    candidates = np.unique(np.quantile(s, np.linspace(0.50, 0.9999, 600)))
    best_f1, best_t = -1.0, float(candidates[-1])
    for threshold in candidates:
        pred = s >= threshold
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(threshold)
    return best_t, "auto"


def run_detection(
    cfg: Config,
    df: pd.DataFrame,
    bundle: dict,
    threshold_mode: str | None = None,
    threshold_value: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Считает оценки, подбирает порог на val и применяет его ко всему ряду."""
    cfg.ensure_dirs()
    df = split_time(df, cfg.train_frac, cfg.val_frac).copy()
    df["score"] = compute_scores(df, bundle)

    mode = threshold_mode or cfg.threshold_mode
    val = df[df["split"] == "val"]
    labels_all = df["is_anomaly"].to_numpy(dtype=np.int64)

    if threshold_value is not None:
        threshold, method = float(threshold_value), "manual"
    else:
        threshold, method = select_threshold(
            val["score"].to_numpy(dtype=np.float64),
            val["is_anomaly"].to_numpy(dtype=np.int64),
            mode=mode,
            quantile=cfg.threshold_quantile,
        )

    df["is_anomaly_pred"] = (
        np.isfinite(df["score"]) & (df["score"] >= threshold)
    ).astype(int)
    df["threshold"] = threshold

    test = df[df["split"] == "test"]
    summary = {
        "threshold": float(threshold),
        "threshold_method": method,
        "model_arch": bundle["arch"],
        "window": int(bundle["window"]),
        "latent_dim": int(bundle["latent_dim"]),
        "total_points": int(len(df)),
        "anomalies_true": int(df["is_anomaly"].sum()),
        "anomalies_predicted": int(df["is_anomaly_pred"].sum()),
        "test_points": int(len(test)),
        "test_true": int(test["is_anomaly"].sum()),
        "test_predicted": int(test["is_anomaly_pred"].sum()),
        "splits": {
            "train": [df["timestamp"].min().isoformat(), None],
            "val": [None, None],
            "test": [None, df["timestamp"].max().isoformat()],
        },
    }
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        if len(part):
            summary["splits"][name] = [
                part["timestamp"].min().isoformat(),
                part["timestamp"].max().isoformat(),
            ]
    return df, summary


def save_results(df: pd.DataFrame, summary: dict, out_csv: Path, out_json: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "timestamp",
        "service",
        *FEATURES,
        *TIME_FEATURES,
        "score",
        "is_anomaly",
        "is_anomaly_pred",
        "threshold",
        "split",
        "anomaly_type",
    ]
    df[columns].to_csv(out_csv, index=False)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
