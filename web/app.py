#!/usr/bin/env python3
"""Веб-дашборд системы обнаружения аномалий.

Запуск:
    python web/app.py --data reports/detections.csv --port 5000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.data import FEATURES
from src.metrics import adjusted_point_metrics, event_metrics, predicted_episodes

app = Flask(__name__, template_folder="templates")
STATE: dict = {}

METRIC_LABELS = {
    "cpu_percent": "CPU, %",
    "memory_mb": "Память, МБ",
    "latency_p95_ms": "Latency p95, мс",
    "request_rate_rps": "Запросы, rps",
    "error_rate_pct": "Ошибки, %",
    "queue_size": "Очередь, шт.",
    "disk_io_mbs": "Диск I/O, МБ/с",
    "gc_pause_ms": "GC-паузы, мс",
    "thread_pool_busy_pct": "Занятость пула, %",
    "network_kb_s": "Сеть, КБ/с",
}


def load_data(path: str | Path) -> None:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    if "is_anomaly_pred" not in df.columns:
        df["is_anomaly_pred"] = 0
    summary: dict = {}
    summary_path = Path(path).parent / "summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
    STATE["df"] = df
    STATE["summary"] = summary
    STATE["metrics"] = [
        {"key": name, "label": METRIC_LABELS.get(name, name)} for name in FEATURES
    ]


def _metrics(df: pd.DataFrame) -> dict:
    window = int(STATE.get("summary", {}).get("window", 30))
    part = df
    if "split" in df.columns and (df["split"] == "test").any():
        part = df[df["split"] == "test"]
    part = part.dropna(subset=["score"])
    if part.empty:
        return {}
    adjusted = adjusted_point_metrics(part, window)
    events = event_metrics(part, window)
    return {
        **adjusted,
        "points": int(len(part)),
        "true_anomalies": int(part["is_anomaly"].sum()),
        "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
        "false_positives": adjusted.get("fp", 0),
        "detected_events": events["detected_events"],
        "total_events": events["total_events"],
        "false_alarm_episodes": events["false_alarm_episodes"],
    }


def _downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    step = max(1, len(df) // limit)
    base = df.iloc[::step]
    hot = df[(df["is_anomaly_pred"] == 1) | (df["is_anomaly"] == 1)]
    out = pd.concat([base, hot]).drop_duplicates(subset=["timestamp"])
    return out.sort_values("timestamp")


@app.get("/")
def index():
    return render_template("index.html", metrics=STATE.get("metrics", []))


@app.get("/api/summary")
def api_summary():
    df = STATE.get("df")
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    metrics = _metrics(df)
    summary = STATE.get("summary", {})
    return jsonify(
        {
            **metrics,
            "threshold": summary.get("threshold"),
            "threshold_method": summary.get("threshold_method"),
            "model_arch": summary.get("model_arch"),
            "window": summary.get("window"),
            "period": [
                df["timestamp"].min().isoformat(),
                df["timestamp"].max().isoformat(),
            ],
            "service": str(df["service"].iloc[0]) if "service" in df else "",
        }
    )


@app.get("/api/series")
def api_series():
    df = STATE.get("df")
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500

    metric = request.args.get("metric", "cpu_percent")
    if metric not in FEATURES:
        metric = "cpu_percent"
    range_key = request.args.get("range", "all")
    part = df
    if range_key in ("24h", "72h"):
        hours = 24 if range_key == "24h" else 72
        cutoff = df["timestamp"].max() - pd.Timedelta(hours=hours)
        part = df[df["timestamp"] >= cutoff]

    limit = min(max(int(request.args.get("limit", 1500)), 100), 5000)
    part = _downsample(part, limit)

    points = [
        {
            "t": row.timestamp.isoformat(),
            "v": None if pd.isna(getattr(row, metric)) else round(float(getattr(row, metric)), 3),
            "s": None if pd.isna(row.score) else float(row.score),
            "p": int(row.is_anomaly_pred),
            "y": int(row.is_anomaly),
        }
        for row in part.itertuples(index=False)
    ]
    return jsonify(
        {
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "range": range_key,
            "points": points,
            "threshold": STATE.get("summary", {}).get("threshold"),
        }
    )


@app.get("/api/anomalies")
def api_anomalies():
    df = STATE.get("df")
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500

    episodes = predicted_episodes(df, gap_minutes=5, min_points=3)
    events: list[dict] = []
    for episode in episodes:
        window = df[(df["timestamp"] >= episode["start"]) & (df["timestamp"] <= episode["end"])]
        true_types = window.loc[window["is_anomaly"] == 1, "anomaly_type"]
        type_str = str(true_types.mode().iloc[0]) if len(true_types) else ""
        events.append(
            {
                "start": episode["start"].isoformat(),
                "end": episode["end"].isoformat(),
                "duration_min": round(
                    (episode["end"] - episode["start"]).total_seconds() / 60.0, 1
                ),
                "max_score": round(float(episode["max_score"]), 6),
                "points": int(episode["points"]),
                "true_type": type_str,
            }
        )
    events.sort(key=lambda item: item["max_score"], reverse=True)
    return jsonify({"events": events[:100], "total": len(events)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Веб-дашборд аномалий")
    parser.add_argument("--data", default="reports/detections.csv")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    load_data(args.data)
    print(f"Дашборд: http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
