#!/usr/bin/env python3
"""Оценка качества обнаружения аномалий и построение отчёта."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка качества обнаружения")
    parser.add_argument(
        "--detections", default="reports/detections.csv", help="CSV с результатами"
    )
    parser.add_argument("--out", default="reports", help="папка отчётов")
    args = parser.parse_args()

    evaluate(args.detections, Path(args.out))


if __name__ == "__main__":
    main()
