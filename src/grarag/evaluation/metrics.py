"""评估指标。"""

from __future__ import annotations

import numpy as np


def calculate_mae(predicted: dict[str, float], expected: dict[str, float]) -> float:
    """计算平均绝对误差。"""
    values = [abs(float(predicted[herb]) - float(expected[herb])) for herb in expected]
    return float(np.mean(values)) if values else 0.0


def calculate_rationality_score(
    predicted: dict[str, float],
    constraints: dict[str, dict[str, float | list[float]] | None],
) -> float:
    """计算输出落入常用范围的比例。"""
    total = 0
    hit = 0
    for herb_name, dosage in predicted.items():
        constraint = constraints.get(herb_name)
        if not constraint:
            continue
        min_dosage, max_dosage = constraint["dosage_range"]
        total += 1
        if float(min_dosage) <= float(dosage) <= float(max_dosage):
            hit += 1
    return float(hit / total) if total else 0.0
