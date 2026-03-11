"""评估结果可视化。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_comparison_chart(summary: dict, output_path: str | Path) -> None:
    """保存 MAE 与合理性对比图。"""
    file_path = Path(output_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    methods = ["Baseline", "GraphRAG"]
    mae_values = [summary["baseline"]["avg_mae"], summary["graphrag"]["avg_mae"]]
    rationality_values = [summary["baseline"]["avg_rationality"], summary["graphrag"]["avg_rationality"]]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(methods, mae_values, color=["#c94f4f", "#2f7f72"])
    axes[0].set_title("MAE 对比")
    axes[0].set_ylabel("平均绝对误差（g）")

    axes[1].bar(methods, rationality_values, color=["#c94f4f", "#2f7f72"])
    axes[1].set_title("合理性评分对比")
    axes[1].set_ylim(0, 1)

    figure.tight_layout()
    figure.savefig(file_path, dpi=200)
    plt.close(figure)
