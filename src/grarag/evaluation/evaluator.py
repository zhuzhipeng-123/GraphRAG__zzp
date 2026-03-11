"""系统评估流程。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from grarag.evaluation.metrics import calculate_mae, calculate_rationality_score
from grarag.evaluation.visualizer import save_comparison_chart
from grarag.graph.query import GraphQuery
from grarag.utils.data_loader import dump_json


class Evaluator:
    """批量评估器。"""

    def __init__(self, calibrator: Any, graph_query: GraphQuery) -> None:
        self.calibrator = calibrator
        self.graph_query = graph_query

    def evaluate(self, test_cases: dict[str, dict[str, Any]], output_dir: str | Path) -> dict[str, Any]:
        """运行批量评估并输出汇总结果。"""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        baseline_mae_values: list[float] = []
        baseline_rationality_values: list[float] = []
        graphrag_mae_values: list[float] = []
        graphrag_rationality_values: list[float] = []
        case_reports: dict[str, Any] = {}

        for case_id, payload in test_cases.items():
            input_herbs = payload["input_herbs"]
            expected = payload["expected_output"]
            constraints = {herb_name: self.graph_query.get_dosage_constraint(herb_name) for herb_name in input_herbs}

            baseline_mae = calculate_mae(input_herbs, expected)
            baseline_rationality = calculate_rationality_score(input_herbs, constraints)
            result = self.calibrator.calibrate(input_herbs)
            calibrated = result["calibrated_dosages"]
            graphrag_mae = calculate_mae(calibrated, expected)
            graphrag_rationality = calculate_rationality_score(calibrated, constraints)

            baseline_mae_values.append(baseline_mae)
            baseline_rationality_values.append(baseline_rationality)
            graphrag_mae_values.append(graphrag_mae)
            graphrag_rationality_values.append(graphrag_rationality)
            case_reports[case_id] = {
                "input_herbs": input_herbs,
                "expected_output": expected,
                "calibrated_dosages": calibrated,
                "baseline_mae": baseline_mae,
                "graphrag_mae": graphrag_mae,
                "baseline_rationality": baseline_rationality,
                "graphrag_rationality": graphrag_rationality,
                "reasoning": result["reasoning"],
            }

        summary = {
            "baseline": {
                "avg_mae": round(sum(baseline_mae_values) / len(baseline_mae_values), 4),
                "avg_rationality": round(sum(baseline_rationality_values) / len(baseline_rationality_values), 4),
            },
            "graphrag": {
                "avg_mae": round(sum(graphrag_mae_values) / len(graphrag_mae_values), 4),
                "avg_rationality": round(sum(graphrag_rationality_values) / len(graphrag_rationality_values), 4),
            },
        }

        report = {"summary": summary, "cases": case_reports}
        dump_json(target_dir / "evaluation_summary.json", report)
        save_comparison_chart(summary, target_dir / "evaluation_comparison.png")
        return report
