"""命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from grarag.api import _build_runtime
from grarag.evaluation.evaluator import Evaluator
from grarag.graph.builder import build_graph, save_graph
from grarag.retrieval.indexer import VectorIndexer
from grarag.utils.config import load_config
from grarag.utils.data_loader import dump_json, load_herb_constraints, load_json, load_prescriptions, load_test_cases
from grarag.utils.logging_utils import setup_logging


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GraphRAG 中医克数校准系统 CLI")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[2] / "configs" / "config.yaml"),
        help="配置文件路径",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("build-graph", help="构建知识图谱")
    subparsers.add_parser("build-index", help="构建向量索引")

    calibrate_parser = subparsers.add_parser("calibrate", help="单次校准")
    calibrate_parser.add_argument("--input", required=True, help="输入 JSON 文件路径")
    calibrate_parser.add_argument("--output", required=True, help="输出 JSON 文件路径")

    evaluate_parser = subparsers.add_parser("evaluate", help="批量评估")
    evaluate_parser.add_argument("--test-cases", default=None, help="测试用例 JSON 路径")
    evaluate_parser.add_argument("--output-dir", default=None, help="评估输出目录")
    return parser


def main() -> None:
    """CLI 主入口。"""
    args = _build_parser().parse_args()
    config = load_config(args.config)
    setup_logging(config.logging_level)

    if args.command == "build-graph":
        graph = build_graph(load_herb_constraints(config.herbs_path), load_prescriptions(config.prescriptions_path))
        save_graph(graph, config.graph_path)
        print(f"图谱已生成: {config.graph_path}")
        return

    if args.command == "build-index":
        indexer = VectorIndexer(config.embedding_model_name, config.normalize_embeddings)
        indexer.build(load_prescriptions(config.prescriptions_path))
        indexer.save(config.index_dir)
        print(f"索引已生成: {config.index_dir}")
        return

    if args.command == "calibrate":
        payload = load_json(args.input)
        calibrator, _ = _build_runtime(args.config)
        result = calibrator.calibrate(payload["input_herbs"])
        dump_json(args.output, result)
        print(f"校准结果已写入: {args.output}")
        return

    if args.command == "evaluate":
        calibrator, graph_query = _build_runtime(args.config)
        evaluator = Evaluator(calibrator, graph_query)
        test_cases_path = Path(args.test_cases) if args.test_cases else config.test_cases_path
        output_dir = Path(args.output_dir) if args.output_dir else config.evaluation_dir
        report = evaluator.evaluate(load_test_cases(test_cases_path), output_dir)
        print(f"评估完成: {output_dir}")
        print(report["summary"])
        return


if __name__ == "__main__":
    main()
