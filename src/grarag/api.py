"""对外公开 API。"""

from __future__ import annotations

from pathlib import Path

from grarag.calibration.calibrator import DosageCalibrator
from grarag.calibration.llm_client import build_llm_client
from grarag.evaluation.evaluator import Evaluator
from grarag.graph.builder import load_graph
from grarag.graph.query import GraphQuery
from grarag.retrieval.indexer import VectorIndexer
from grarag.utils.config import load_config
from grarag.utils.data_loader import load_test_cases
from grarag.utils.logging_utils import setup_logging


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def _build_runtime(config_path: str | Path = DEFAULT_CONFIG_PATH) -> tuple[DosageCalibrator, GraphQuery]:
    """构建运行时依赖。"""
    config = load_config(config_path)
    setup_logging(config.logging_level)
    graph_query = GraphQuery(load_graph(config.graph_path))
    retriever = VectorIndexer(config.embedding_model_name, config.normalize_embeddings)
    retriever.load(config.index_dir)
    llm_client = build_llm_client(
        backend=config.llm_backend,
        api_key_env=config.llm_api_key_env,
        base_url_env=config.llm_base_url_env,
        model_env=config.llm_model_env,
        local_model_path=config.llm_local_model_path,
        timeout_seconds=config.llm_timeout_seconds,
        max_new_tokens=config.llm_max_new_tokens,
    )
    calibrator = DosageCalibrator(
        graph_query=graph_query,
        retriever=retriever,
        llm_client=llm_client,
        top_k=config.top_k,
        temperature=config.temperature,
        max_completion_tokens=config.max_completion_tokens,
        clamp_to_safe_range=config.clamp_to_safe_range,
    )
    return calibrator, graph_query


def calibrate_dosage(input_herbs: dict[str, float], config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """校准药材克数。"""
    calibrator, _ = _build_runtime(config_path)
    return calibrator.calibrate(input_herbs)


def evaluate_system(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """评估系统效果。"""
    config = load_config(config_path)
    calibrator, graph_query = _build_runtime(config_path)
    evaluator = Evaluator(calibrator, graph_query)
    return evaluator.evaluate(load_test_cases(config.test_cases_path), config.evaluation_dir)
