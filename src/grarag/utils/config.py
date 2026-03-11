"""配置加载工具。"""

from __future__ import annotations

from pathlib import Path

import yaml

from grarag.models import AppConfig


def load_config(config_path: str | Path) -> AppConfig:
    """读取 YAML 配置并解析为应用配置对象。"""
    config_file = Path(config_path).resolve()
    root_dir = config_file.parent.parent
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))

    paths = raw["paths"]
    llm = raw["llm"]
    embedding = raw["embedding"]
    retrieval = raw["retrieval"]
    calibration = raw["calibration"]
    logging = raw["logging"]

    return AppConfig(
        root_dir=root_dir,
        herbs_path=(root_dir / paths["herbs_path"]).resolve(),
        prescriptions_path=(root_dir / paths["prescriptions_path"]).resolve(),
        test_cases_path=(root_dir / paths["test_cases_path"]).resolve(),
        graph_path=(root_dir / paths["graph_path"]).resolve(),
        index_dir=(root_dir / paths["index_dir"]).resolve(),
        evaluation_dir=(root_dir / paths["evaluation_dir"]).resolve(),
        llm_backend=str(llm.get("backend", "openai_compatible")),
        llm_api_key_env=llm["api_key_env"],
        llm_base_url_env=llm["base_url_env"],
        llm_model_env=llm["model_env"],
        llm_local_model_path=Path(llm["local_model_path"]).resolve() if llm.get("local_model_path") else None,
        llm_timeout_seconds=int(llm["timeout_seconds"]),
        llm_max_new_tokens=int(llm.get("max_new_tokens", 512)),
        embedding_model_name=embedding["model_name"],
        normalize_embeddings=bool(embedding["normalize_embeddings"]),
        top_k=int(retrieval["top_k"]),
        temperature=float(calibration["temperature"]),
        max_completion_tokens=int(calibration["max_completion_tokens"]),
        clamp_to_safe_range=bool(calibration["clamp_to_safe_range"]),
        logging_level=str(logging["level"]),
    )
