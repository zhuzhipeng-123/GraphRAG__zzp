"""核心数据模型与校验逻辑。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DataValidationError(ValueError):
    """数据校验错误。"""


class CalibrationError(RuntimeError):
    """校准流程错误。"""


@dataclass(slots=True)
class HerbConstraint:
    """药材约束信息。"""

    name: str
    category: str
    dosage_range: tuple[float, float]
    max_dosage: float
    properties: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Prescription:
    """方剂信息。"""

    name: str
    herbs: dict[str, float]
    syndrome: str
    source: str | None = None


@dataclass(slots=True)
class AppConfig:
    """应用配置。"""

    root_dir: Path
    herbs_path: Path
    prescriptions_path: Path
    test_cases_path: Path
    graph_path: Path
    index_dir: Path
    evaluation_dir: Path
    llm_backend: str
    llm_api_key_env: str
    llm_base_url_env: str
    llm_model_env: str
    llm_local_model_path: Path | None
    llm_timeout_seconds: int
    llm_max_new_tokens: int
    embedding_model_name: str
    normalize_embeddings: bool
    top_k: int
    temperature: float
    max_completion_tokens: int
    clamp_to_safe_range: bool
    logging_level: str


def ensure_positive_number(name: str, value: Any) -> float:
    """确保数值为正数。"""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} 必须为数值") from exc
    if numeric <= 0:
        raise DataValidationError(f"{name} 必须为正数")
    return numeric
