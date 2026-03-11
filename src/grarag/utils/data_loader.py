"""数据加载与校验。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from grarag.models import DataValidationError, HerbConstraint, Prescription, ensure_positive_number


def load_json(path: str | Path) -> dict[str, Any]:
    """读取 JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, payload: Any) -> None:
    """写入 JSON 文件。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_herb_constraints(path: str | Path) -> dict[str, HerbConstraint]:
    """加载药材约束数据。"""
    raw = load_json(path)
    constraints: dict[str, HerbConstraint] = {}
    for herb_name, info in raw.items():
        dosage_range = info.get("dosage_range")
        if not isinstance(dosage_range, list) or len(dosage_range) != 2:
            raise DataValidationError(f"{herb_name} 的 dosage_range 格式错误")
        min_dosage = ensure_positive_number(f"{herb_name} 最小剂量", dosage_range[0])
        max_dosage = ensure_positive_number(f"{herb_name} 最大剂量", dosage_range[1])
        safe_max = ensure_positive_number(f"{herb_name} 安全剂量", info.get("max_dosage"))
        if min_dosage >= max_dosage:
            raise DataValidationError(f"{herb_name} 的 dosage_range 必须满足最小值小于最大值")
        if safe_max < max_dosage:
            raise DataValidationError(f"{herb_name} 的 max_dosage 必须大于等于常用最大值")
        constraints[herb_name] = HerbConstraint(
            name=herb_name,
            category=str(info.get("category", "")).strip(),
            dosage_range=(min_dosage, max_dosage),
            max_dosage=safe_max,
            properties=[str(item) for item in info.get("properties", [])],
        )
    return constraints


def load_prescriptions(path: str | Path) -> dict[str, Prescription]:
    """加载方剂数据。"""
    raw = load_json(path)
    prescriptions: dict[str, Prescription] = {}
    for name, info in raw.items():
        herbs = info.get("herbs", {})
        if not isinstance(herbs, dict) or len(herbs) < 2:
            raise DataValidationError(f"{name} 的 herbs 至少包含两味药材")
        prescriptions[name] = Prescription(
            name=name,
            herbs={herb: ensure_positive_number(f"{name}:{herb}", dosage) for herb, dosage in herbs.items()},
            syndrome=str(info.get("syndrome", "")).strip(),
            source=str(info.get("source", "")).strip() or None,
        )
    return prescriptions


def load_test_cases(path: str | Path) -> dict[str, dict[str, Any]]:
    """加载测试用例并做基础校验。"""
    raw = load_json(path)
    for case_id, payload in raw.items():
        if set(payload.get("input_herbs", {})) != set(payload.get("expected_output", {})):
            raise DataValidationError(f"{case_id} 的输入药材与期望输出药材集合不一致")
    return raw
