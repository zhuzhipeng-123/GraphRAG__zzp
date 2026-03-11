"""克数校准主流程。"""

from __future__ import annotations

from statistics import median
from typing import Any

from grarag.calibration.prompting import SYSTEM_PROMPT, build_user_prompt
from grarag.graph.query import GraphQuery
from grarag.models import CalibrationError, ensure_positive_number


def _validate_input_herbs(input_herbs: dict[str, float]) -> dict[str, float]:
    """校验输入药材。"""
    if not input_herbs:
        raise CalibrationError("input_herbs 不能为空")
    return {
        herb_name: ensure_positive_number(f"{herb_name} 输入克数", dosage)
        for herb_name, dosage in input_herbs.items()
    }


def _collect_constraints(graph_query: GraphQuery, input_herbs: dict[str, float]) -> dict[str, dict[str, Any]]:
    """收集图谱约束。"""
    constraints: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for herb_name in input_herbs:
        payload = graph_query.get_dosage_constraint(herb_name)
        if payload is None:
            missing.append(herb_name)
        else:
            constraints[herb_name] = payload
    if missing:
        raise CalibrationError(f"以下药材不在知识图谱中: {', '.join(missing)}")
    return constraints


def build_reference_stats(references: list[dict[str, Any]], input_herbs: dict[str, float]) -> dict[str, dict[str, float]]:
    """从检索结果提取参考统计量。"""
    stats: dict[str, dict[str, float]] = {}
    for herb_name in input_herbs:
        values = [float(item["herbs"][herb_name]) for item in references if herb_name in item.get("herbs", {})]
        if values:
            stats[herb_name] = {"min": min(values), "median": float(median(values)), "max": max(values)}
    return stats


def _parse_and_clamp_result(
    result: dict[str, Any],
    input_herbs: dict[str, float],
    constraints: dict[str, dict[str, Any]],
    clamp_to_safe_range: bool,
) -> dict[str, Any]:
    """解析并约束模型输出。"""
    calibrated = result.get("calibrated_dosages")
    if not isinstance(calibrated, dict):
        raise CalibrationError("模型输出缺少 calibrated_dosages")
    if set(calibrated) != set(input_herbs):
        raise CalibrationError("模型输出的药材集合与输入不一致")

    normalized: dict[str, float] = {}
    for herb_name, value in calibrated.items():
        dosage = ensure_positive_number(f"{herb_name} 输出克数", value)
        min_dosage, max_dosage = constraints[herb_name]["dosage_range"]
        safe_max = constraints[herb_name]["max_dosage"]
        if clamp_to_safe_range:
            dosage = max(min_dosage, min(dosage, max_dosage, safe_max))
        normalized[herb_name] = round(dosage, 2)

    reasoning = str(result.get("reasoning", "")).strip() or "已根据图谱约束和参考方剂完成校准。"
    return {"calibrated_dosages": normalized, "reasoning": reasoning}


class DosageCalibrator:
    """综合图谱、检索与 LLM 的校准器。"""

    def __init__(
        self,
        graph_query: GraphQuery,
        retriever: Any,
        llm_client: Any,
        top_k: int,
        temperature: float,
        max_completion_tokens: int,
        clamp_to_safe_range: bool,
    ) -> None:
        self.graph_query = graph_query
        self.retriever = retriever
        self.llm_client = llm_client
        self.top_k = top_k
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.clamp_to_safe_range = clamp_to_safe_range

    def calibrate(self, input_herbs: dict[str, float]) -> dict[str, Any]:
        """执行完整校准流程。"""
        normalized_input = _validate_input_herbs(input_herbs)
        constraints = _collect_constraints(self.graph_query, normalized_input)
        references = self.retriever.search(list(normalized_input), self.top_k)
        references_with_stats = list(references)
        references_with_stats.append({"reference_stats": build_reference_stats(references, normalized_input)})
        user_prompt = build_user_prompt(normalized_input, constraints, references_with_stats)
        raw_result = self.llm_client.complete_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
        )
        return _parse_and_clamp_result(raw_result, normalized_input, constraints, self.clamp_to_safe_range)
