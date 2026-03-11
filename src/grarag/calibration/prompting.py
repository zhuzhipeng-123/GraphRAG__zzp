"""Prompt 模板与组装逻辑。"""

from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """你是一位严谨的中医用药校准助手。
你的任务是根据药材常用剂量范围、最大安全剂量和经典方剂参考，修正输入中的异常克数。
你必须满足以下规则：
1. 不允许增加或删除药材。
2. 输出克数必须是正数。
3. 优先落在常用剂量范围内，且不能超过最大安全剂量。
4. 输出必须是严格 JSON，不要包含 Markdown 代码块。"""


def build_user_prompt(
    input_herbs: dict[str, float],
    constraints: dict[str, dict[str, Any]],
    references: list[dict[str, Any]],
) -> str:
    """组装用户提示词。"""
    payload = {
        "input_herbs": input_herbs,
        "constraints": constraints,
        "reference_prescriptions": references,
        "task": "输出校准后的克数，并说明你如何依据约束和参考方剂进行修正。",
        "output_schema": {
            "calibrated_dosages": {"药材名": "克数，数值类型"},
            "reasoning": "简洁中文说明"
        }
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
