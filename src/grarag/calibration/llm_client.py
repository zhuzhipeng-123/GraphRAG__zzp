"""LLM 客户端，支持 OpenAI 兼容接口和本地 Transformers 模型。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from openai import OpenAI

from grarag.models import CalibrationError

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None


class OpenAICompatibleClient:
    """OpenAI 兼容接口客户端。"""

    def __init__(self, api_key_env: str, base_url_env: str, model_env: str, timeout_seconds: int) -> None:
        api_key = os.getenv(api_key_env)
        base_url = os.getenv(base_url_env)
        model_name = os.getenv(model_env)
        if not api_key:
            raise CalibrationError(f"缺少环境变量 {api_key_env}")
        if not base_url:
            raise CalibrationError(f"缺少环境变量 {base_url_env}")
        if not model_name:
            raise CalibrationError(f"缺少环境变量 {model_env}")
        self.model_name = model_name
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_completion_tokens: int,
    ) -> dict[str, Any]:
        """请求模型返回 JSON 结果。"""
        response = self.client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or ""
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"模型未返回合法 JSON: {content}") from exc


class LocalTransformersClient:
    """本地 Transformers 模型客户端。"""

    def __init__(self, model_path: str | Path, max_new_tokens: int) -> None:
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            raise CalibrationError("当前环境未安装 transformers，无法加载本地模型")
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise CalibrationError(f"本地模型目录不存在: {self.model_path}")
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype="auto",
        )
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_completion_tokens: int,
    ) -> dict[str, Any]:
        """用本地模型生成 JSON 输出。"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=min(max_completion_tokens, self.max_new_tokens),
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        content = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(content[start:end])
                except json.JSONDecodeError as exc:
                    raise CalibrationError(f"本地模型未返回合法 JSON: {content}") from exc
            raise CalibrationError(f"本地模型未返回合法 JSON: {content}")


def build_llm_client(
    backend: str,
    *,
    api_key_env: str,
    base_url_env: str,
    model_env: str,
    local_model_path: str | Path | None,
    timeout_seconds: int,
    max_new_tokens: int,
):
    """按配置创建 LLM 客户端。"""
    if backend == "local_transformers":
        if local_model_path is None:
            raise CalibrationError("local_transformers 后端缺少 local_model_path 配置")
        return LocalTransformersClient(local_model_path, max_new_tokens=max_new_tokens)
    if backend == "openai_compatible":
        return OpenAICompatibleClient(api_key_env, base_url_env, model_env, timeout_seconds)
    raise CalibrationError(f"不支持的 llm backend: {backend}")
