"""向量索引构建与检索。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from grarag.models import Prescription

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


def prescription_to_text(prescription: Prescription) -> str:
    """将方剂转为便于嵌入的文本。"""
    herb_list = "，".join(
        f"{herb_name}{int(dosage) if float(dosage).is_integer() else dosage}g"
        for herb_name, dosage in prescription.herbs.items()
    )
    source = f"，来源：{prescription.source}" if prescription.source else ""
    return f"方剂：{prescription.name}，主治：{prescription.syndrome}{source}，组成：{herb_list}"


class VectorIndexer:
    """FAISS 检索器。"""

    def __init__(self, model_name: str, normalize_embeddings: bool = True) -> None:
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.model = None
        self.index: Any | None = None
        self.metadata: list[dict[str, Any]] = []
        self.vectorizer_mode = "keyword"
        self.vocabulary: dict[str, int] = {}

        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(model_name, local_files_only=True)
                self.vectorizer_mode = "sentence_transformer"
            except Exception as exc:  # pragma: no cover
                self.logger.warning("本地未找到嵌入模型，回退到关键词向量检索: %s", exc)

    def _encode_sentence_transformer(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")

    def _build_keyword_matrix(self, prescriptions: dict[str, Prescription]) -> np.ndarray:
        vocabulary = sorted({herb_name for prescription in prescriptions.values() for herb_name in prescription.herbs})
        self.vocabulary = {token: index for index, token in enumerate(vocabulary)}
        matrix = np.zeros((len(prescriptions), len(vocabulary)), dtype="float32")
        for row_index, prescription in enumerate(prescriptions.values()):
            total = sum(prescription.herbs.values()) or 1.0
            for herb_name, dosage in prescription.herbs.items():
                matrix[row_index, self.vocabulary[herb_name]] = float(dosage) / float(total)
        return matrix

    def _encode_keyword_query(self, herb_names: list[str]) -> np.ndarray:
        vector = np.zeros((1, len(self.vocabulary)), dtype="float32")
        if not herb_names or not self.vocabulary:
            return vector
        weight = 1.0 / len(herb_names)
        for herb_name in herb_names:
            if herb_name in self.vocabulary:
                vector[0, self.vocabulary[herb_name]] = weight
        return vector

    def build(self, prescriptions: dict[str, Prescription]) -> None:
        """构建向量索引。"""
        if faiss is None:
            raise ImportError("未安装 faiss-cpu，无法构建向量索引")
        texts: list[str] = []
        self.metadata = []
        for prescription in prescriptions.values():
            texts.append(prescription_to_text(prescription))
            self.metadata.append(
                {
                    "name": prescription.name,
                    "syndrome": prescription.syndrome,
                    "herbs": prescription.herbs,
                    "source": prescription.source,
                }
            )
        if self.vectorizer_mode == "sentence_transformer" and self.model is not None:
            embeddings = self._encode_sentence_transformer(texts)
        else:
            embeddings = self._build_keyword_matrix(prescriptions)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def save(self, index_dir: str | Path) -> None:
        """保存索引和元数据。"""
        if faiss is None or self.index is None:
            raise RuntimeError("向量索引尚未构建")
        target_dir = Path(index_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        index_bytes = faiss.serialize_index(self.index)
        (target_dir / "prescriptions.faiss").write_bytes(bytes(index_bytes))
        (target_dir / "metadata.json").write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        (target_dir / "index_config.json").write_text(
            json.dumps(
                {
                    "vectorizer_mode": self.vectorizer_mode,
                    "model_name": self.model_name,
                    "normalize_embeddings": self.normalize_embeddings,
                    "vocabulary": self.vocabulary,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self, index_dir: str | Path) -> None:
        """加载已有索引。"""
        if faiss is None:
            raise ImportError("未安装 faiss-cpu，无法加载向量索引")
        target_dir = Path(index_dir)
        self.index = faiss.deserialize_index(np.frombuffer((target_dir / "prescriptions.faiss").read_bytes(), dtype="uint8"))
        self.metadata = json.loads((target_dir / "metadata.json").read_text(encoding="utf-8"))
        config_path = target_dir / "index_config.json"
        if config_path.exists():
            index_config = json.loads(config_path.read_text(encoding="utf-8"))
            self.vectorizer_mode = index_config.get("vectorizer_mode", "keyword")
            self.vocabulary = {str(k): int(v) for k, v in index_config.get("vocabulary", {}).items()}

    def search(self, herb_names: list[str], top_k: int) -> list[dict[str, Any]]:
        """检索相似方剂。"""
        if self.index is None:
            raise RuntimeError("向量索引尚未加载")
        if self.vectorizer_mode == "sentence_transformer" and self.model is not None:
            query_embedding = self._encode_sentence_transformer([f"药材组合：{'，'.join(herb_names)}"])
        else:
            query_embedding = self._encode_keyword_query(herb_names)
        scores, indices = self.index.search(query_embedding, top_k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            record = dict(self.metadata[int(idx)])
            record["score"] = float(score)
            results.append(record)
        return results
