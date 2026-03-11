"""校准流程测试。"""

from pathlib import Path

from grarag.calibration.calibrator import DosageCalibrator
from grarag.graph.builder import build_graph
from grarag.graph.query import GraphQuery
from grarag.utils.data_loader import load_herb_constraints, load_prescriptions


class FakeRetriever:
    """模拟检索器。"""

    def __init__(self, references):
        self.references = references

    def search(self, herb_names, top_k):
        return self.references[:top_k]


class FakeLLMClient:
    """模拟 LLM 客户端。"""

    def complete_json(self, system_prompt, user_prompt, temperature, max_completion_tokens):
        return {
            "calibrated_dosages": {"黄芪": 30, "当归": 10},
            "reasoning": "参考当归补血汤和常用剂量范围完成校准。"
        }


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_calibrator_happy_path() -> None:
    herbs = load_herb_constraints(ROOT_DIR / "data" / "herbs.json")
    prescriptions = load_prescriptions(ROOT_DIR / "data" / "prescriptions.json")
    graph = build_graph(herbs, prescriptions)
    graph_query = GraphQuery(graph)

    retriever = FakeRetriever(
        [
            {
                "name": "当归补血汤",
                "syndrome": "血虚发热",
                "source": "内外伤辨惑论",
                "herbs": {"黄芪": 30, "当归": 6}
            }
        ]
    )
    calibrator = DosageCalibrator(
        graph_query=graph_query,
        retriever=retriever,
        llm_client=FakeLLMClient(),
        top_k=3,
        temperature=0.1,
        max_completion_tokens=500,
        clamp_to_safe_range=True,
    )

    result = calibrator.calibrate({"黄芪": 500, "当归": 2})

    assert result["calibrated_dosages"] == {"黄芪": 30.0, "当归": 10.0}
    assert "校准" in result["reasoning"]
