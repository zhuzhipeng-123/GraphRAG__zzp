"""数据加载测试。"""

from pathlib import Path

from grarag.utils.data_loader import load_herb_constraints, load_prescriptions, load_test_cases


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_load_herb_constraints() -> None:
    herbs = load_herb_constraints(ROOT_DIR / "data" / "herbs.json")
    assert herbs["黄芪"].dosage_range == (9.0, 30.0)
    assert herbs["黄芪"].max_dosage == 60.0


def test_load_prescriptions() -> None:
    prescriptions = load_prescriptions(ROOT_DIR / "data" / "prescriptions.json")
    assert "补中益气汤" in prescriptions
    assert prescriptions["补中益气汤"].herbs["黄芪"] == 15.0


def test_load_test_cases() -> None:
    test_cases = load_test_cases(ROOT_DIR / "data" / "test_cases.json")
    assert "case_01" in test_cases
