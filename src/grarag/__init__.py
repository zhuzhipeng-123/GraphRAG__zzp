"""GraphRAG 中医克数校准系统。"""

__all__ = ["calibrate_dosage", "evaluate_system"]


def calibrate_dosage(*args, **kwargs):
    """延迟导入对外校准接口，避免轻量命令提前加载重依赖。"""
    from grarag.api import calibrate_dosage as _calibrate_dosage

    return _calibrate_dosage(*args, **kwargs)


def evaluate_system(*args, **kwargs):
    """延迟导入对外评估接口，避免轻量命令提前加载重依赖。"""
    from grarag.api import evaluate_system as _evaluate_system

    return _evaluate_system(*args, **kwargs)
