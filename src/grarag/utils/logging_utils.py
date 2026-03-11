"""日志工具。"""

from __future__ import annotations

import logging


def setup_logging(level: str) -> None:
    """配置全局日志格式。"""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
