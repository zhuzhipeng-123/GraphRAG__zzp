"""知识图谱查询接口。"""

from __future__ import annotations

from typing import Any

import networkx as nx


class GraphQuery:
    """图谱查询工具。"""

    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph

    def get_dosage_constraint(self, herb_name: str) -> dict[str, Any] | None:
        """查询药材的常用范围与最大安全剂量。"""
        if herb_name not in self.graph.nodes:
            return None
        node = self.graph.nodes[herb_name]
        dosage_range = node.get("dosage_range")
        max_dosage = node.get("max_dosage")
        if not dosage_range or max_dosage is None:
            return None
        return {
            "dosage_range": [float(dosage_range[0]), float(dosage_range[1])],
            "max_dosage": float(max_dosage),
            "category": node.get("category", ""),
            "properties": node.get("properties", []),
        }

    def get_prescriptions_with_herb(self, herb_name: str) -> list[dict[str, Any]]:
        """查询包含指定药材的所有方剂。"""
        results: list[dict[str, Any]] = []
        if herb_name not in self.graph.nodes:
            return results
        for predecessor in self.graph.predecessors(herb_name):
            if self.graph.nodes[predecessor].get("node_type") != "prescription":
                continue
            results.append(
                {
                    "name": predecessor,
                    "dosage": float(self.graph[predecessor][herb_name]["dosage"]),
                    "syndrome": self.graph.nodes[predecessor].get("syndrome", ""),
                }
            )
        return results
