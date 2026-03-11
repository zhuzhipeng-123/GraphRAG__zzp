"""知识图谱构建与持久化。"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx

from grarag.models import HerbConstraint, Prescription


def build_graph(
    herb_constraints: dict[str, HerbConstraint],
    prescriptions: dict[str, Prescription],
) -> nx.DiGraph:
    """基于药材和方剂数据构建有向图。"""
    graph = nx.DiGraph()
    for herb_name, herb in herb_constraints.items():
        graph.add_node(
            herb_name,
            node_type="herb",
            category=herb.category,
            dosage_range=list(herb.dosage_range),
            max_dosage=herb.max_dosage,
            properties=herb.properties,
        )
    for prescription_name, prescription in prescriptions.items():
        graph.add_node(
            prescription_name,
            node_type="prescription",
            syndrome=prescription.syndrome,
            total_dosage=sum(prescription.herbs.values()),
            source=prescription.source,
        )
        for herb_name, dosage in prescription.herbs.items():
            if herb_name not in graph.nodes:
                graph.add_node(herb_name, node_type="herb_missing")
            graph.add_edge(prescription_name, herb_name, relation="contains", dosage=dosage)
    return graph


def save_graph(graph: nx.DiGraph, path: str | Path) -> None:
    """将图谱保存为 pickle。"""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("wb") as file_obj:
        pickle.dump(graph, file_obj)


def load_graph(path: str | Path) -> nx.DiGraph:
    """从 pickle 读取图谱。"""
    with Path(path).open("rb") as file_obj:
        return pickle.load(file_obj)
