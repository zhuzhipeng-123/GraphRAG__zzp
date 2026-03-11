# GraphRAG中医克数校准系统 - 设计文档

## 1. 系统架构

### 1.1 整体架构图
```
┌─────────────────────────────────────────────────────────┐
│                      输入层                              │
│  药材列表 + 幻觉克数（如：{"黄芪": 500, "当归": 2}）      │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   知识图谱层                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  药材节点    │  │  方剂节点    │  │  组成关系    │  │
│  │  - 名称      │  │  - 名称      │  │  - 药材→方剂 │  │
│  │  - 用量范围  │  │  - 主治证型  │  │  - 权重=克数 │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│                                                          │
│  查询接口：get_dosage_range(herb_name)                  │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   向量检索层                             │
│  ┌──────────────────────────────────────────────────┐  │
│  │  FAISS索引                                        │  │
│  │  - 方剂向量（基于药材组合）                       │  │
│  │  - 相似度检索（Top-K）                            │  │
│  └──────────────────────────────────────────────────┘  │
│                                                          │
│  检索接口：search_similar_prescriptions(herbs)          │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   推理层                                 │
│  ┌──────────────────────────────────────────────────┐  │
│  │  LLM（OpenAI API格式）                            │  │
│  │  输入：图谱约束 + 检索参考 + 幻觉克数             │  │
│  │  输出：校准后的克数 + 推理依据                    │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   输出层                                 │
│  校准后的克数（如：{"黄芪": 30, "当归": 10}）            │
│  + 推理依据                                              │
└─────────────────────────────────────────────────────────┘
```

### 1.2 技术栈
- **知识图谱**：NetworkX（Python图库）
- **向量数据库**：FAISS（Facebook AI Similarity Search）
- **嵌入模型**：sentence-transformers（paraphrase-multilingual-MiniLM-L12-v2）
- **LLM**：OpenAI API格式（兼容各种大模型）
- **开发语言**：Python 3.9+
- **可视化**：matplotlib、pyvis

---

## 2. 数据设计

### 2.1 药材数据结构（herbs.json）
```json
{
  "黄芪": {
    "category": "补气药",
    "dosage_range": [9, 30],
    "max_dosage": 120,
    "properties": ["补气", "升阳", "固表"]
  },
  "当归": {
    "category": "补血药",
    "dosage_range": [6, 12],
    "max_dosage": 30,
    "properties": ["补血", "活血", "调经"]
  }
}
```

**字段说明**：
- `category`：药材类别
- `dosage_range`：常用剂量范围 [最小值, 最大值]（单位：克）
- `max_dosage`：最大安全剂量（单位：克）
- `properties`：主要功效

### 2.2 方剂数据结构（prescriptions.json）
```json
{
  "补中益气汤": {
    "herbs": {
      "黄芪": 15,
      "党参": 10,
      "白术": 10,
      "当归": 6,
      "陈皮": 6,
      "升麻": 3,
      "柴胡": 3,
      "甘草": 5
    },
    "syndrome": "脾胃气虚",
    "total_dosage": 58
  }
}
```

**字段说明**：
- `herbs`：药材组成（药材名称 → 克数）
- `syndrome`：主治证型
- `total_dosage`：总剂量（单位：克）

### 2.3 测试用例结构（test_cases.json）
```json
{
  "case_1": {
    "input_herbs": {
      "黄芪": 500,
      "当归": 2
    },
    "expected_output": {
      "黄芪": 30,
      "当归": 10
    },
    "hallucination_type": "过量+过少",
    "reference_prescription": "补中益气汤"
  }
}
```

**字段说明**：
- `input_herbs`：输入的幻觉克数
- `expected_output`：期望的校准结果
- `hallucination_type`：幻觉类型
- `reference_prescription`：参考方剂

---

## 3. 知识图谱设计

### 3.1 图谱结构（MVP版本）

#### 节点类型
1. **药材节点（Herb）**
   - 属性：name, category, dosage_range, max_dosage, properties

2. **方剂节点（Prescription）**
   - 属性：name, syndrome, total_dosage

#### 边类型
1. **组成关系（CONTAINS）**
   - 方向：方剂 → 药材
   - 权重：克数
   - 示例：补中益气汤 --[15g]--> 黄芪

### 3.2 图谱构建流程
```python
import networkx as nx

def build_graph(herbs_data, prescriptions_data):
    G = nx.DiGraph()

    # 添加药材节点
    for herb_name, herb_info in herbs_data.items():
        G.add_node(herb_name,
                   node_type='herb',
                   category=herb_info['category'],
                   dosage_range=herb_info['dosage_range'],
                   max_dosage=herb_info['max_dosage'])

    # 添加方剂节点和组成关系
    for prescription_name, prescription_info in prescriptions_data.items():
        G.add_node(prescription_name,
                   node_type='prescription',
                   syndrome=prescription_info['syndrome'])

        for herb_name, dosage in prescription_info['herbs'].items():
            G.add_edge(prescription_name, herb_name,
                       relation='contains',
                       dosage=dosage)

    return G
```

### 3.3 图谱查询接口
```python
class GraphQuery:
    def __init__(self, graph):
        self.graph = graph

    def get_dosage_range(self, herb_name):
        """查询药材的用量范围"""
        if herb_name in self.graph.nodes:
            return self.graph.nodes[herb_name]['dosage_range']
        return None

    def get_prescriptions_with_herb(self, herb_name):
        """查询包含某药材的所有方剂"""
        prescriptions = []
        for pred in self.graph.predecessors(herb_name):
            if self.graph.nodes[pred]['node_type'] == 'prescription':
                dosage = self.graph[pred][herb_name]['dosage']
                prescriptions.append({
                    'name': pred,
                    'dosage': dosage
                })
        return prescriptions
```

---

## 4. 向量检索设计

### 4.1 方剂向量化策略
将方剂转换为文本描述，然后使用sentence-transformers生成向量。

```python
def prescription_to_text(prescription_name, prescription_info):
    """将方剂转换为文本描述"""
    herbs_list = ', '.join(prescription_info['herbs'].keys())
    text = f"方剂：{prescription_name}，主治：{prescription_info['syndrome']}，药材：{herbs_list}"
    return text

# 示例
# "方剂：补中益气汤，主治：脾胃气虚，药材：黄芪, 党参, 白术, 当归, 陈皮, 升麻, 柴胡, 甘草"
```

### 4.2 FAISS索引构建
```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class VectorIndexer:
    def __init__(self, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.prescription_names = []

    def build_index(self, prescriptions_data):
        """构建FAISS索引"""
        texts = []
        for name, info in prescriptions_data.items():
            text = prescription_to_text(name, info)
            texts.append(text)
            self.prescription_names.append(name)

        # 生成向量
        embeddings = self.model.encode(texts)
        embeddings = np.array(embeddings).astype('float32')

        # 构建FAISS索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def search(self, query_herbs, top_k=3):
        """检索相似方剂"""
        query_text = f"药材：{', '.join(query_herbs)}"
        query_embedding = self.model.encode([query_text])
        query_embedding = np.array(query_embedding).astype('float32')

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                'name': self.prescription_names[idx],
                'distance': float(distances[0][i])
            })
        return results
```

### 4.3 检索结果处理
```python
def extract_reference_dosages(similar_prescriptions, prescriptions_data, target_herbs):
    """从相似方剂中提取参考克数"""
    reference_dosages = {herb: [] for herb in target_herbs}

    for prescription in similar_prescriptions:
        prescription_name = prescription['name']
        prescription_info = prescriptions_data[prescription_name]

        for herb in target_herbs:
            if herb in prescription_info['herbs']:
                dosage = prescription_info['herbs'][herb]
                reference_dosages[herb].append(dosage)

    # 计算统计信息
    stats = {}
    for herb, dosages in reference_dosages.items():
        if dosages:
            stats[herb] = {
                'mean': np.mean(dosages),
                'median': np.median(dosages),
                'min': min(dosages),
                'max': max(dosages)
            }

    return stats
```

---

## 5. 校准推理设计

### 5.1 Prompt模板设计
```python
CALIBRATION_PROMPT = """你是一位经验丰富的中医用药专家。请校准以下药材的克数。

【输入药材及克数】（可能存在幻觉）
{input_herbs}

【约束条件】
{constraints}

【参考方剂】
{reference_prescriptions}

【任务要求】
1. 识别哪些克数存在幻觉（过量或过少）
2. 基于约束条件和参考方剂，给出校准后的合理克数
3. 说明校准的理由

【输出格式】
请以JSON格式输出，包含以下字段：
{{
  "calibrated_dosages": {{"药材名": 克数, ...}},
  "reasoning": "校准理由"
}}
"""

def build_prompt(input_herbs, constraints, reference_prescriptions):
    """构建Prompt"""
    # 格式化输入药材
    input_herbs_str = '\n'.join([f"- {herb}: {dosage}g" for herb, dosage in input_herbs.items()])

    # 格式化约束条件
    constraints_str = '\n'.join([
        f"- {herb}: 常用范围 {constraint['dosage_range'][0]}-{constraint['dosage_range'][1]}g，最大剂量 {constraint['max_dosage']}g"
        for herb, constraint in constraints.items()
    ])

    # 格式化参考方剂
    reference_str = '\n'.join([
        f"- {ref['name']}: {', '.join([f'{h} {d}g' for h, d in ref['herbs'].items()])}"
        for ref in reference_prescriptions
    ])

    return CALIBRATION_PROMPT.format(
        input_herbs=input_herbs_str,
        constraints=constraints_str,
        reference_prescriptions=reference_str
    )
```

### 5.2 LLM调用封装
```python
import openai
import json

class LLMClient:
    def __init__(self, api_key, base_url, model_name):
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

    def call(self, prompt, temperature=0.3):
        """调用LLM"""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "你是一位中医用药专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature
        )
        return response.choices[0].message.content

    def parse_response(self, response_text):
        """解析LLM响应"""
        try:
            # 提取JSON部分
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            json_str = response_text[start_idx:end_idx]
            result = json.loads(json_str)
            return result
        except Exception as e:
            print(f"解析失败: {e}")
            return None
```

### 5.3 校准流程
```python
class DosageCalibrator:
    def __init__(self, graph_query, vector_indexer, llm_client, prescriptions_data):
        self.graph_query = graph_query
        self.vector_indexer = vector_indexer
        self.llm_client = llm_client
        self.prescriptions_data = prescriptions_data

    def calibrate(self, input_herbs):
        """校准克数"""
        # Step 1: 查询图谱约束
        constraints = {}
        for herb in input_herbs.keys():
            dosage_range = self.graph_query.get_dosage_range(herb)
            if dosage_range:
                constraints[herb] = {
                    'dosage_range': dosage_range,
                    'max_dosage': self.graph_query.graph.nodes[herb]['max_dosage']
                }

        # Step 2: 向量检索相似方剂
        similar_prescriptions = self.vector_indexer.search(list(input_herbs.keys()), top_k=3)
        reference_prescriptions = []
        for prescription in similar_prescriptions:
            name = prescription['name']
            reference_prescriptions.append({
                'name': name,
                'herbs': self.prescriptions_data[name]['herbs']
            })

        # Step 3: 构建Prompt并调用LLM
        prompt = build_prompt(input_herbs, constraints, reference_prescriptions)
        response = self.llm_client.call(prompt)
        result = self.llm_client.parse_response(response)

        return result
```

---

## 6. 评估设计

### 6.1 评估指标

#### 6.1.1 平均绝对误差（MAE）
```python
def calculate_mae(predicted, ground_truth):
    """计算平均绝对误差"""
    errors = []
    for herb in predicted.keys():
        if herb in ground_truth:
            error = abs(predicted[herb] - ground_truth[herb])
            errors.append(error)
    return np.mean(errors) if errors else 0
```

#### 6.1.2 合理性评分
```python
def calculate_rationality_score(predicted, constraints):
    """计算合理性评分"""
    in_range_count = 0
    total_count = 0

    for herb, dosage in predicted.items():
        if herb in constraints:
            dosage_range = constraints[herb]['dosage_range']
            if dosage_range[0] <= dosage <= dosage_range[1]:
                in_range_count += 1
            total_count += 1

    return in_range_count / total_count if total_count > 0 else 0
```

### 6.2 评估流程
```python
class Evaluator:
    def __init__(self, calibrator, test_cases):
        self.calibrator = calibrator
        self.test_cases = test_cases

    def evaluate(self):
        """评估校准效果"""
        results = {
            'baseline': {'mae': [], 'rationality': []},
            'graphrag': {'mae': [], 'rationality': []}
        }

        for case_id, case in self.test_cases.items():
            input_herbs = case['input_herbs']
            expected_output = case['expected_output']

            # Baseline: 直接使用输入
            baseline_mae = calculate_mae(input_herbs, expected_output)
            baseline_rationality = calculate_rationality_score(input_herbs, constraints)
            results['baseline']['mae'].append(baseline_mae)
            results['baseline']['rationality'].append(baseline_rationality)

            # GraphRAG: 校准后
            calibrated = self.calibrator.calibrate(input_herbs)
            if calibrated:
                graphrag_mae = calculate_mae(calibrated['calibrated_dosages'], expected_output)
                graphrag_rationality = calculate_rationality_score(calibrated['calibrated_dosages'], constraints)
                results['graphrag']['mae'].append(graphrag_mae)
                results['graphrag']['rationality'].append(graphrag_rationality)

        # 计算平均值
        summary = {
            'baseline': {
                'avg_mae': np.mean(results['baseline']['mae']),
                'avg_rationality': np.mean(results['baseline']['rationality'])
            },
            'graphrag': {
                'avg_mae': np.mean(results['graphrag']['mae']),
                'avg_rationality': np.mean(results['graphrag']['rationality'])
            }
        }

        return summary
```

### 6.3 可视化设计
```python
import matplotlib.pyplot as plt

def visualize_comparison(summary):
    """可视化对比结果"""
    methods = ['Baseline', 'GraphRAG']
    mae_values = [summary['baseline']['avg_mae'], summary['graphrag']['avg_mae']]
    rationality_values = [summary['baseline']['avg_rationality'], summary['graphrag']['avg_rationality']]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # MAE对比
    axes[0].bar(methods, mae_values, color=['#ff6b6b', '#4ecdc4'])
    axes[0].set_ylabel('平均绝对误差（克）')
    axes[0].set_title('MAE对比')

    # 合理性评分对比
    axes[1].bar(methods, rationality_values, color=['#ff6b6b', '#4ecdc4'])
    axes[1].set_ylabel('合理性评分')
    axes[1].set_title('合理性评分对比')
    axes[1].set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig('evaluation_comparison.png', dpi=300)
    plt.show()
```

---

## 7. 模块划分

### 7.1 核心模块
1. **graph模块**：知识图谱构建和查询
   - `graph_builder.py`：构建图谱
   - `graph_query.py`：图谱查询接口

2. **retrieval模块**：向量检索
   - `vector_indexer.py`：构建FAISS索引
   - `retriever.py`：检索接口

3. **calibration模块**：克数校准
   - `calibrator.py`：校准逻辑
   - `llm_client.py`：LLM调用
   - `prompt_templates.py`：Prompt模板

4. **evaluation模块**：效果评估
   - `evaluator.py`：评估逻辑
   - `metrics.py`：指标计算
   - `visualizer.py`：可视化

### 7.2 工具模块
- `utils/config.py`：配置管理
- `utils/logger.py`：日志工具
- `utils/data_loader.py`：数据加载

---

## 8. 接口设计

### 8.1 主接口
```python
def calibrate_dosage(input_herbs: dict) -> dict:
    """
    校准药材克数

    Args:
        input_herbs: 输入药材及克数，如 {"黄芪": 500, "当归": 2}

    Returns:
        {
            "calibrated_dosages": {"黄芪": 30, "当归": 10},
            "reasoning": "校准理由"
        }
    """
    pass
```

### 8.2 评估接口
```python
def evaluate_system(test_cases: dict) -> dict:
    """
    评估系统效果

    Args:
        test_cases: 测试用例集

    Returns:
        {
            "baseline": {"avg_mae": 20.5, "avg_rationality": 0.6},
            "graphrag": {"avg_mae": 4.2, "avg_rationality": 0.92}
        }
    """
    pass
```

---

## 9. 部署方案（MVP版本）

### 9.1 本地运行
```bash
# 安装依赖
pip install -r requirements.txt

# 构建知识图谱和向量索引
python build_graph.py
python build_index.py

# 运行校准
python main.py --input input.json --output output.json

# 运行评估
python evaluate.py --test_cases test_cases.json
```

### 9.2 配置文件（config.yaml）
```yaml
# LLM配置
llm:
  api_key: "your_api_key"
  base_url: "https://api.openai.com/v1"
  model_name: "gpt-4"

# 向量模型配置
embedding:
  model_name: "paraphrase-multilingual-MiniLM-L12-v2"

# 数据路径
data:
  herbs_path: "data/herbs.json"
  prescriptions_path: "data/prescriptions.json"
  test_cases_path: "data/test_cases.json"

# 检索配置
retrieval:
  top_k: 3
```

---

## 10. 扩展设计

### 10.1 V2.0扩展点
- 增加配伍关系检查（相须、相使、相畏、相反）
- 增加证型节点和治疗关系
- 支持多轮对话式校准

### 10.2 V3.0扩展点
- 实现Web界面（Flask/FastAPI）
- 提供RESTful API
- 增加用户管理和权限控制

### 10.3 V4.0扩展点
- 多模态输入（症状描述、舌象图片）
- 强化学习优化克数
- 个性化用药推荐
