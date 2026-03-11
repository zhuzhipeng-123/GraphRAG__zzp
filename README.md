# GraphRAG 中医克数校准系统

一个使用 Python 实现的 GraphRAG MVP，用于校准中医处方中明显异常的药材克数。系统采用“知识图谱约束 + 方剂向量检索 + LLM 推理”的方式，输出校准后的克数和简要理由。

## 需要的环境

- 操作系统：Windows 优先，Linux/macOS 也可运行
- Python：推荐 `3.10`
- 环境管理：推荐 `conda`
- 核心依赖：`networkx`、`faiss-cpu`、`sentence-transformers`、`transformers`、`torch`、`openai`、`numpy`、`matplotlib`、`pytest`

## 项目结构

```text
graRAG/
├── configs/
├── data/
├── docs/
├── outputs/
├── scripts/
├── src/grarag/
├── tests/
├── .env.example
├── environment.yml
├── requirements.txt
└── README.md
```

## 创建环境

```powershell
cd C:\Users\Admin\Desktop\个人\graRAG
conda env create -f environment.yml
conda activate grarag-py310
```

## 配置 LLM

默认已经配置为本地 Transformers 模型：

```yaml
llm:
  backend: local_transformers
  local_model_path: C:/Users/Admin/Desktop/个人/zzp-7B
```

如果要切回 OpenAI 兼容接口，再把 `backend` 改成 `openai_compatible`，并设置：

```powershell
$env:GRARAG_OPENAI_API_KEY="你的API Key"
$env:GRARAG_OPENAI_BASE_URL="https://api.openai.com/v1"
$env:GRARAG_OPENAI_MODEL="gpt-4o-mini"
```

## 使用方式

```powershell
$env:PYTHONPATH="C:\Users\Admin\Desktop\个人\graRAG\src"
python -m grarag --config configs/config.yaml build-graph
python -m grarag --config configs/config.yaml build-index
python -m grarag --config configs/config.yaml calibrate --input scripts/sample_input.json --output outputs/sample_output.json
python -m grarag --config configs/config.yaml evaluate --output-dir outputs/evaluation
```

## 当前实现结果

- 已补齐 Python 工程骨架、配置、CLI、测试和演示数据
- 已实现图谱构建、方剂向量检索、LLM 校准、批量评估
- 已提供 conda 环境定义和依赖清单
- 已准备 30+ 药材、20 个方剂、10 个测试样例
- 已接入本地模型目录 `C:\Users\Admin\Desktop\个人\zzp-7B`
- 当本机无法下载 `sentence-transformers` 模型时，会自动回退到本地关键词向量检索，保证索引和检索链路仍可运行

## 注意事项

- 本地 7B 模型在 CPU 上推理会比较慢，占用内存也较高
- 如果切回 OpenAI 兼容模式，未配置 LLM 环境变量时，单次校准和批量评估会报错
- 如果联网正常且本地已缓存嵌入模型，检索会优先使用 `sentence-transformers`；否则自动回退到离线关键词检索
- 首版数据以可运行演示为目标，不作为临床依据
- 所有医疗相关结果仅用于技术研究与项目展示
