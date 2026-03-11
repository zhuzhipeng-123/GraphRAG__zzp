# GraphRAG 环境配置说明

本文档用于说明如何在本机为 `graRAG` 项目准备运行环境。  
默认推荐使用 `conda`，同时提供 `venv + pip` 方案作为备用。

## 1. 环境要求

### 1.1 推荐版本

- 操作系统：Windows
- Python：`3.10`
- 环境管理：
  - 推荐：`conda`
  - 备用：`venv`

### 1.2 核心依赖

- `networkx`
- `numpy`
- `pandas`
- `matplotlib`
- `PyYAML`
- `faiss-cpu`
- `sentence-transformers`
- `transformers>=4.44`
- `torch`
- `openai`
- `pytest`

### 1.3 本地模型

当前项目默认使用本地 7B 模型：

```text
C:\Users\Admin\Desktop\个人\zzp-7B
```

该目录应至少包含以下文件：

- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `model.safetensors.index.json`
- `model-00001-of-00004.safetensors` 等权重文件

## 2. 推荐方案：conda

### 2.1 创建环境

在项目根目录执行：

```powershell
cd C:\Users\Admin\Desktop\个人\graRAG
conda env create -f environment.yml
conda activate grarag-py310
```

如果 `environment.yml` 方式失败，也可以手动创建：

```powershell
conda create -n grarag-py310 python=3.10 -y
conda activate grarag-py310
pip install -r requirements.txt
```

### 2.2 验证安装

```powershell
python --version
python -c "import networkx, numpy, yaml, torch, transformers; print('ok')"
```

### 2.3 配置项目运行路径

```powershell
$env:PYTHONPATH="C:\Users\Admin\Desktop\个人\graRAG\src"
```

## 3. 备用方案：venv + pip

### 3.1 创建虚拟环境

```powershell
cd C:\Users\Admin\Desktop\个人\graRAG
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2 验证安装

```powershell
python --version
python -c "import networkx, numpy, yaml, torch, transformers; print('ok')"
```

### 3.3 配置项目运行路径

```powershell
$env:PYTHONPATH="C:\Users\Admin\Desktop\个人\graRAG\src"
```

## 4. 项目配置说明

项目默认配置文件在：

```text
configs/config.yaml
```

当前默认 LLM 配置为本地模型：

```yaml
llm:
  backend: local_transformers
  local_model_path: C:/Users/Admin/Desktop/个人/zzp-7B
```

如果你想改回 OpenAI 兼容接口，可以改成：

```yaml
llm:
  backend: openai_compatible
```

并配置环境变量：

```powershell
$env:GRARAG_OPENAI_API_KEY="你的API Key"
$env:GRARAG_OPENAI_BASE_URL="https://api.openai.com/v1"
$env:GRARAG_OPENAI_MODEL="gpt-4o-mini"
```

## 5. 运行命令

环境准备完成后，在项目根目录执行：

### 5.1 构建知识图谱

```powershell
python -m grarag --config configs/config.yaml build-graph
```

### 5.2 构建向量索引

```powershell
python -m grarag --config configs/config.yaml build-index
```

### 5.3 单次校准

```powershell
python -m grarag --config configs/config.yaml calibrate --input scripts/sample_input.json --output outputs/sample_output.json
```

### 5.4 批量评估

```powershell
python -m grarag --config configs/config.yaml evaluate --output-dir outputs/evaluation
```

## 6. 常见问题

### 6.1 conda 创建环境失败

如果报 solver 相关错误，优先尝试：

```powershell
conda env create -f environment.yml --solver classic
```

如果仍然失败，改用手动创建：

```powershell
conda create -n grarag-py310 python=3.10 -y
conda activate grarag-py310
pip install -r requirements.txt
```

### 6.2 `sentence-transformers` 模型无法下载

如果本机无法访问 Hugging Face，项目会自动回退到离线关键词检索。  
这不会阻止项目运行，但检索效果会弱于真正的嵌入模型。

### 6.3 本地 7B 模型推理慢

这是正常现象，原因通常是：

- 使用 CPU 推理
- 模型体积较大
- Windows 本地 IO 和内存压力较大

如果你有 GPU，建议在支持 CUDA 的环境中运行。

### 6.4 `faiss` 写索引失败

项目代码已经兼容了 Windows 中文路径下的索引写入问题。  
如果仍然失败，优先检查：

- `outputs/index` 是否存在写权限
- 当前杀毒软件是否拦截
- 环境中的 `faiss-cpu` 是否安装正确

## 7. 建议的最短执行路径

如果你只想最快跑通项目，按下面顺序执行：

```powershell
cd C:\Users\Admin\Desktop\个人\graRAG
conda create -n grarag-py310 python=3.10 -y
conda activate grarag-py310
pip install -r requirements.txt
$env:PYTHONPATH="C:\Users\Admin\Desktop\个人\graRAG\src"
python -m grarag --config configs/config.yaml build-graph
python -m grarag --config configs/config.yaml build-index
python -m grarag --config configs/config.yaml calibrate --input scripts/sample_input.json --output outputs/sample_output.json
```
