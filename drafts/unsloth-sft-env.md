---
title: unsloth+SFT环境
createdAt: 2026-09-17
categories:
  - 工程实践
tags:
  - 模型微调
draft: false
slug: unsloth-sft-env
---

base容器：runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

torch 2.8 对应的 flash attention 2：

```bash
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
uv pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
```

torch 2.10 cu128 对应的 fla2：

下载地址：<https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl>

## **1. 环境搭建**

### **1.1 安装uv**

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 配置uv的cache路径
mkdir -p /workspace/envs /workspace/envs/uv-cache /workspace/envs/pythons
export UV_CACHE_DIR=/workspace/envs/uv-cache
export UV_PYTHON_INSTALL_DIR=/workspace/envs/pythons
```

### **1.2 创建虚拟环境**

```bash
# uv安装python 3.12
uv python install 3.12  # 会安装到UV_PYTHON_INSTALL_DIR中

# uv创建虚拟环境
uv venv --python 3.12 /workspace/envs/verl-py312-cu128-torch280

# 激活环境，安装torch
source /workspace/envs/verl-py312-cu128-torch280/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

### **1.3 verl安装**

```bash
git clone https://github.com/verl-project/verl && cd verl
uv pip install --no-deps -e .

# 安装megatron或者FSDP
# If you need to run with megatron
bash scripts/install_vllm_sglang_mcore.sh
# Or if you simply need to run with FSDP
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
```

### **1.4 安装必要的依赖**

```bash
# 安装flash-attn2
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
uv pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl

uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2
uv pip install transformers==5.5.0
uv pip install --no-build-isolation flash-linear-attention causal_conv1d==1.6.0
uv pip install --no-deps "apache-tvm-ffi==0.1.9" "tilelang==0.1.8"
uv pip install --no-deps --upgrade "torchao>=0.16.0"
```

## **bugs**

### **1. OSError: libz3.so: cannot open shared object file: No such file or directory**

```bash
sudo apt-get update
sudo apt-get install libz3-dev
```
