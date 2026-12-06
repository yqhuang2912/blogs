---
title: LLM训练基础环境搭建
createdAt: 2026-10-19
categories:
  - 工程实践
tags:
  - 大模型
draft: false
slug: llm-training-env-setup
---

基础镜像
runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404

## 环境搭建
### 安装uv
```shell
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 配置uv的cache路径
mkdir -p /workspace/envs /workspace/envs/uv-cache /workspace/envs/pythons
export UV_CACHE_DIR=/workspace/envs/uv-cache
export UV_PYTHON_INSTALL_DIR=/workspace/envs/pythons
```
<!-- more -->

### 创建虚拟环境
```shell
# uv安装python 3.12
uv python install 3.12  # 会安装到UV_PYTHON_INSTALL_DIR中

# uv创建虚拟环境
uv venv --python 3.12 /workspace/envs/verl-py312-cu128-torch280
```

### 激活环境，安装torch
```shell
source /workspace/envs/verl-py312-cu128-torch280/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

### 安装必要的依赖
```shell
# 安装flash-attn2
# https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
uv pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl

uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2
uv pip install transformers==5.5.0
uv pip install --no-build-isolation flash-linear-attention causal_conv1d==1.6.0
uv pip install --no-deps "apache-tvm-ffi==0.1.9" "tilelang==0.1.8"
```

## Bugs
#### 1. OSError: libz3.so: cannot open shared object file: No such file or directory

解决办法：
```shell
sudo apt-get update
sudo apt-get install libz3-dev
```
