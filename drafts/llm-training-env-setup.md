---
title: "LLM训练基础环境搭建"
createdAt: 2026-10-19
categories:
  - 工程实践
tags:
  - 大模型
slug: llm-training-env-setup
---

基础镜像
runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404


```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env      # 或者重开一个 shell
uv --version

uv init --python 3.12 --name diffusion
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

uv pip install --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2
uv pip install transformers==5.5.0
uv pip install --no-build-isolation flash-linear-attention causal_conv1d==1.6.0
uv pip install --no-deps "apache-tvm-ffi==0.1.9" "tilelang==0.1.8"
uv pip install --no-deps --upgrade "torchao>=0.16.0"



# https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

uv pip install flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl 
```
