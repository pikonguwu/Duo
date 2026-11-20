#!/usr/bin/env bash
# 用法: ./run.sh configs/<name>.yaml [--mode offline|dry|engage] [--duration 秒] [--device cpu|cuda] [--print]
# Python 解释器取配置文件里的 `python:` 一行。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
CFG=${1:?usage: ./run.sh configs/<name>.yaml [--mode offline|dry|engage] [--duration N]}
PY=$(awk '/^python:/{print $2}' "$CFG")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "${PY:?no python: line in $CFG}" infer.py "$@"
