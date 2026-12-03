#!/usr/bin/env bash
# 常用命令封装
set -euo pipefail
cd "$(dirname "$0")"
export ORT_LIB=${ORT_LIB:-$PWD/lib/ort/lib/libonnxruntime.so}
case "${1:-help}" in
  setup)  scripts/setup_env.sh ;;
  build-bin) go build -o bin/imgsrch ./cmd/imgsrch && go build -o bin/imgsrch-web ./cmd/imgsrch-web ;;
  build)  shift; go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch build "$@" ;;
  append) shift; go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch build --append "$@" ;;
  search) shift; go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch search "$@" ;;
  info)   go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch info ;;
  eval)   go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch eval ;;
  web)    go build -o bin/imgsrch-web ./cmd/imgsrch-web && ./bin/imgsrch-web ;;
  *) echo "用法: ./run.sh {setup|build-bin|build [输入...]|append [输入...]|search <图片>|info|eval|web}"; exit 1 ;;
esac
