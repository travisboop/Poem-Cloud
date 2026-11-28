#!/bin/zsh
# 使用本目录的环境，或整理目录中的共享环境；复制到其他电脑后可独立安装。
set -e
cd -- "$(dirname -- "$0")"
if [[ ! -f models/shiyun.pt ]]; then
  print "缺少 models/shiyun.pt，请按 models/README.md 导入模型后再启动。"
  read "?按回车关闭窗口"
  exit 1
fi
runtime=""
for candidate in .venv/bin/python ../.venv/bin/python; do
  if [[ -x "$candidate" ]]; then
    runtime="$candidate"
    break
  fi
done
if [[ -z "$runtime" ]]; then
  interpreter=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; raise SystemExit(not ((3, 11) <= sys.version_info[:2] <= (3, 12)))'; then
        interpreter="$candidate"
        break
      fi
    fi
  done
  if [[ -z "$interpreter" ]]; then
    print "请先安装 Python 3.11 或 3.12，再双击此文件。"
    read "?按回车关闭窗口"
    exit 1
  fi
  "$interpreter" -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  runtime=.venv/bin/python
fi
exec "$runtime" app.py "$@"
