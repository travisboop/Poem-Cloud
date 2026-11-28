#!/bin/sh
# macOS / Linux: curl -fsSL https://raw.githubusercontent.com/travisboop/Poem-Cloud/main/install.sh | sh
set -eu

main() {
    case "$(uname -s)" in
        Darwin) default_dir="$HOME/Library/Application Support/Shiyun" ;;
        Linux) default_dir="${XDG_DATA_HOME:-$HOME/.local/share}/shiyun" ;;
        *) printf '%s\n' '请在 macOS/Linux 终端运行；Windows 请使用 install.ps1。' >&2; exit 1 ;;
    esac
    case "$(uname -m)" in
        x86_64|aarch64|arm64) ;;
        *) printf '%s\n' '诗云需要 64 位 Intel/AMD 或 ARM 处理器。' >&2; exit 1 ;;
    esac
    SHIYUN_HOME="${SHIYUN_HOME:-$default_dir}"
    mkdir -p "$SHIYUN_HOME"
    SHIYUN_HOME="$(cd "$SHIYUN_HOME" && pwd)"
    export SHIYUN_HOME
    source_url="${SHIYUN_SOURCE_URL:-https://raw.githubusercontent.com/travisboop/Poem-Cloud/v1.0.0}"
    work="$(mktemp -d "${TMPDIR:-/tmp}/shiyun-install.XXXXXX")"
    trap 'rm -rf "$work"' EXIT
    trap 'exit 130' INT TERM

    fetch() {
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 --connect-timeout 20 -o "$2" "$1"
        elif command -v wget >/dev/null 2>&1; then
            wget --tries=3 --timeout=30 -O "$2" "$1"
        else
            printf '%s\n' '需要 curl 或 wget 下载运行环境。请用系统软件管理器安装其中一个后重试。' >&2
            exit 1
        fi
    }
    export UV_UNMANAGED_INSTALL="$SHIYUN_HOME/tools"
    export UV_PYTHON_INSTALL_DIR="$SHIYUN_HOME/python"
    export UV_CACHE_DIR="$SHIYUN_HOME/cache"
    export UV_NO_CONFIG=1
    SHIYUN_UV="$SHIYUN_HOME/tools/uv"
    export SHIYUN_UV
    if [ ! -x "$SHIYUN_UV" ]; then
        printf '%s\n' '正在安装诗云专用运行环境…'
        fetch 'https://astral.sh/uv/0.10.8/install.sh' "$work/uv-install.sh"
        sh "$work/uv-install.sh"
    fi
    "$SHIYUN_UV" python install 3.11 --no-bin --no-registry
    python_path="$("$SHIYUN_UV" python find --managed-python 3.11)"
    fetch "${source_url%/}/scripts/install.py" "$work/install.py"
    "$python_path" -X utf8 "$work/install.py" --source "$source_url" "$@"
}

# 把执行放在完整函数之后，避免管道下载中途停止时执行半个安装过程。
main "$@"
