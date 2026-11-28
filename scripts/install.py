"""一行安装的共同实现；仅依赖 Python 标准库，运行时由 uv 配置。"""

from contextlib import contextmanager
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shlex
import shutil
import subprocess
import sys
import time
from urllib.request import Request, urlopen

VERSION = "1.0.0"
SOURCE_URL = "https://raw.githubusercontent.com/travisboop/Poem-Cloud/v1.0.0"
MODEL_URL = "https://github.com/travisboop/Poem-Cloud/releases/download/models-v1/shiyun.pt"
RUNTIME_FILES = (
    "app.py", "web/index.html", "results/demo_cloud.json", "models/manifest.json",
    "models/shiyun.mutation.json", "requirements-runtime.txt", "scripts/smoke_test.py",
    "shiyun/__init__.py", "shiyun/model.py", "shiyun/generate.py", "shiyun/cloud.py",
)


def default_home():
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "Shiyun"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Shiyun"
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "shiyun"


def fingerprint(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def matches(path, expected):
    return path.is_file() and fingerprint(path) == expected


def download(url, destination, expected=None):
    """校验完成后才替换文件；失败重试不会破坏已下载的有效文件。"""
    if expected and matches(destination, expected):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "Poem-Cloud-Installer/" + VERSION})
            with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if expected and not matches(temporary, expected):
                raise ValueError(f"下载校验失败：{destination.name}，文件大小或 SHA-256 不符。")
            temporary.replace(destination)
            return
        except (OSError, ValueError):
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != VERSION or set(manifest.get("files", {})) != set(RUNTIME_FILES):
        raise ValueError("安装清单与安装器版本不一致。请重新运行安装命令。")
    for name, item in manifest["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("安装清单包含无效路径。")
        if set(item) != {"bytes", "sha256"} or not isinstance(item["bytes"], int):
            raise ValueError("安装清单中的文件校验信息无效。")
    return manifest


@contextmanager
def installation_lock(home):
    """操作系统文件锁随进程退出释放，断电后也不留下过期锁。"""
    with (home / "install.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("另一个诗云安装正在运行，请等待该安装结束。") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def run(*arguments, **kwargs):
    subprocess.run([str(arg) for arg in arguments], check=True, **kwargs)


def write_launchers(home, python, application):
    # Python 入口使用绝对路径，支持中文/空格目录，也不依赖调用者的工作目录。
    launch = home / "launch.py"
    launch.write_text(
        "import subprocess, sys\n"
        + "try:\n"
        + f"    raise SystemExit(subprocess.call([{str(python)!r}, '-X', 'utf8', 'app.py', *sys.argv[1:]], cwd={str(application)!r}))\n"
        + "except KeyboardInterrupt:\n    pass\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":
        shortcut = home / "启动诗云.cmd"
        # 百分号在批处理里需要转义；禁用 delayed expansion 保留路径中的感叹号。
        interpreter = str(python).replace("%", "%%")
        text = ('@echo off\r\nsetlocal DisableDelayedExpansion\r\nchcp 65001 >nul\r\n'
                f'"{interpreter}" -X utf8 "%~dp0launch.py" %*\r\n'
                'set "shiyun_result=%errorlevel%"\r\n'
                'if not "%shiyun_result%"=="0" pause\r\n'
                'exit /b %shiyun_result%\r\n')
        shortcut.write_bytes(text.encode("utf-8"))
    else:
        shortcut = home / ("启动诗云.command" if sys.platform == "darwin" else "启动诗云.sh")
        shortcut.write_text(
            "#!/bin/sh\nexec " + shlex.quote(str(python)) + " -X utf8 "
            + shlex.quote(str(launch)) + ' "$@"\n', encoding="utf-8",
        )
        shortcut.chmod(0o755)
    return shortcut


def install(home, uv, source, model_url):
    system, machine = platform.system(), platform.machine().lower()
    if system not in {"Darwin", "Linux", "Windows"} or machine not in {"arm64", "aarch64", "x86_64", "amd64"}:
        raise RuntimeError(f"当前运行时不受支持：{system} {machine}。需要 64 位 macOS、Linux 或 Windows。")
    if system == "Linux" and platform.libc_ver()[0] != "glibc":
        raise RuntimeError("Linux 需要使用 glibc 的发行版，例如 Ubuntu、Debian 或 Fedora。")
    home.mkdir(parents=True, exist_ok=True)
    with installation_lock(home):
        application = home / "releases" / VERSION
        application.mkdir(parents=True, exist_ok=True)
        manifest_path = application / "install-manifest.json"
        print("[1/4] 下载并校验网页与模型", flush=True)
        download(source + "/install-manifest.json", manifest_path)
        manifest = read_manifest(manifest_path)
        for name, expected in manifest["files"].items():
            download(source + "/" + name, application / name, expected)
        model = json.loads((application / "models/manifest.json").read_text(encoding="utf-8"))["shiyun.pt"]
        download(model_url, application / "models/shiyun.pt", model)

        print("[2/4] 安装独立的 CPU 推理环境", flush=True)
        environment = application / ".venv"
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if not python.is_file():
            run(uv, "venv", "--no-config", "--python", sys.executable, environment)
        # uv 按平台选择 CPU wheel；Mac 自动使用 PyPI 中的原生 wheel。
        run(uv, "pip", "install", "--no-config", "--python", python, "--only-binary", ":all:",
            "--torch-backend", "cpu", "-r", application / "requirements-runtime.txt")
        print("[3/4] 实测网页、写诗、诗云生成和重复启动", flush=True)
        run(python, "-X", "utf8", application / "scripts/smoke_test.py", "--app", application)
        print("[4/4] 创建离线启动入口", flush=True)
        shortcut = write_launchers(home, python, application)
        (home / "installation.json").write_text(json.dumps({
            "version": VERSION, "application": str(application), "python": str(python),
            "launcher": str(shortcut), "model_sha256": model["sha256"],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return python, application, shortcut


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=os.environ.get("SHIYUN_HOME", default_home()))
    parser.add_argument("--uv", default=os.environ.get("SHIYUN_UV", shutil.which("uv")))
    parser.add_argument("--source", default=os.environ.get("SHIYUN_SOURCE_URL", SOURCE_URL))
    parser.add_argument("--model-url", default=os.environ.get("SHIYUN_MODEL_URL", MODEL_URL))
    parser.add_argument("--no-start", action="store_true", default=os.environ.get("SHIYUN_NO_START") == "1")
    parser.add_argument("--no-open", action="store_true", default=os.environ.get("SHIYUN_NO_OPEN") == "1")
    args = parser.parse_args()
    if not args.uv:
        parser.error("未找到 uv。请使用 README 中的一行安装命令。")
    home = args.home.expanduser().resolve()
    try:
        python, application, shortcut = install(home, args.uv, args.source.rstrip("/"), args.model_url)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"诗云安装未完成：{error}\n修复网络或磁盘问题后重新运行同一命令，即可复用已下载文件。\n")
    print(f"\n诗云安装完成。\n下次离线启动：{shortcut}\n", flush=True)
    if not args.no_start:
        print("保留此终端窗口；按 Ctrl+C 停止诗云。", flush=True)
        arguments = [str(python), "-X", "utf8", str(application / "app.py")]
        if args.no_open:
            arguments.append("--no-open")
        try:
            return subprocess.call(arguments)
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
