"""只监听本机的诗云交互应用，无前端依赖、无外部模型 API。"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlparse
from urllib.request import urlopen
import webbrowser

from shiyun.generate import PoemGenerator
from shiyun.cloud import grow_cloud, poem_id

ROOT = Path(__file__).resolve().parent


def integer(value, label, minimum=0):
    """接收十进制字符串，避免浏览器丢失大整数种子的精度。"""
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        value = int(value)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}必须为不小于 {minimum} 的整数。")
    return value


def existing_application(url, checkpoint, device):
    """重复双击启动时复用同一模型的本地应用，不启动第二个占用端口的进程。"""
    try:
        with urlopen(url + "api/status", timeout=2) as response:
            info = json.load(response)
    except (OSError, ValueError):
        return False
    if not isinstance(info, dict):
        return False
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    return (info.get("application") == "shiyun" and info.get("model_sha256") == digest
            and info.get("device") == device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "models/shiyun.pt"))
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口必须在 0 到 65535 之间（0 表示自动选择空闲端口）。")
    if not Path(args.checkpoint).is_file():
        parser.exit(1, "缺少模型权重。请先运行仓库 README 中的一行安装命令。\n")
    url = f"http://127.0.0.1:{args.port}/"
    if args.port and existing_application(url, args.checkpoint, args.device):
        print(f"诗云已经运行，打开现有应用：{url}", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        return
    generator = PoemGenerator.load(args.checkpoint, args.device)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data, content_type="application/json; charset=utf-8"):
            encoded = json.dumps(data, ensure_ascii=False).encode() if isinstance(data, (dict, list)) else data
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def send_event(self, event):
            if not self.streaming:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.streaming = True
                self.close_connection = True
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/":
                cloud = json.loads((ROOT / "results/demo_cloud.json").read_text(encoding="utf-8"))
                payload = json.dumps(cloud, ensure_ascii=False).replace("</", "<\\/")
                html = (ROOT / "web/index.html").read_text(encoding="utf-8").replace("__SHIYUN_CLOUD__", payload)
                self.respond(200, html.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.respond(200, {"application": "shiyun", "model_sha256": generator.model_sha256,
                                   "device": str(generator.device)})
            else:
                self.respond(404, {"error": "没有找到该内容。"})

        def do_POST(self):
            self.streaming = False
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc not in {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}:
                self.respond(403, {"error": "只接受本地诗云页面的请求。"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("请求过大或为空。")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("请求内容必须为 JSON 对象。")
                with lock:
                    if self.path == "/api/generate":
                        fixed = {(int(row), int(col)): character for row, col, character in data.get("fixed", [])}
                        rows = integer(data.get("rows", 4), "行数", 1)
                        width = integer(data.get("width", 5), "每行字数", 1)
                        if rows * width > 512:
                            raise ValueError("整首诗最多 512 字，请调整行数或每行字数。")
                        seed = integer(data.get("seed", secrets.randbelow(2**53)), "种子")
                        result = generator.generate_details(rows, width, fixed, seed)
                        result["id"] = poem_id(result["poem"])
                    elif self.path == "/api/grow":
                        streaming = "application/x-ndjson" in self.headers.get("Accept", "")
                        result = grow_cloud(
                            generator, data["poem"],
                            branching=integer(data.get("branching", 2), "分支数", 1),
                            depth=integer(data.get("depth", 3), "代数"),
                            seed=integer(data.get("seed", 0), "种子"),
                            on_event=self.send_event if streaming else None,
                        )
                        if streaming:
                            self.send_event({"type": "complete", "cloud": result})
                            return
                    else:
                        self.respond(404, {"error": "未知操作。"})
                        return
                self.respond(200, result)
            except (BrokenPipeError, ConnectionResetError):
                # 浏览器停止或关闭页面后，在下一次进度写出时结束生成。
                return
            except (ValueError, KeyError, TypeError, RuntimeError) as error:
                if self.streaming:
                    self.send_event({"type": "error", "error": str(error)})
                else:
                    self.respond(400, {"error": str(error)})

        def log_message(self, message, *values):
            print(message % values, flush=True)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as error:
        parser.exit(1, f"诗云未能启动：{error}。请检查 {args.port} 端口是否被其他应用使用。\n")
    args.port = server.server_port
    url = f"http://127.0.0.1:{args.port}/"
    print(f"诗云已启动：{url}", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
