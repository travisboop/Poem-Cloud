"""用实际 HTTP 请求验证已安装网页和模型；测试进程退出时关闭服务。"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(url, data=None, streaming=False):
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if streaming:
        headers["Accept"] = "application/x-ndjson"
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8") if data is not None else None
    with urlopen(Request(url, data=payload, headers=headers), timeout=90) as response:
        return response.read().decode("utf-8")


def smoke_test(application):
    with tempfile.TemporaryDirectory(prefix="shiyun-check-") as temporary:
        log_path = Path(temporary) / "server.log"
        with log_path.open("wb") as log:
            server = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", str(application / "app.py"), "--port", "0", "--no-open"],
                cwd=application, stdout=log, stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + 90
            url = None
            while time.monotonic() < deadline:
                output = log_path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"http://127\.0\.0\.1:\d+/", output)
                if match:
                    url = match.group()
                    break
                if server.poll() is not None:
                    raise RuntimeError("网页服务启动失败：\n" + output)
                time.sleep(0.2)
            check(url is not None, "网页服务启动超时：\n" + output)
            status = json.loads(request(url + "api/status"))
            model = json.loads((application / "models/manifest.json").read_text(encoding="utf-8"))["shiyun.pt"]
            check(status.get("application") == "shiyun", "状态接口没有返回诗云应用身份。")
            check(status.get("model_sha256") == model["sha256"], "网页未加载发布的模型。")
            html = request(url)
            check("<title>诗云" in html and "__SHIYUN_CLOUD__" not in html, "网页中文编码或默认诗云加载失败。")
            generated = json.loads(request(url + "api/generate", {
                "rows": 2, "width": 3, "fixed": [[1, 2, "月"], [2, 3, "春"]], "seed": "17",
            }))
            lines = generated["poem"].splitlines()
            check(list(map(len, lines)) == [3, 3], "写诗接口未保留行数和字数。")
            check(lines[0][1] == "月" and lines[1][2] == "春", "写诗接口未保留指定字。")
            root = "春眠不觉晓\n处处闻啼鸟\n夜来风雨声\n花落知多少"
            events = [json.loads(line) for line in request(url + "api/grow", {
                "poem": root, "branching": "1", "depth": "1", "seed": "20261128",
            }, streaming=True).splitlines()]
            check(events[-1]["type"] == "complete", "诗云没有完成流式生成。")
            cloud = events[-1]["cloud"]
            check(len(cloud["nodes"]) >= 2, "诗云没有生成原诗的变体。")
            check(cloud["nodes"][0]["poem"] == root, "诗云未保留根诗。")
            port = url.split(":")[-1].rstrip("/")
            repeated = subprocess.run(
                [sys.executable, "-X", "utf8", str(application / "app.py"), "--port", port, "--no-open"],
                capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            check(repeated.returncode == 0 and "已经运行" in repeated.stdout,
                  "重复启动未复用现有应用：" + repeated.stdout + repeated.stderr)
            result = {"passed": True, "model_sha256": status["model_sha256"],
                      "poem": generated["poem"], "cloud_nodes": len(cloud["nodes"]),
                      "streaming": True, "repeat_launch": True}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return result
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1])
    smoke_test(parser.parse_args().app.resolve())
