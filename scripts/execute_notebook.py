"""在独立内核自上而下执行最终 notebook，并导出带真实输出的阅读版。"""

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import re
import time

from ipykernel.kernelspec import install
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from traitlets.config import Config
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from bs4 import BeautifulSoup, NavigableString


MATH_PATTERN = re.compile(r"\$\$(.+?)\$\$|(?<!\\)\$(?!\$)(.+?)(?<!\\)\$(?!\$)", re.S)


@lru_cache(maxsize=512)
def equation_svg(equation, display):
    """离线渲染同一公式只做一次；行内公式按实际基线对齐。"""
    buffer = io.BytesIO()
    depth = math_to_image("$" + equation + "$", buffer, format="svg",
                          prop=FontProperties(size=16 if display else 11), color="#203e40")
    svg = buffer.getvalue().decode()
    svg = svg[svg.index("<svg"):]
    style = "max-width:100%;height:auto" if display else f"vertical-align:-{depth:.3f}pt;height:auto"
    return svg.replace("<svg ", f'<svg style="{style}" ', 1)


def offline_equations(document):
    """将 Markdown 的行内和独立公式统一转为 SVG，保留代码中的原文。"""
    soup = BeautifulSoup(document, "html.parser")
    for cell in soup.select(".jp-MarkdownCell"):
        for node in list(cell.find_all(string=True)):
            if any(parent.name in {"code", "pre", "script", "style", "svg"} for parent in node.parents):
                continue
            matches = list(MATH_PATTERN.finditer(str(node)))
            if not matches:
                continue
            cursor = 0
            for match in matches:
                node.insert_before(NavigableString(str(node)[cursor:match.start()]))
                display = match.group(1) is not None
                equation = (match.group(1) or match.group(2)).strip()
                rendered = soup.new_tag("span", attrs={
                    "class": "math-static" if display else "math-inline",
                    "role": "img", "aria-label": equation,
                })
                if display:
                    rendered["style"] = "display:block;margin:1.2em 0;text-align:center"
                rendered.append(BeautifulSoup(equation_svg(equation, display), "html.parser").svg)
                node.insert_before(rendered)
                cursor = match.end()
            node.insert_before(NavigableString(str(node)[cursor:]))
            node.extract()
    # 阅读版全部输出均为静态内容，不依赖外部 RequireJS/MathJax。
    for script in soup.select("script[src]"):
        if script["src"].startswith(("https://", "http://")):
            script.decompose()
    return str(soup)


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    path = root / "第四次作业_诗云.ipynb"
    notebook = nbformat.read(path, as_version=4)
    # 内核登记只放在本项目中，不修改用户全局 Jupyter 设置。
    prefix = root / ".runtime"
    install(prefix=str(prefix), kernel_name="shiyun", display_name="Python (诗云)")
    specifications = KernelSpecManager(kernel_dirs=[str(prefix / "share/jupyter/kernels")])
    manager = KernelManager(kernel_name="shiyun", kernel_spec_manager=specifications)
    client = NotebookClient(notebook, timeout=900, km=manager,
                            resources={"metadata": {"path": str(root)}})
    started = time.monotonic()
    client.execute()
    errors = [output for cell in notebook.cells if cell.cell_type == "code"
              for output in cell.get("outputs", []) if output.output_type == "error"]
    if errors:
        raise RuntimeError("notebook 中存在执行错误。")
    nbformat.write(notebook, path)
    configuration = Config()
    configuration.HTMLExporter.exclude_input_prompt = True
    configuration.HTMLExporter.exclude_output_prompt = True
    exporter = HTMLExporter(config=configuration, template_name="lab")
    document, _ = exporter.from_notebook_node(notebook)
    document = offline_equations(document)
    (root / "第四次作业_诗云_阅读版.html").write_text(document, encoding="utf-8")
    receipt = {"completed_at": datetime.now(timezone.utc).isoformat(), "python": sys.version,
               "seconds": time.monotonic() - started, "cells": len(notebook.cells),
               "executed_code_cells": sum(cell.cell_type == "code" and cell.execution_count is not None for cell in notebook.cells),
               "errors": len(errors), "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / "reports/notebook_execution.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
