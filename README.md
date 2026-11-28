# Poem Cloud · 诗云

基于约束感知的分层变分 RNN，实现中文诗歌生成、原诗变异和可重放的诗云。

- **按约束写诗**：指定行数、每行字数和任意位置的固定字，支持藏头诗及不等长诗行。
- **从原诗生成变体**：输入原诗和随机种子或矩阵，在保留部分原文的同时生成相近的新诗。
- **逐代生成诗云**：记录每首诗的父节点、生成参数和随机种子，浏览诗歌之间的谱系关系。

仓库包含源码、已执行的 Notebook、离线展示、训练记录和评估结果。已训练模型通过 GitHub Release 提供，一行安装会自动下载。

## 一行安装完整交互网页

**macOS / Linux：**

```sh
curl -fsSL https://raw.githubusercontent.com/travisboop/Poem-Cloud/main/install.sh | sh
```

**Windows（PowerShell）：**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/travisboop/Poem-Cloud/main/install.ps1 | iex"
```

自动安装独立运行环境、下载并校验模型，完成真实写诗测试后打开网页。无需预装 Python、Git 或 GPU；首次安装完成后可离线使用。支持 Apple/Intel Mac、x64/ARM64 Linux 和 Windows；Windows ARM 使用 x64 仿真。

运行时保留终端窗口，按 `Ctrl+C` 停止服务。下次运行安装目录中的「启动诗云」文件即可。安装位置、离线启动和故障处理见 [一行安装说明](docs/一行安装.md)。

## 阅读与体验

- [项目 Notebook](第四次作业_诗云.ipynb)：方法、实现、实际运行输出和评估，保留原课程作业文件名。
- [HTML 阅读版](第四次作业_诗云_阅读版.html)：下载后双击打开，离线阅读公式和图像。
- [诗云展示](诗云展示.html)：下载后在浏览器中打开，浏览默认 40 首诗及父子关系。
- [启动诗云.command](启动诗云.command)：Mac 双击启动本地模型，提供“写诗”和“生成诗云”两个入口。

## 文件结构

```text
app.py / web/          本地应用与网页
install.sh / .ps1      macOS、Linux、Windows 的一行安装入口
requirements-runtime.txt 网页推理依赖（不含训练与 notebook 工具）
shiyun/                模型、约束生成、诗云谱系
scripts/               数据准备、训练、评估、notebook 构建和校验
tests/                 现有模型与生成接口测试
configs/               初始配置及 effective/ 实际训练配置
notebooks/             notebook 方法正文的维护源
models/                模型导入说明、变异参数和权重校验清单
data/                  数据版本清单、词表和上游许可证
results/               训练曲线、测试结果、示例及图表
reports/               冻结身份、谱系重放和本次执行记录
docs/                  复现说明
```
