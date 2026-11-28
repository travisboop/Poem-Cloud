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

## 从源码运行

需要 Python 3.11 或 3.12。先取得项目并安装依赖：

```sh
git clone https://github.com/travisboop/Poem-Cloud.git
cd Poem-Cloud
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 则运行：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

从 [模型 Release](https://github.com/travisboop/Poem-Cloud/releases/tag/models-v1) 下载 `shiyun.pt` 放入 `models/`，按 [模型说明](models/README.md) 校验后启动：

```sh
python app.py
```

浏览器打开 [本地应用](http://127.0.0.1:18765/)。离线展示页中的生成按钮会跳转到本地应用，因此生成新诗前需启动应用。重复启动会复用同一模型的现有应用。

## Python 接口

```python
import numpy as np
from shiyun.generate import PoemGenerator

generator = PoemGenerator.load("models/shiyun.pt")
poem = "春眠不觉晓\n处处闻啼鸟\n夜来风雨声\n花落知多少"
child = generator.mutate(poem, 20261128)
noise = np.random.default_rng(20261128).standard_normal((5, 64))
assert child == generator.mutate(poem, noise)
print(child)
```

四行诗对应 5×64 的矩阵：第一行控制全诗，其余行分别控制诗行。相同权重、参数、软件和设备环境下可重放。不同设备的浮点排序可能改变输出。

```python
fixed = {(1, 1): "新", (2, 1): "年", (3, 1): "快", (4, 1): "乐"}
print(generator.generate(rows=4, width=5, fixed=fixed, seed=47))
```

位置从 1 开始。各行可以不等长，单首诗最多 512 字。诗云默认不设分支数、代数和节点数上限，可停止并保留页面中的已生成结果。去重和质量筛选决定实际分支数。

## 实验结果

唐宋诗清洗后保留 256,669 首，划分为训练 230,837、验证 12,948、测试 12,884 首。词表 7,778 项只来自训练集。四个模型使用相同的 519,414 个测试字符进行下一字预测。

| 模型 | 参数量 | 训练轮数 | 测试 NLL | 测试 PPL |
|---|---:|---:|---:|---:|
| 单层 RNN | 1,525,986 | 60 | 5.8724 | 355.11 |
| 双层 LSTM | 3,916,130 | 80 | 5.4541 | 233.71 |
| 诗云写作底座 | 7,798,054 | 80 | 5.3815 | 217.34 |
| 诗云联合模型 | 7,798,054 | 底座上再训练 60 | 5.4447 | 231.53 |

联合模型获得原诗变异能力，语言困惑度高于写作底座。24 首测试诗的变体均不同于原诗，平均改动 16.85% 的自由字位，平均编码余弦为 0.9594。默认诗云各代为 1、3、9、27 首，共 40 个节点，39 条父子边已有完整重放记录。原始指标见 [results/](results/)，复现步骤见 [复现说明](docs/复现说明.md)。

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

## 测试与复现

安装依赖后，可运行接口、模型机制和诗云测试，无需预训练权重：

```sh
python -m unittest discover -s tests -v
python scripts/verify_files.py
```

数据准备、完整训练、重新评估及 Notebook 构建见 [复现说明](docs/复现说明.md)。`requirements-lock-macos.txt` 保存原 macOS 运行环境的依赖快照，跨平台安装使用 `requirements.txt`。

正文修改应同步到 `notebooks/` 或 `scripts/build_notebook.py`，再重建 Notebook。模型和算法的实现以 `shiyun/` 为准。`FILE_MANIFEST.json` 记录本次发布文件的大小和 SHA-256。

## 来源

课程基础来自教师的 `Chapter_7.2_RNN.ipynb`、`Chapter_7.3_LSTM.ipynb`。语料来自 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)，固定版本为 `b8594f81a89752241442f2ce267d6f66f96704ee`，上游 MIT 许可证保留于 [data/raw/LICENSE](data/raw/LICENSE)。

相关方法文献：[Bowman 等的 RNN 变分生成](https://arxiv.org/abs/1511.06349)、[诗歌条件变分生成](https://aclanthology.org/D18-1423/)、[原型编辑生成](https://arxiv.org/abs/1709.08878)。
