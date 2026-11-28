"""从实际源码与实验记录构建作业 notebook，避免手抄代码和虚构输出。"""

import ast
import hashlib
import io
import json
import re
from pathlib import Path
import textwrap
import tokenize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

ROOT = Path(__file__).resolve().parents[1]


def notebook_prose(text):
    """正文中的相连成分已手工使用逗号，其余独立陈述统一使用句号。"""
    return text.replace("；", "。")


def is_prose_literal(value):
    return isinstance(value, str) and (re.search(r"[\u4e00-\u9fff]", value)
                                      or value.startswith("NumPy PCG64/default_rng"))


def notebook_code(source):
    """修改展示代码的文字标点，正则中的分隔字符以等价转义保留。"""
    output = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        value = token.string
        if "；" in value or ";" in value:
            if token.type == tokenize.COMMENT:
                value = notebook_prose(value).replace(";", ",")
            elif token.type == tokenize.STRING:
                literal = ast.literal_eval(value)
                if is_prose_literal(literal):
                    value = notebook_prose(value).replace(";", ",")
                else:
                    value = repr(literal).replace("；", r"\uff1b").replace(";", r"\u003b")
            else:
                raise ValueError("发现需要单独处理的代码分号。")
        output.append(token._replace(string=value))
    formatted = tokenize.untokenize(output)

    class NormalizeProse(ast.NodeTransformer):
        def visit_Constant(self, node):
            if is_prose_literal(node.value):
                node.value = notebook_prose(node.value).replace(";", ",")
            return node

    def program(text):
        return ast.dump(NormalizeProse().visit(ast.parse(text)), include_attributes=False)

    assert program(source) == program(formatted), "文字排版改变了代码运算或协议字符串。"
    assert "；" not in formatted and ";" not in formatted
    return formatted


def records(name):
    return [json.loads(line) for line in (ROOT / f"results/{name}/history.jsonl").read_text().splitlines()]


def source_without_entry(path):
    """保留函数的实际源码，只移除脚本入口，防止生成 notebook 时启动训练。"""
    source = (ROOT / path).read_text()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if isinstance(node, ast.If) and "__name__" in ast.get_source_segment(source, node.test):
            del lines[node.lineno - 1:node.end_lineno]
    return "".join(lines)


def explained_source(path, source=None):
    """只增加教学注释；用 AST 验证其与实际运行源码在语义上完全一致。"""
    source = (ROOT / path).read_text() if source is None else source
    annotations = json.loads((ROOT / "scripts/notebook_annotations.json").read_text()).get(path, {})
    output = []
    for line in source.splitlines():
        note = annotations.get(line.strip())
        if note and not (output and output[-1].lstrip().startswith("#")):
            output.append(line[:len(line) - len(line.lstrip())] + "# " + notebook_prose(note))
        output.append(line)
    explained = "\n".join(output)
    assert ast.dump(ast.parse(source), include_attributes=False) == ast.dump(ast.parse(explained), include_attributes=False)
    return explained


def method_sections(name):
    """从方法正文生成各小节，Notebook 与重建脚本共用同一份说明。"""
    source = (ROOT / "notebooks" / name).read_text(encoding="utf-8")
    return [part.strip() for part in re.split(r"(?m)(?=^### )", source) if part.strip()]


def main():
    # 缺少任一最终实测文件就失败，不用占位数字生成可提交版本。
    reports = {name: json.loads((ROOT / f"results/evaluation_{name}.json").read_text()) for name in ["rnn", "lstm", "shiyun_base", "shiyun"]}
    cloud = json.loads((ROOT / "results/demo_cloud.json").read_text())
    frozen = json.loads((ROOT / "reports/frozen_models.json").read_text())
    for name, report in reports.items():
        assert report["split"] == "test", f"{name} 不是测试集报告"
        assert report["sha256"] == frozen["models"][name]["sha256"], f"{name} 模型身份不符"
        assert hashlib.sha256((ROOT / frozen["models"][name]["path"]).read_bytes()).hexdigest() == report["sha256"]
        assert all(key in report["language"] for key in ["nll", "ppl", "accuracy", "characters"])
    assert reports["shiyun"]["mutation_config"] == frozen["mutation"]
    assert hashlib.sha256((ROOT / "data/corpus_manifest.json").read_bytes()).hexdigest() == frozen["data_manifest_sha256"]
    for stage in ["rnn", "lstm", "shiyun_base", "shiyun_joint"]:
        actual = json.loads((ROOT / f"results/{stage}/run.json").read_text())["config"]
        assert json.loads((ROOT / f"configs/effective/{stage}.json").read_text()) == actual
    data = json.loads((ROOT / "data/corpus_manifest.json").read_text())["statistics"]
    figures = ROOT / "results/figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, label, color in [("rnn", "Single-layer RNN", "#b89d7b"), ("lstm", "2-layer LSTM", "#75989a"), ("shiyun_base", "Shiyun writing backbone", "#234b4b")]:
        history = records(name)
        axes[0].plot([row["epoch"] for row in history], [row["valid"]["nll"] for row in history], label=label, color=color)
    joint = records("shiyun_joint")
    axes[1].plot([row["epoch"] for row in joint], [row["valid"]["nll"] for row in joint], label="Language NLL (no source poem)", color="#234b4b")
    axes[1].plot([row["epoch"] for row in joint], [row["reconstruction_valid_subset"]["nll"] for row in joint], label="Reconstruction NLL (source provided)", color="#b88145")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Validation NLL / character")
        axis.grid(alpha=0.15)
        axis.legend(fontsize=8)
    axes[0].set_title("Writing-stage validation")
    axes[1].set_title("Joint-stage objectives, reported separately")
    fig.tight_layout()
    fig.savefig(figures / "training_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    labels = ["Single-layer\nRNN", "2-layer\nLSTM", "Shiyun\nwriting", "Shiyun\njoint"]
    values = [reports[name]["language"]["nll"] for name in reports]
    axes[0].bar(labels, values, color=["#b89d7b", "#75989a", "#739581", "#234b4b"])
    axes[0].set_ylabel("Test NLL / character (lower is better)")
    depths = cloud["statistics"]["per_depth"]
    axes[1].bar(list(depths), list(depths.values()), color="#739581")
    axes[1].set_xlabel("Generation depth")
    axes[1].set_ylabel("Actual unique poems")
    fig.tight_layout()
    fig.savefig(figures / "results_and_cloud.png", dpi=180)
    plt.close(fig)
    nb = nbformat.v4.new_notebook()
    cells = []
    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(notebook_prose(textwrap.dedent(text).strip()).replace(";", ",")))
    def code(text):
        source = notebook_code(textwrap.dedent(text).strip())
        annotated = explained_source("notebook", source)
        assert "；" not in annotated and ";" not in annotated
        cells.append(nbformat.v4.new_code_cell(annotated))
    md('# HAVEN Poem: 无限生长的诗云\n\n刘慈欣在短篇小说《诗云》中，**诗云**是一片**由海量诗歌组成的银色旋涡星云**：\n- 直径约一百个天文单位，外形像银河系。空心地球位于它的边缘，轨道偏离星云平面，因此人们能斜着看到它的正面。它铺满了整个南半球天空。\n- 它本身不发光，由宇宙射线激发出银光，亮到能照出人影。彩色光晕在其中游动，原文形容为“好像是潜行在诗云中的发光巨鲸”。射线增强时，满天浮现细碎光斑，宛如在水下仰望月光照耀的海面。\n- 旋臂之间偶尔露出星空。旋臂边缘则像巨大的积雨云，隆起、变形，泛着幽暗银光，带有梦境般的感觉。\n\n外星高等生命用量子计算机算出了所有诗。\n\n我没有量子计算机，但我有RNN，我还有VAE。\n\n这里，我提出**HAVEN(Constraint-Aware Hierarchical Variational Recurrent Neural Network)**，一种约束感知的分层变分 RNN，实现以下能力：\n\n1. 规定任意行数、任意行的字数、任意位置的字，生成一篇中文古诗。\n2. 输入任意一首古诗+随机种子，生成一篇新的、与原诗相似的新诗，且该过程能无限迭代，形成诗云。\n\n**阅读与运行：** 本目录中的 HTML 可直接阅读。重新执行本 notebook 需先安装 `requirements.txt` 并准备 `models/shiyun.pt`，见 `models/README.md`。默认读取已完成的训练记录。完整训练语料的恢复方式见 `data/README.md`。')
    code(r"""
    from pathlib import Path  # 用相对项目位置运行，避免依赖某台机器的绝对路径。
    import sys
    import os
    import json
    import hashlib
    PROJECT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "shiyun/model.py").exists())
    os.chdir(PROJECT)  # 统一数据、配置和权重的相对路径。
    sys.path.insert(0, str(PROJECT))
    from IPython.display import display, Markdown, Image, HTML
    print("项目文件已就绪。")
    """)
    md(f"""
    ## 1. DATA

    数据来自固定版本的 [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry/tree/{data['revision']})。保留原始句界，繁体转简体。排除损坏文本、不等长诗及本次训练范围外的诗。按完整诗文去重。

    原始 **{data['counts']['raw_records']:,}** 条记录，保留 **{sum(v['poems'] for v in data['splits'].values()):,}** 首。训练集 **{data['splits']['train']['poems']:,}** 首、验证集 **{data['splits']['valid']['poems']:,}** 首、测试集 **{data['splits']['test']['poems']:,}** 首。词表 **{data['vocab_size']:,}** 项，只使用训练集构建。

    同长度的诗放入同一批，不需要大量 PAD。输入为前移一字的序列，目标为当前位置的真实字。
    """)
    code(r"""
    statistics = json.loads(Path("data/corpus_manifest.json").read_text())["statistics"]
    for split, item in statistics["splits"].items():  # 分别显示三个互不混用的数据集合。
        print(split, "诗数=", item["poems"], "真实字符=", item["characters"], "未登录字比例=", round(item["unknown_rate"], 6))
    vocabulary = json.loads(Path("data/vocab.json").read_text())  # 保留与权重完全相同的字典顺序。
    print("字典前 20 项：", vocabulary[:20])
    """)
    model_sections = method_sections("method.md")
    md(model_sections[0])
    code('display(Image(filename="results/figures/architecture_method.png"))  # (a) 潜变量编辑，(b) 共享写作网络，(c) 联合训练，(d) 诗云构建。')
    md((ROOT / "notebooks/architecture_caption.md").read_text(encoding="utf-8"))
    for section in model_sections[1:]:
        md(section)
    code(explained_source("shiyun/model.py"))
    for section in method_sections("training.md"):
        md(section)
    code(r"""
    # 训练脚本的原始路径供源码中的快照与哈希函数使用。
    __file__ = str(PROJECT / "scripts/train.py")
    """)
    training_source = source_without_entry("scripts/train.py")
    # 保留本 notebook 上一个单元定义的模型，避免被同名包导入覆盖。
    training_source = "\n".join(line for line in training_source.splitlines()
                                if not line.startswith("from shiyun.model import"))
    code(explained_source("scripts/train.py", training_source))
    code(r"""
    import subprocess
    RUN_FULL_TRAIN = False  # 改为 True 才重跑项目源码中的训练；默认读取已经实测完成的结果。
    if RUN_FULL_TRAIN:
        data_dir = Path(os.environ.get("SHIYUN_DATA", "data"))
        if not all((data_dir / f"{split}.npz").is_file() for split in ["train", "valid", "test"]):
            raise FileNotFoundError("请按 data/README.md 准备完整语料，或用 SHIYUN_DATA 指定语料目录。")
        for stage in ["rnn", "lstm", "shiyun_base", "shiyun_joint"]:
            command = [sys.executable, "scripts/train.py", "--data", str(data_dir), "--config", f"configs/effective/{stage}.json", "--output", f"results/reproduced_{stage}"]
            if stage == "shiyun_joint":
                command += ["--initialize", "results/reproduced_shiyun_base/best.pt"]
            subprocess.run(command, check=True)  # 失败立即报错，不把缺少的结果当成成功。
    else:
        print("加载已完成的真实训练记录；重跑指令已在本单元给出。")
    display(Image(filename="results/figures/training_curves.png"))
    """)
    for section in method_sections("decoding.md"):
        md(section)
    md(r"""
    **验证集校准。** 先在真实样例中检查原诗与变体，再选择扰动强度。8 首验证诗各用 6 个种子，比较 0.20、0.35、0.50、0.65 四档行级强度；优先选满足多样性、改字幅度和内容关联条件的最小强度。稀疏编辑使用相同的矩阵分配位置，没有增加隐藏随机源。

    自由作诗另外使用带种子的 Gumbel 扰动，温度为 0.9，以减少只选高频套句的情况。原诗变异保持确定性束搜索。展示诗的全部采样候选和选定种子保存在结果目录中。
    """)
    code(r"""
    calibration = json.loads(Path("results/validation_noise_grid_sparse.json").read_text())
    for candidate in calibration["candidates"]:
        summary = candidate["summary"]
        print("行级强度", candidate["mutation"]["line_strength"],
              "不同输出比例", round(summary["unique_fraction"], 3),
              "改字率", round(summary["mean_edit_ratio"], 3),
              "编码相似度", round(summary["mean_similarity"], 3),
              "合格", candidate["eligible"])
    print("选定参数：", calibration["selected"])
    """)
    generation_source = (ROOT / "shiyun/generate.py").read_text()
    generation_source = "\n".join(line for line in generation_source.splitlines() if not line.startswith("from .model import"))
    code(explained_source("shiyun/generate.py", generation_source))
    code(r"""
    generator = PoemGenerator.load("models/shiyun.pt", device="cpu")  # 展示阶段可在普通电脑上运行。
    assert type(generator.model) is ShiyunModel  # 实际加载本 notebook 中展示的模型定义。
    frozen = json.loads(Path("reports/frozen_models.json").read_text())
    assert generator.model_sha256 == frozen["models"]["shiyun"]["sha256"]  # 确保展示的就是测试时冻结的模型。
    print("模型 SHA-256：", generator.model_sha256)
    print("参数量：", sum(parameter.numel() for parameter in generator.model.parameters()))
    """)
    md('## 5. Eample 1：藏头诗\n\n下面固定四行第一个字为“新、年、快、乐”，其余字由训练后的模型生成。')
    selected_seed = json.loads((ROOT / "results/demo_root.json").read_text())["seed"]
    code(f"""
    heads = {{(row + 1, 1): char for row, char in enumerate("新年快乐")}}  # 位置使用从 1 开始的坐标。
    acrostic = generator.generate(rows=4, width=5, fixed=heads, seed={selected_seed})
    print(acrostic)
    assert list(map(len, acrostic.splitlines())) == [5, 5, 5, 5]  # 每行严格五字。
    assert "".join(line[0] for line in acrostic.splitlines()) == "新年快乐"  # 四个诗头严格满足要求。
    """)
    code(r"""
    # 指定字可以位于诗中或诗尾；各行字数也可以不同。
    arbitrary = generator.generate(rows=3, width=[3, 5, 4], fixed={(1, 2): "月", (2, 5): "山", (3, 1): "春"}, seed=23)
    print(arbitrary)
    """)
    md('## 6. Eample 2：两个输入生成新诗，并验证重放\n\n将上一首生成诗作为父诗。先绑定藏头模板，随后 `mutate` 只需原诗和种子/矩阵两个输入。整数种子与它生成的矩阵应得到完全相同的新诗。')
    code(r"""
    import numpy as np
    generator.fixed = heads  # 后代继续保留四个诗头。
    noise = np.random.default_rng(117).standard_normal((5, 64))  # 四行诗对应五行潜变量。
    child = generator.mutate(acrostic, noise)
    repeat = generator.mutate(acrostic, noise)
    from_seed = generator.mutate(acrostic, 117)
    assert child == repeat == from_seed  # 同一矩阵可重放，种子与矩阵接口等价。
    assert child != acrostic  # 至少一个自由位置发生改变。
    assert "".join(line[0] for line in child.splitlines()) == "新年快乐"
    print("父诗：\n" + acrostic)
    print("\n子诗：\n" + child)
    """)
    md('## 7. Eample 3：诗云构建\n\n每个节点尝试产生多个子节点，保存父节点、种子或完整矩阵、模型哈希和变异配置。重复诗不再加入。相似度过低或重复词过多的候选会被丢弃。\n\n无筛选、每个节点恰好 b 个孩子时，第 d 代为 b 的 d 次方。实际数量以通过筛选的不同诗为准。默认不设节点上限，需要限制规模时可显式传入 max_nodes。')
    cloud_source = (ROOT / "shiyun/cloud.py").read_text()
    code(explained_source("shiyun/cloud.py", "\n".join(line for line in cloud_source.splitlines() if not line.startswith("from .generate import"))))
    code(r"""
    cloud = json.loads(Path("results/demo_cloud.json").read_text())  # 载入真实生成并保存的谱系。
    replay = json.loads(Path("reports/cloud_replay.json").read_text())
    print("各代真实诗数：", cloud["statistics"]["per_depth"])
    print("谱系重放：", replay["exact_matches"], "/", replay["edges"], "条边完全一致")
    display(Markdown("交互浏览：[打开诗云展示](诗云展示.html)。重新生成可运行 `python app.py`。"))
    display(Image(filename="results/figures/results_and_cloud.png"))
    """)
    md('## 8. Eval\n\n模型与变异参数冻结后才评估测试集。下表的 NLL、PPL、准确率均为**没有原诗输入**的下一字预测，真实目标来自测试语料。基线采用相同数据划分与词表。')
    code(r"""
    evaluations = {name: json.loads(Path(f"results/evaluation_{name}.json").read_text()) for name in ["rnn", "lstm", "shiyun_base", "shiyun"]}
    table = "|模型|测试 NLL|测试 PPL|真实字准确率|\n|---|---:|---:|---:|\n"
    for name, result in evaluations.items():
        assert result["split"] == "test" and result["sha256"] == frozen["models"][name]["sha256"]
        metric = result["language"]
        table += f"|{name}|{metric['nll']:.4f}|{metric['ppl']:.2f}|{metric['accuracy']:.2%}|\n"
    display(Markdown(table))
    print("约束测试：", evaluations["shiyun"]["constraints"])
    print("两输入重放：", evaluations["shiyun"]["replay"])
    print("变异统计：", evaluations["shiyun"]["mutation_summary"])
    """)
    md('## 9. Contribution\n\n本项目围绕同一个生成器组合了句级规划、模板前瞻、全诗/逐行潜变量、自由位置感知的高斯扰动，以及可重放的诗歌谱系。\n\n公开研究已经有 RNN-VAE 风格的作诗模型，但我的方法完全没借鉴已有研究，且完成了诗云的自动构建，这是最核心的创新点（可能不算创新点？能算创意点）\n\n数据来源与 MIT 许可证：`data/corpus_manifest.json`、`data/raw/LICENSE`。方法参考：[Bowman et al.](https://arxiv.org/abs/1511.06349)、[Li et al.](https://aclanthology.org/D18-1423/)、[Guu et al.](https://arxiv.org/abs/1709.08878)。复现命令见 `docs/复现说明.md`，原始训练曲线、源码快照与测试结果见 `results/`，冻结权重身份和谱系重放记录见 `reports/`。')
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"},
                       "shiyun": {"model_sha256": frozen["models"]["shiyun"]["sha256"], "data_revision": data["revision"]}}
    destination = ROOT / "第四次作业_诗云.ipynb"
    nbformat.write(nb, destination)
    print(f"created {destination} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
