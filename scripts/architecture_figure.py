"""绘制与实际调用路径一致的模型结构图。"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "results/figures"
    destination.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(13, 7))
    figure.patch.set_facecolor("#fffdf8")
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 7)
    axis.axis("off")

    def box(x, y, width, height, text, orange=False):
        axis.add_patch(FancyBboxPatch((x, y), width, height,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor="#f3e6d5" if orange else "#e5ede7",
            edgecolor="#b88145" if orange else "#517c70", linewidth=1.2))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                  fontsize=10, color="#203e40", linespacing=1.5)

    def arrow(first, second, color="#517c70", curve=0):
        axis.add_patch(FancyArrowPatch(first, second, arrowstyle="-|>", mutation_scale=11,
            linewidth=1.2, color=color, connectionstyle=f"arc3,rad={curve}"))

    axis.text(0.2, 6.7, "SHIYUN  |  one shared RNN writer, two operating modes",
              fontsize=15, weight="bold", color="#203e40")
    box(0.2, 5.1, 1.5, 0.9, "Old poem\nL lines", True)
    box(2.15, 5.1, 2.1, 0.9, "Line + poem BiLSTM\nposterior means", True)
    box(4.7, 5.1, 2.1, 0.9, "Global + line latents\n(L + 1) x 64", True)
    box(0.2, 4.05, 1.9, 0.6, "Seed or matrix\nGaussian direction", True)
    box(7.3, 5.1, 2.0, 0.9, "Perturbed latents\nfixed noise input", True)
    box(10.05, 5.1, 2.6, 0.9, "Free writing: latent = 0\nMutation: latent = z'", True)
    arrow((1.75, 5.55), (2.1, 5.55), "#b88145")
    arrow((4.3, 5.55), (4.65, 5.55), "#b88145")
    arrow((6.85, 5.55), (7.25, 5.55), "#b88145")
    arrow((2.15, 4.35), (8.3, 5.05), "#b88145")
    arrow((9.35, 5.55), (10.0, 5.55), "#b88145")
    box(0.2, 2.95, 1.9, 0.9, "Known characters\n+ position features")
    box(2.65, 2.95, 2.0, 0.9, "Template BiGRU\nfuture-known context")
    box(5.35, 2.35, 2.05, 0.9, "Line GRU planner\none plan per line")
    box(8.0, 2.35, 2.05, 0.9, "2-layer LSTM\none character / step")
    box(10.65, 2.35, 2.0, 0.9, "Hard constraints\n+ beam search")
    box(2.65, 1.35, 2.0, 0.9, "Previous completed\nline summary")
    arrow((2.15, 3.4), (2.6, 3.4))
    arrow((4.7, 3.4), (5.3, 2.95))
    arrow((4.7, 1.8), (5.3, 2.55))
    arrow((7.45, 2.8), (7.95, 2.8))
    arrow((10.1, 2.8), (10.6, 2.8))
    arrow((11.35, 5.05), (6.4, 3.3), "#b88145", 0.18)
    arrow((11.8, 5.05), (9.6, 3.3), "#b88145", 0.15)
    arrow((4.0, 3.9), (9.0, 3.3), curve=-0.35)
    axis.text(7.5, 3.75, "template attention", fontsize=9, ha="center", color="#517c70")
    arrow((11.7, 2.3), (9.0, 2.3), curve=-0.65)
    axis.text(10.5, 1.65, "selected character + state", fontsize=9, ha="center", color="#517c70")
    axis.text(0.2, 0.45,
        "Training: next-character loss + KL + content prediction + contrastive loss\n"
        "Mutation: Gaussian latent motion + noise-selected sparse editing + template lookahead\n"
        "Cloud: deterministic mutation edges + global deduplication + parent/root similarity checks",
        fontsize=11, color="#203e40", linespacing=1.6)
    figure.tight_layout(pad=1)
    figure.savefig(destination / "architecture.png", dpi=180, facecolor=figure.get_facecolor())
    figure.savefig(destination / "architecture.svg", facecolor=figure.get_facecolor())
    plt.close(figure)


if __name__ == "__main__":
    main()
