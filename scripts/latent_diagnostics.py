"""只使用训练样本检查潜空间尺度，判断高斯扰动是否具有实际作用。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from shiyun.data import PoemBuckets
from shiyun.generate import PoemGenerator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/shiyun_joint.pt")
    parser.add_argument("--output", default="reports/latent_diagnostics.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    generator = PoemGenerator.load(args.checkpoint, args.device)
    data = PoemBuckets("data/train.npz", args.device)
    global_means, local_means, posterior_stds, kl_values = [], [], [], []
    poems = 0
    for batch in data.batches(256, seed=981, shuffle=True, max_batches=40):
        mean, log_variance = generator.model.encode(batch)
        global_means.append(mean[:, 0].cpu())
        local_means.append(mean[:, 1:].reshape(-1, mean.shape[-1]).cpu())
        posterior_stds.append((0.5 * log_variance).exp().mean().cpu())
        kl_values.append((0.5 * (mean.square() + log_variance.exp() - log_variance - 1)).mean().cpu())
        poems += len(batch)
    def summarize(values):
        values = torch.cat(values)
        variance = values.var(0)
        return {"count": len(values), "mean": values.mean(0).tolist(), "std": variance.sqrt().tolist(),
                "mean_vector_norm": float(values.norm(dim=-1).mean()),
                "active_dimensions_variance_above_0_01": int((variance > 0.01).sum())}
    result = {"source_split": "train", "poems": poems, "model_sha256": generator.model_sha256,
              "global": summarize(global_means), "line": summarize(local_means),
              "mean_posterior_std": float(torch.stack(posterior_stds).mean()),
              "mean_kl_per_dimension": float(torch.stack(kl_values).mean())}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({"poems": poems, "global_norm": result["global"]["mean_vector_norm"],
                      "line_norm": result["line"]["mean_vector_norm"], "mean_kl": result["mean_kl_per_dimension"]}))


if __name__ == "__main__":
    main()
