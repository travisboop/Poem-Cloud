"""只用验证集选择扰动强度；保留每个候选的原始输出。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from shiyun.generate import PoemGenerator, MutationConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/shiyun_joint.pt")
    parser.add_argument("--output", default="results/validation_noise_grid.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    generator = PoemGenerator.load(args.checkpoint, args.device)
    records = [json.loads(line) for line in Path("data/valid.jsonl").read_text().splitlines()]
    sources = [item for item in records if len(item["lines"]) == 4 and len(item["lines"][0]) in (5, 7)][:8]
    report = {
        "split": "valid", "model_sha256": generator.model_sha256,
        "seeds": list(range(6)), "strength_grid": [0.20, 0.35, 0.50, 0.65],
        "criterion": {"minimum_unique_fraction": 0.80, "minimum_mean_encoder_cosine": 0.60,
                      "mean_edit_ratio_range": [0.15, 0.55], "maximum_mean_repeat_ratio": 0.05},
        "selection_rule": "lowest_strength_satisfying_all_validation_criteria",
        "started_at_unix": time.time(), "candidates": []
    }
    for strength in report["strength_grid"]:
        generator.mutation = MutationConfig(global_strength=0.12, line_strength=strength)
        runs, unique = [], []
        for source in sources:
            original = "\n".join(source["lines"])
            outputs = [generator.mutate_details(original, seed) for seed in report["seeds"]]
            unique.append(len({item["poem"] for item in outputs}))
            runs.append({"source_id": source["id"], "original": original, "outputs": outputs})
        flat = [item for run in runs for item in run["outputs"]]
        summary = {"unique_fraction": float(np.mean(unique) / len(report["seeds"])),
                   "unique_per_poem": unique,
                   "mean_similarity": float(np.mean([item["similarity"] for item in flat])),
                   "mean_edit_ratio": float(np.mean([item["edit_ratio"] for item in flat])),
                   "mean_repeat_ratio": float(np.mean([item["repeat_ratio"] for item in flat])),
                   "mean_base_nll": float(np.mean([item["base_nll"] for item in flat]))}
        eligible = (summary["unique_fraction"] >= 0.80 and summary["mean_similarity"] >= 0.60
                    and 0.15 <= summary["mean_edit_ratio"] <= 0.55
                    and summary["mean_repeat_ratio"] <= 0.05)
        result = {"mutation": asdict(generator.mutation), "summary": summary, "eligible": eligible, "runs": runs}
        report["candidates"].append(result)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({"line_strength": strength, **summary, "eligible": eligible}), flush=True)
    eligible = [item for item in report["candidates"] if item["eligible"]]
    report["selected"] = eligible[0]["mutation"] if eligible else None
    report["finished_at_unix"] = time.time()
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
