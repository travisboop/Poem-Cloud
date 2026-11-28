"""冻结模型后的留出评估；基础语言建模、约束和变异分别记账。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from shiyun.data import PoemBuckets
from shiyun.generate import PoemGenerator, MutationConfig, split_poem
from train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--global-strength", type=float, default=0.12)
    parser.add_argument("--line-strength", type=float, default=0.35)
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--writing-only", action="store_true",
                        help="只评估写作阶段，不使用尚未训练的原诗后验")
    args = parser.parse_args()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint)
    model_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if args.split == "test":
        freeze = Path("reports/frozen_models.json")
        if not freeze.exists() or model_hash not in json.loads(freeze.read_text())["sha256"]:
            raise RuntimeError("测试集只接受已经登记并冻结的模型，不用于调参。")
        frozen = json.loads(freeze.read_text())
        if model_hash == frozen["models"].get("shiyun_base", {}).get("sha256") and not args.writing_only:
            raise RuntimeError("写作阶段的原诗后验尚未训练，必须指定 --writing-only。")
        if model_hash == frozen["models"]["shiyun"]["sha256"]:
            if args.global_strength != frozen["mutation"]["global_strength"] or args.line_strength != frozen["mutation"]["line_strength"]:
                raise RuntimeError("测试变异参数与冻结配置不一致。")
        if destination.exists():
            raise RuntimeError("该测试结果已存在；不要覆盖或静默反复测试。")
    generator = PoemGenerator.load(checkpoint_path, args.device,
                    mutation=MutationConfig(global_strength=args.global_strength, line_strength=args.line_strength))
    report = {"checkpoint": str(checkpoint_path), "sha256": model_hash, "split": args.split,
              "mutation_config": asdict(generator.mutation), "started_at_unix": time.time(),
              "evaluation_types": {"language": "real_gt", "constraints": "deterministic_contract",
                                   "similarity": "self_supervised_proxy", "poetic_quality": "not_human_rated"}}
    if not args.generation_only:
        report["language"] = evaluate(generator.model, PoemBuckets(Path(args.data) / f"{args.split}.npz", args.device), 256)
    # 给定字包括诗头、诗中、诗尾；包括训练主流形式外的格式要求。
    constraints = []
    forms = [(4, 5), (4, 7), (8, 5), (3, 6), (2, 8), (3, [3, 5, 4])]
    for index, (rows, width) in enumerate(forms):
        widths = [width] * rows if isinstance(width, int) else width
        fixed = {(1, 1): "新", (rows, widths[-1]): "月", (2, min(3, widths[1])): "春"}
        result = generator.generate_details(rows, width, fixed, seed=20261128 + index)
        lines = result["poem"].splitlines()
        result["shape_correct"] = list(map(len, lines)) == widths
        result["fixed_correct"] = all(lines[row - 1][col - 1] == char for (row, col), char in fixed.items())
        result["fixed"] = [[row, col, char] for (row, col), char in fixed.items()]
        constraints.append(result)
    report["constraint_cases"] = constraints
    heads = {(row + 1, 1): char for row, char in enumerate("新年快乐")}
    report["acrostics"] = [generator.generate_details(4, 5, heads, seed=seed) for seed in [17, 23, 47, 59]]
    if generator.model.config.kind == "shiyun" and not args.writing_only:
        records = [json.loads(line) for line in (Path(args.data) / f"{args.split}.jsonl").read_text().splitlines()]
        selected = [record for record in records if len(record["lines"]) == 4 and len(record["lines"][0]) in (5, 7)][:args.samples]
        variants = []
        for index, record in enumerate(selected):
            original = "\n".join(record["lines"])
            result = generator.mutate_details(original, 1000 + index)
            variants.append({"source_id": record["id"], "original": original, **result})
            if index % 6 == 0:
                print(f"mutation {index + 1}/{len(selected)}", flush=True)
        report["mutations"] = variants
        original = "\n".join(selected[0]["lines"])
        first = generator.mutate(original, 117)
        repeated = generator.mutate(original, 117)
        matrix = np.random.default_rng(117).standard_normal((5, generator.model.config.latent))
        matrix_result = generator.mutate(original, matrix)
        report["replay"] = {"same_seed_equal": first == repeated, "seed_matrix_equal": first == matrix_result, "different_from_original": first != original}
        variations = [generator.mutate(original, seed) for seed in range(10)]
        report["noise_sensitivity"] = {"source_id": selected[0]["id"], "seeds": list(range(10)), "poems": variations,
                                       "unique_outputs": len(set(variations)), "total": len(variations)}
        report["mutation_summary"] = {"n": len(variants), "mean_similarity": float(np.mean([v["similarity"] for v in variants])),
                                       "mean_edit_ratio": float(np.mean([v["edit_ratio"] for v in variants])),
                                       "mean_base_nll": float(np.mean([v["base_nll"] for v in variants])),
                                       "mean_repeat_ratio": float(np.mean([v["repeat_ratio"] for v in variants])),
                                       "all_changed": all(v["poem"] != v["original"] for v in variants)}
    report["finished_at_unix"] = time.time()
    report["constraints"] = {"cases": len(constraints), "shape_pass": sum(v["shape_correct"] for v in constraints),
                             "fixed_pass": sum(v["fixed_correct"] for v in constraints)}
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({key: report[key] for key in ["language", "constraints", "replay", "mutation_summary", "noise_sensitivity"] if key in report and key != "noise_sensitivity"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
