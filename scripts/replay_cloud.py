"""从导出的谱系逐条重放，验证保存的种子/矩阵是否足以还原子诗。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shiyun.generate import PoemGenerator, MutationConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud", default="results/demo_cloud.json")
    parser.add_argument("--checkpoint", default="models/shiyun.pt")
    parser.add_argument("--output", default="reports/cloud_replay.json")
    args = parser.parse_args()
    cloud = json.loads(Path(args.cloud).read_text())
    generator = PoemGenerator.load(args.checkpoint, "cpu")
    nodes = {node["id"]: node for node in cloud["nodes"]}
    checks = []
    for node in cloud["nodes"]:
        if node["parent"] is None:
            continue
        if node["model_sha256"] != generator.model_sha256:
            raise ValueError("谱系中的模型哈希与指定权重不一致。")
        if node.get("mutation_algorithm", generator.mutation_algorithm) != generator.mutation_algorithm:
            raise ValueError("谱系的变异算法版本与当前实现不一致。")
        generator.mutation = MutationConfig(**node.get("mutation_config", cloud.get("config", {}).get("mutation", {})))
        generator.fixed = {(row, col): char for row, col, char in node.get("fixed", cloud.get("config", {}).get("fixed", []))}
        code = int(node["seed"]) if node.get("seed") is not None else node["matrix"]
        replayed = generator.mutate(nodes[node["parent"]]["poem"], code)
        checks.append({"id": node["id"], "exact_match": replayed == node["poem"]})
    result = {"edges": len(checks), "exact_matches": sum(item["exact_match"] for item in checks), "checks": checks}
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result))
    if not all(item["exact_match"] for item in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
