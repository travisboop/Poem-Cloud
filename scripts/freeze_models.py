"""在查看测试指标前冻结权重、变异参数、数据版本及推理源码。"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shiyun.generate import MutationConfig, PoemGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", default="models/shiyun_joint.pt")
    parser.add_argument("--global-strength", type=float, default=0.12)
    parser.add_argument("--line-strength", type=float, default=0.35)
    parser.add_argument("--writing-temperature", type=float, default=0.9)
    args = parser.parse_args()
    destination = Path("reports/frozen_models.json")
    if destination.exists():
        raise RuntimeError("冻结记录已存在；禁止在已开始测试后静默换模型。")
    selected = Path(args.selected)
    shutil.copy2(selected, "models/shiyun.pt")
    configuration = asdict(MutationConfig(global_strength=args.global_strength, line_strength=args.line_strength))
    models = {name: {"path": f"models/{name}.pt", "sha256": hashlib.sha256(Path(f"models/{name}.pt").read_bytes()).hexdigest()}
              for name in ["rnn", "lstm", "shiyun_base", "shiyun"]}
    inference = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path("shiyun").glob("*.py"))}
    frozen = {"frozen_at_unix": time.time(), "selected": str(selected), "models": models,
              "sha256": [item["sha256"] for item in models.values()], "mutation": configuration,
              "writing_temperature": args.writing_temperature,
              "mutation_algorithm": PoemGenerator.mutation_algorithm,
              "inference_source_sha256": inference,
              "evaluation_source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                            for name in ["scripts/evaluate.py", "scripts/train.py"]},
              "evaluation_protocol": {"split": "test", "main_mutation_samples": 24,
                                      "noise_sensitivity_seeds": list(range(10)),
                                      "constraint_cases": 6, "base_stage": "writing_only"},
              "data_manifest_sha256": hashlib.sha256(Path("data/corpus_manifest.json").read_bytes()).hexdigest()}
    destination.write_text(json.dumps(frozen, ensure_ascii=False, indent=2))
    Path("models/shiyun.mutation.json").write_text(json.dumps({"model_sha256": models["shiyun"]["sha256"], "mutation": configuration,
                                                            "mutation_algorithm": PoemGenerator.mutation_algorithm,
                                                            "writing_temperature": args.writing_temperature}, indent=2))
    print(json.dumps(frozen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
