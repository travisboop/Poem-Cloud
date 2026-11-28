"""诗云谱系：显式种子、父子关系、全局去重和根诗相似度控制。"""

from collections import Counter, deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from .generate import split_poem


def poem_id(poem):
    return hashlib.sha256("\n".join(split_poem(poem)).encode()).hexdigest()[:16]


def grow_cloud(generator, root_poem, branching=2, depth=3, seed=20261128,
               max_nodes=None, attempts_per_child=6, minimum_parent_similarity=0.45,
               minimum_root_similarity=0.25, callback=None, on_event=None):
    """按指定分支数和代数生长；默认不限节点数，逐步报告实际生成结果。"""
    for label, value, minimum in (("分支数", branching, 1), ("代数", depth, 0),
                                  ("种子", seed, 0), ("每条分支尝试次数", attempts_per_child, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{label}必须为不小于 {minimum} 的整数。")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 1):
        raise ValueError("指定节点上限时，必须为正整数。")
    root_poem = "\n".join(split_poem(root_poem, normalize=False))
    root = {"id": poem_id(root_poem), "parent": None, "poem": root_poem, "depth": 0,
            "seed": None, "root_similarity": 1.0, "similarity": 1.0}
    nodes, seen = [root], {root["id"]}
    queue = deque([root])
    rng = np.random.default_rng(seed)
    attempts, rejected = 0, {"duplicate": 0, "similarity": 0, "repetition": 0, "fluency": 0}
    if on_event:
        on_event({"type": "node", "node": root})
    while queue and (max_nodes is None or len(nodes) < max_nodes):
        parent = queue.popleft()
        if parent["depth"] >= depth:
            continue
        accepted = 0
        for _ in range(branching * attempts_per_child):
            if accepted >= branching or (max_nodes is not None and len(nodes) >= max_nodes):
                break
            # 保持在 JavaScript 安全整数范围内，浏览器导出后也能准确重放。
            child_seed = int(rng.integers(0, 2**53 - 1))
            generated = generator.mutate_details(parent["poem"], child_seed)
            attempts += 1
            if on_event:
                on_event({"type": "progress", "attempts": attempts, "nodes": len(nodes),
                          "depth": parent["depth"] + 1})
            identifier = poem_id(generated["poem"])
            if identifier in seen:
                rejected["duplicate"] += 1
                continue
            root_similarity = generator.similarity(root_poem, generated["poem"])
            if generated["similarity"] < minimum_parent_similarity or root_similarity < minimum_root_similarity:
                rejected["similarity"] += 1
                continue
            if generated["repeat_ratio"] > 0.18:
                rejected["repetition"] += 1
                continue
            if generated["base_nll"] > 7.5:
                rejected["fluency"] += 1
                continue
            child = {**generated, "id": identifier, "parent": parent["id"],
                     "depth": parent["depth"] + 1, "root_similarity": root_similarity}
            nodes.append(child)
            seen.add(identifier)
            queue.append(child)
            accepted += 1
            if callback:
                callback(child)
            if on_event:
                on_event({"type": "node", "node": child})
        parent["accepted_children"] = accepted
    return {"schema_version": 1, "root": root["id"], "model_sha256": generator.model_sha256,
            "rng": "NumPy PCG64/default_rng; normal matrix float64; little-endian SHA256",
            "config": {"branching": branching if branching < 2**53 else str(branching),
                       "depth": depth if depth < 2**53 else str(depth), "seed": seed if seed < 2**53 else str(seed),
                       "max_nodes": max_nodes, "attempts_per_child": attempts_per_child,
                       "minimum_parent_similarity": minimum_parent_similarity,
                       "minimum_root_similarity": minimum_root_similarity,
                       "mutation": asdict(generator.mutation),
                       "fixed": [[row, col, char] for (row, col), char in sorted(generator.fixed.items())]},
            "statistics": {"nodes": len(nodes), "attempts": attempts, "rejected": rejected,
                           "per_depth": {str(level): count for level, count in sorted(Counter(item["depth"] for item in nodes).items())}},
            "nodes": nodes}


def save_cloud(cloud, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(cloud, ensure_ascii=False, indent=2), encoding="utf-8")
