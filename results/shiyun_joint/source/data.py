"""按真实诗体分桶，并在显存足够时一次性预载，减少 CPU 数据等待。"""

from pathlib import Path
import numpy as np
import torch


class PoemBuckets:
    def __init__(self, path, device="cpu", limit=None):
        archive = np.load(Path(path), allow_pickle=False)
        self.buckets = {}
        for key in sorted(archive.files):
            values = archive[key]
            if limit:
                values = values[:limit]
            self.buckets[key] = torch.as_tensor(values.astype(np.int64), device=device)
        self.poems = sum(len(value) for value in self.buckets.values())
        self.characters = sum(value.numel() for value in self.buckets.values())

    def batches(self, batch_size, seed=0, shuffle=False, max_batches=None):
        rng = np.random.default_rng(seed)
        jobs = []
        for key, value in self.buckets.items():
            indices = rng.permutation(len(value)) if shuffle else np.arange(len(value))
            # 用字符数量限制批量；长诗不会把同样 batch 的显存占用翻倍。
            effective = max(8, int(batch_size * min(1, 56 / (value.shape[1] * value.shape[2]))))
            for offset in range(0, len(value), effective):
                jobs.append((key, indices[offset:offset + effective]))
        if shuffle:
            rng.shuffle(jobs)
        for key, indices in jobs[:max_batches]:
            value = self.buckets[key]
            yield value.index_select(0, torch.as_tensor(indices, device=value.device))
