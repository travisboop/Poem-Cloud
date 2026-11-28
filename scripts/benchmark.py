"""实测前向、反向、优化器更新的吞吐量，选择稳定且有效率的批量。"""

import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from shiyun.model import ModelConfig, make_model, auxiliary_loss


def measure(config, vocab, batch):
    torch.cuda.empty_cache()
    model = make_model(ModelConfig(vocab_size=vocab, **config["model"])).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda")
    tokens = torch.randint(4, vocab, (batch, 8, 7), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    started = None
    for step in range(10):
        if step == 2:
            torch.cuda.synchronize()
            started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            result = model(tokens, latent_fraction=config.get("latent_fraction", 0),
                           contrastive=config.get("latent_fraction", 0) > 0)
            loss = F.cross_entropy(result["logits"].transpose(1, 2), tokens.flatten(1))
            extra, _ = auxiliary_loss(result, tokens)
            loss = loss + extra
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    return {"batch": batch, "poems_per_second": 8 * batch / elapsed,
            "characters_per_second": 8 * batch * 56 / elapsed,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batches", default="128,256,512,768")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    vocab = len(json.loads(Path("data/vocab.json").read_text()))
    torch.set_num_threads(config.get("cpu_threads", 4))
    torch.manual_seed(12)
    torch.backends.cudnn.benchmark = True
    results = []
    for batch in map(int, args.batches.split(",")):
        try:
            result = measure(config, vocab, batch)
        except torch.OutOfMemoryError:
            result = {"batch": batch, "error": "out_of_memory"}
        results.append(result)
        print(json.dumps(result), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if "error" in result:
            break
    viable = [item for item in results if "error" not in item and item["peak_memory_gb"] < 21]
    fastest = max(item["poems_per_second"] for item in viable)
    # 在接近最大吞吐的候选中选较小批量，兼顾优化步数和显存余量。
    choice = min((item for item in viable if item["poems_per_second"] >= 0.95 * fastest), key=lambda item: item["batch"])
    config["batch_size"] = choice["batch"]
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2))
    destination.with_suffix(".benchmark.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "results": results, "chosen": choice}, indent=2))
    print("BENCHMARK_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
