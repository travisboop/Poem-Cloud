"""训练入口：真实验证、早停、完整曲线、断点与吞吐量记录。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from shiyun.model import ModelConfig, make_model, auxiliary_loss, MASK
from shiyun.data import PoemBuckets


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(model, data, batch_size, max_batches=None, reconstruction=False):
    model.eval()
    total_loss = correct = count = 0
    for tokens in data.batches(batch_size, max_batches=max_batches):
        result = model(tokens, latent_fraction=1.0 if reconstruction else 0.0, sample=False)
        logits = result["logits"].reshape(-1, model.config.vocab_size)
        target = tokens.flatten()
        total_loss += F.cross_entropy(logits.float(), target, reduction="sum", ignore_index=0).item()
        correct += ((logits.argmax(-1) == target) & target.ne(0)).sum().item()
        count += target.ne(0).sum().item()
    return {"nll": total_loss / count, "accuracy": correct / count, "characters": count,
            "ppl": math.exp(min(20, total_loss / count))}


def source_hash():
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for path in [root / "shiyun/model.py", root / "shiyun/data.py", Path(__file__)]:
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


# 在进程启动时冻结源码身份；随后新增展示代码不会改变本次训练的归属。
RUN_SOURCE_SHA = source_hash()


def save_checkpoint(path, model, optimizer, config, epoch, metric, vocabulary, history):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "model_config": asdict(model.config), "training_config": config,
               "epoch": epoch, "validation": metric, "vocab": vocabulary,
               "history": history, "source_sha256": RUN_SOURCE_SHA}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--initialize")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.get("cpu_threads", 4))
    seed_all(config.get("seed", 20261128))
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    vocabulary = json.loads((Path(args.data) / "vocab.json").read_text())
    model = make_model(ModelConfig(vocab_size=len(vocabulary), **config["model"])).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config.get("weight_decay", 0.01))
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    history, start_epoch = [], 1
    initial = output / "last.pt" if args.resume else Path(args.initialize) if args.initialize else None
    if initial:
        checkpoint = torch.load(initial, map_location=args.device, weights_only=False)
        if checkpoint["vocab"] != vocabulary:
            raise ValueError("词表与初始化权重不一致。")
        model.load_state_dict(checkpoint["model"], strict=True)
        if args.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
            history, start_epoch = checkpoint["history"], checkpoint["epoch"] + 1
    train = PoemBuckets(Path(args.data) / "train.npz", args.device, limit=32 if args.smoke else None)
    valid = PoemBuckets(Path(args.data) / "valid.npz", args.device, limit=16 if args.smoke else None)
    batch_size = min(config["batch_size"], 16) if args.smoke else config["batch_size"]
    max_epochs = start_epoch if args.smoke else config["epochs"]
    best, bad = min((item["selection_score"] for item in history), default=float("inf")), 0
    metadata = {"device": str(args.device), "torch": torch.__version__, "parameters": sum(p.numel() for p in model.parameters()),
                "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                "train_poems": train.poems, "valid_poems": valid.poems, "config": config, "source_sha256": RUN_SOURCE_SHA}
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    snapshot = output / "source"
    snapshot.mkdir(exist_ok=True)
    for name in ["shiyun/model.py", "shiyun/data.py", "scripts/train.py"]:
        source = Path(__file__).resolve().parents[1] / name
        (snapshot / source.name).write_bytes(source.read_bytes())
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        epoch_start = time.monotonic()
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "bow": 0.0, "contrast": 0.0}
        examples = characters = updates = 0
        # 余弦衰减并保留 15% 的学习率，避免后期停止更新。
        factor = 0.15 + 0.85 * (1 + math.cos(math.pi * (epoch - 1) / config["epochs"])) / 2
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"] * factor
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for tokens in train.batches(batch_size, seed=config.get("seed", 20261128) + epoch, shuffle=True,
                                    max_batches=3 if args.smoke else None):
            template = torch.full_like(tokens, MASK)
            if model.config.kind == "shiyun":
                # 一半样本完全自由生成，其余样本随机给定散布在各位置的字符。
                reveal_rate = torch.rand(len(tokens), 1, 1, device=tokens.device) * 0.35
                reveal_rate *= (torch.rand_like(reveal_rate) < 0.5)
                template = torch.where(torch.rand(tokens.shape, device=tokens.device) < reveal_rate, tokens, template)
            optimizer.zero_grad(set_to_none=True)
            autocast = torch.autocast("cuda", dtype=torch.float16) if args.device.startswith("cuda") else nullcontext()
            with autocast:
                result = model(tokens, template=template, latent_fraction=config.get("latent_fraction", 0),
                               corruption=0.12, word_dropout=config.get("word_dropout", 0.25),
                               contrastive=config.get("latent_fraction", 0) > 0)
                losses = F.cross_entropy(result["logits"].transpose(1, 2), tokens.flatten(1), reduction="none", ignore_index=0)
                weights = torch.where(template.flatten(1).eq(MASK), 1.0, 0.25)
                ce = (losses * weights).sum() / weights.sum()
                beta = config.get("beta", 0.02) * min(1, epoch / config.get("kl_warmup", 10))
                extra, metrics = auxiliary_loss(result, tokens, beta=beta)
                loss = ce + extra
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {updates}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            size = len(tokens)
            sums["loss"] += loss.detach().item() * size
            sums["ce"] += ce.detach().item() * size
            for key, value in metrics.items():
                sums[key] += float(value) * size
            examples += size
            characters += tokens.numel()
            updates += 1
            if updates % 100 == 0:
                print(json.dumps({"epoch": epoch, "step": updates, "ce": sums["ce"] / examples,
                                   "chars_per_second": characters / (time.monotonic() - epoch_start)}), flush=True)
        elapsed = time.monotonic() - epoch_start
        metric = evaluate(model, valid, batch_size, max_batches=3 if args.smoke else None)
        reconstruction = evaluate(model, valid, batch_size, max_batches=3 if args.smoke else None,
                                  reconstruction=True) if config.get("latent_fraction", 0) else None
        # 联合阶段同时要求语言生成和变异重建能力；只看基础 NLL 会偏好尚未学会编码的早期模型。
        selection_score = metric["nll"] + config.get("reconstruction_selection_weight", 0.25) * (reconstruction["nll"] if reconstruction else 0)
        record = {"epoch": epoch, "train": {key: value / examples for key, value in sums.items()},
                  "valid": metric, "reconstruction_valid_subset": reconstruction,
                  "selection_score": selection_score,
                  "seconds": elapsed, "characters_per_second": characters / elapsed,
                  "examples_per_second": examples / elapsed, "learning_rate": optimizer.param_groups[0]["lr"],
                  "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if args.device.startswith("cuda") else 0}
        history.append(record)
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        improved = selection_score < best - 0.001
        if improved:
            best, bad = selection_score, 0
            save_checkpoint(output / "best.pt", model, optimizer, config, epoch, metric, vocabulary, history)
        else:
            bad += 1
        save_checkpoint(output / "last.pt", model, optimizer, config, epoch, metric, vocabulary, history)
        print(json.dumps(record), flush=True)
        if bad >= config.get("patience", 8):
            print(f"early stop: no validation improvement for {bad} epochs", flush=True)
            break
    (output / "completed.json").write_text(json.dumps({"best_selection_score": best, "epochs": len(history),
                                                       "source_sha256": RUN_SOURCE_SHA}, indent=2))
    print("TRAINING_COMPLETED", flush=True)


if __name__ == "__main__":
    main()
