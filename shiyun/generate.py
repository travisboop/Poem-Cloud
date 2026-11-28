"""确定性约束解码与两输入变异接口：旧诗 + 种子/矩阵 -> 新诗。"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from opencc import OpenCC
import torch
from torch.nn import functional as F
from .model import ModelConfig, make_model, flatten_poem, MASK, BOS, UNK


def split_poem(poem: str, normalize=True) -> list[str]:
    """标点或换行作为真实句界；保留句内字符，不按字数猜测句界。"""
    converted = OpenCC("t2s").convert(poem) if normalize else poem
    lines = [re.sub(r"\s+", "", piece) for piece in re.split(r"[，。！？；,!?;\n\r]+", converted)]
    lines = [line for line in lines if line]
    if not lines or sum(map(len, lines)) > 512:
        raise ValueError("请输入非空诗文；单首诗最多 512 字。")
    return lines


def pack_lines(lines: list[list[int]], device) -> torch.Tensor:
    values = torch.zeros(1, len(lines), max(map(len, lines)), dtype=torch.long, device=device)
    for row, line in enumerate(lines):
        values[0, row, :len(line)] = torch.tensor(line, device=device)
    return values


def select_state(state, indices):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(item.index_select(1, indices) for item in state)
    return state.index_select(1, indices)


@dataclass
class MutationConfig:
    global_strength: float = 0.12
    line_strength: float = 0.35
    min_change_ratio: float = 0.12
    max_change_ratio: float = 0.60
    beam_size: int = 8
    editable_fraction: float = 0.35

    def __post_init__(self):
        if not all(0 <= value <= 1 for value in (self.global_strength, self.line_strength)):
            raise ValueError("全诗和行级扰动强度必须位于 0 到 1 之间。")
        if not 0 <= self.min_change_ratio <= self.max_change_ratio <= 1 or self.max_change_ratio == 0:
            raise ValueError("改字比例需满足 0≤最小比例≤最大比例≤1，且最大比例大于 0。")
        if not isinstance(self.beam_size, int) or self.beam_size < 1:
            raise ValueError("束宽必须为正整数。")
        if not 0 < self.editable_fraction <= 1:
            raise ValueError("候选可改位置比例必须位于 0 到 1 之间。")


class PoemGenerator:
    mutation_algorithm = "sparse-latent-v1"

    def __init__(self, model, vocabulary, device="cpu", mutation=None, model_sha256="untrained", writing_temperature=0.9):
        self.model = model.to(device).eval()
        self.vocabulary = list(vocabulary)
        self.indices = {character: index for index, character in enumerate(vocabulary)}
        self.device = torch.device(device)
        self.mutation = mutation or MutationConfig()
        self.model_sha256 = model_sha256
        if not 0 < writing_temperature <= 2:
            raise ValueError("自由作诗温度必须位于 0 到 2 之间。")
        self.writing_temperature = writing_temperature
        self.fixed = {}
        # 与训练进程独立的推理配置；只承诺同一模型/环境中的可复现。
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    @classmethod
    def load(cls, checkpoint, device="cpu", **kwargs):
        path = Path(checkpoint)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = make_model(ModelConfig(**payload["model_config"]))
        model.load_state_dict(payload["model"], strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        configuration = path.with_suffix(".mutation.json")
        if configuration.exists():
            saved = json.loads(configuration.read_text(encoding="utf-8"))
            if saved["model_sha256"] != digest:
                raise ValueError("变异配置与模型哈希不一致。")
            if saved.get("mutation_algorithm", cls.mutation_algorithm) != cls.mutation_algorithm:
                raise ValueError("变异配置与当前解码算法版本不一致。")
            kwargs.setdefault("mutation", MutationConfig(**saved["mutation"]))
            kwargs.setdefault("writing_temperature", saved.get("writing_temperature", 0.9))
        return cls(model, payload["vocab"], device, model_sha256=digest, **kwargs)

    def tensor(self, lines):
        return pack_lines([[self.indices.get(char, UNK) for char in line] for line in lines], self.device)

    def template(self, widths, fixed):
        if not widths or any(not isinstance(w, int) or w < 1 for w in widths) or sum(widths) > 512:
            raise ValueError("每行字数必须为正整数，整首诗最多 512 字。")
        tensor = pack_lines([[MASK] * width for width in widths], self.device)
        literals, flat_indices = {}, {}
        offsets = np.cumsum([0] + list(widths))
        for (row, column), character in fixed.items():
            if not (1 <= row <= len(widths) and 1 <= column <= widths[row - 1]):
                raise ValueError(f"指定位置 ({row}, {column}) 超出诗的范围。")
            if len(character) != 1 or character.isspace():
                raise ValueError("每个指定位置只能给出一个字符。")
            # 模型读取简体编码，输出保留用户指定的原字面形式。
            canonical = OpenCC("t2s").convert(character)
            index = self.indices.get(canonical, UNK)
            tensor[0, row - 1, column - 1] = index
            position = int(offsets[row - 1] + column - 1)
            literals[position] = character
            flat_indices[position] = index
        return tensor, literals, flat_indices

    @torch.inference_mode()
    def _beam(self, widths, fixed, z=None, source=None, source_text=None, seed=None, change_bounds=None):
        model, device = self.model, self.device
        template, literals, fixed_indices = self.template(widths, fixed)
        custom_widths = None if len(set(widths)) == 1 else list(widths)
        length, vocabulary_size = sum(widths), len(self.vocabulary)
        known = model.encode_template(template, custom_widths) if model.config.kind == "shiyun" else None
        mode = torch.full((1, 1, 1), float(z is not None), device=device)
        if z is None:
            z = torch.zeros(1, len(widths) + 1, model.config.latent, device=device)
        sequence = torch.empty(1, 0, dtype=torch.long, device=device)
        scores = torch.zeros(1, device=device)
        changes = torch.zeros(1, dtype=torch.long, device=device)
        hidden = planner_state = plan = None
        previous = torch.tensor([BOS], device=device)
        offsets = set(np.cumsum([0] + list(widths[:-1])).tolist())
        row = -1
        free = np.array([index not in fixed_indices for index in range(length)])
        remaining = np.cumsum(free[::-1])[::-1] - free
        free_count = int(free.sum())
        if source is not None and free_count == 0:
            raise ValueError("所有位置均已固定，没有可用于生成新诗的自由位置。")
        minimum = max(1, math.ceil(free_count * self.mutation.min_change_ratio)) if source is not None else 0
        maximum = max(minimum, math.ceil(free_count * self.mutation.max_change_ratio)) if source is not None else length
        if change_bounds is not None:
            minimum, maximum = change_bounds
        rng = np.random.default_rng(seed) if seed is not None else None
        for position in range(length):
            count = len(sequence)
            if model.config.kind == "shiyun":
                if position in offsets:
                    row += 1
                    previous_summary = torch.zeros(count, 1, model.config.hidden, device=device)
                    if row:
                        previous_summary = model.summarize_lines(sequence[:, -widths[row - 1]:].unsqueeze(1))
                    plan, planner_state = model.plan(z[:, :1].expand(count, -1, -1),
                         z[:, row + 1:row + 2].expand(count, -1, -1),
                         known["line_context"][:, row:row + 1].expand(count, -1, -1),
                         previous_summary, mode.expand(count, 1, 1), planner_state)
                logits, next_hidden = model.step(previous, position, plan, z, mode, known, hidden)
            else:
                logits, next_hidden = model.step(previous, hidden)
            log_probability = logits.float().log_softmax(-1)
            ranking = log_probability.clone()
            ranking[:, :4] = -torch.inf
            if source is not None and source[position] == UNK:
                # OOV 原字可沿当前位置的字面复制通道保留；它不是输出字符串 <UNK>。
                # 否则先前已用完改字预算时，最后一个生僻字会造成无可行路径。
                ranking[:, UNK] = log_probability[:, UNK]
            # 控制重复，但允许指定字重复；不将所有重复汉字一律禁止。
            if position:
                penalty = torch.zeros_like(ranking)
                penalty.scatter_add_(1, sequence, torch.full_like(sequence, 0.07, dtype=ranking.dtype))
                if position > 1:
                    repeats = (sequence[:, :-1] == sequence[:, -1:]).to(ranking.dtype) * 0.55
                    penalty.scatter_add_(1, sequence[:, 1:], repeats)
                ranking -= penalty
            if position in fixed_indices:
                word = fixed_indices[position]
                ranking.fill_(-torch.inf)
                # 保留原始概率，固定字衔接生硬的上下文仍然会被扣分。
                ranking[:, word] = log_probability[:, word]
            else:
                if source is not None:
                    original = source[position]
                    # 同一字面可能对应多个编号，例如原字“乾”编码为“干”。
                    # 复制编号和直接输出原字的编号都不算实际改字。
                    unchanged = {original, self.indices.get(source_text[position], original)}
                    unchanged_ids = sorted(unchanged)
                    at_limit = changes >= maximum
                    if at_limit.any():
                        keep = ranking[at_limit][:, unchanged_ids].clone()
                        ranking[at_limit] = -torch.inf
                        rows = at_limit.nonzero().flatten()
                        ranking[rows[:, None], unchanged_ids] = keep
                    must_change = changes + int(remaining[position]) < minimum
                    for unchanged_id in unchanged_ids:
                        ranking[must_change, unchanged_id] = -torch.inf
                if rng is not None:
                    # 自由作诗允许显式种子抽样；变异接口不走这条随机路径。
                    threshold = ranking.topk(min(40, vocabulary_size), dim=1).values[:, -1:]
                    ranking = ranking.masked_fill(ranking < threshold, -torch.inf)
                    noise = torch.as_tensor(rng.gumbel(size=ranking.shape), device=device, dtype=ranking.dtype)
                    ranking = ranking + self.writing_temperature * noise
            accumulated = scores[:, None] + ranking
            finite = torch.isfinite(accumulated).sum().item()
            if not finite:
                raise RuntimeError("指定字和改字数量要求没有可行的下一字。")
            count = min(self.mutation.beam_size, int(finite))
            scores, choices = accumulated.flatten().topk(count)
            parents, words = choices // vocabulary_size, choices % vocabulary_size
            sequence = torch.cat((sequence.index_select(0, parents), words[:, None]), 1)
            changes = changes.index_select(0, parents)
            if source is not None and position not in fixed_indices:
                changed = torch.ones_like(words, dtype=torch.bool)
                for unchanged_id in unchanged_ids:
                    changed &= words.ne(unchanged_id)
                changes = changes + changed.long()
            hidden = select_state(next_hidden, parents)
            if planner_state is not None:
                planner_state = select_state(planner_state, parents)
                plan = plan.index_select(0, parents)
            previous = words
        results, seen = [], set()
        for ids, score in zip(sequence.cpu().tolist(), scores.cpu().tolist()):
            text = [literals.get(index, source_text[index] if source_text is not None and word == source[index] else self.vocabulary[word])
                    for index, word in enumerate(ids)]
            starts = np.cumsum([0] + list(widths))
            lines = ["".join(text[starts[row]:starts[row + 1]]) for row in range(len(widths))]
            poem = "\n".join(lines)
            if poem not in seen:
                results.append({"poem": poem, "lines": lines, "decoder_score": score / length, "_token_ids": ids})
                seen.add(poem)
        return results

    @torch.inference_mode()
    def evaluate_candidates(self, candidates, original=None, fixed=None, original_model_lines=None):
        if not candidates:
            return []
        widths = list(map(len, candidates[0]["lines"]))
        custom_widths = None if len(set(widths)) == 1 else widths
        # 使用解码时的编号评分，避免把保留的繁体字或生僻字重新当作 UNK。
        starts = np.cumsum([0] + widths)
        encoded = []
        for item in candidates:
            ids = item.pop("_token_ids")
            encoded.append(pack_lines([ids[starts[row]:starts[row + 1]] for row in range(len(widths))], self.device))
        tensors = torch.cat(encoded)
        target = flatten_poem(tensors, custom_widths)
        logits = self.model(tensors, widths=custom_widths)["logits"].float()
        nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none").mean(1).cpu().tolist()
        similarities = [0.0] * len(candidates)
        if original is not None and self.model.config.kind == "shiyun":
            mean, _ = self.model.encode(tensors, widths=custom_widths)
            original_mean, _ = self.model.encode(self.tensor(original_model_lines or original), widths=custom_widths)
            similarities = F.cosine_similarity(mean[:, 0], original_mean[:, 0]).cpu().tolist()
        original_text = "".join(original or [])
        fixed = fixed or {}
        positions = [(row + 1, col + 1) for row, width in enumerate(widths) for col in range(width)]
        for index, item in enumerate(candidates):
            text = "".join(item["lines"])
            bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
            repeated = 1 - len(set(bigrams)) / max(1, len(bigrams))
            editable = [i for i, coordinate in enumerate(positions) if coordinate not in fixed]
            edit_rate = sum(text[i] != original_text[i] for i in editable) / max(1, len(editable)) if original else None
            item.update(base_nll=nll[index], similarity=similarities[index], repeat_ratio=repeated, edit_ratio=edit_rate)
            score = -nll[index] - 1.5 * repeated
            if original:
                score += 0.8 * similarities[index] + 0.15 * item["decoder_score"] - 0.3 * abs(edit_rate - 0.30)
            item["selection_score"] = score
        return sorted(candidates, key=lambda item: item["selection_score"], reverse=True)

    def generate_details(self, rows=4, width=5, fixed=None, seed=0):
        widths = [width] * rows if isinstance(width, int) else list(width)
        if len(widths) != rows:
            raise ValueError("行数与逐行字数列表不一致。")
        fixed = self.fixed if fixed is None else fixed
        result = self.evaluate_candidates(self._beam(widths, fixed, seed=seed), fixed=fixed)[0]
        return {**result, "seed": int(seed) if int(seed) < 2**53 else str(seed),
                "writing_temperature": self.writing_temperature,
                "fixed": [[row, col, char] for (row, col), char in sorted(fixed.items())],
                "model_sha256": self.model_sha256}

    def generate(self, rows=4, width=5, fixed=None, seed=0):
        return self.generate_details(rows, width, fixed, seed)["poem"]

    @torch.inference_mode()
    def mutate_details(self, poem, code, fixed=None):
        if self.model.config.kind != "shiyun":
            raise ValueError("原诗潜空间变异需要诗云模型，普通语言模型没有原诗编码器。")
        lines = split_poem(poem)
        surface_lines = split_poem(poem, normalize=False)
        if list(map(len, lines)) != list(map(len, surface_lines)):
            # 极少数一对多转换只影响模型编码，不能改变用户的行列坐标。
            converter = OpenCC("t2s")
            lines = ["".join(value if len(value := converter.convert(char)) == 1 else "\ufffd"
                             for char in line) for line in surface_lines]
        widths = list(map(len, lines))
        custom_widths = None if len(set(widths)) == 1 else widths
        fixed = self.fixed if fixed is None else fixed
        self.template(widths, fixed)  # 先给出位置或字符格式错误，避免后续含糊的张量错误。
        shape = (len(lines) + 1, self.model.config.latent)
        if isinstance(code, str) and re.fullmatch(r"\d+", code):
            code = int(code)
        seed = int(code) if isinstance(code, (int, np.integer)) else None
        if seed is not None and seed < 0:
            raise ValueError("随机种子需为非负整数。")
        matrix = np.random.default_rng(seed).standard_normal(shape) if seed is not None else np.asarray(code, dtype=np.float64)
        if matrix.shape != shape or not np.isfinite(matrix).all():
            raise ValueError(f"扰动矩阵必须是有限实数，形状必须为 {shape}。")
        # 对极端手工输入限幅；普通标准高斯样本几乎不受此限制。
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        bounded = matrix * np.minimum(1, 3 * math.sqrt(shape[1]) / np.maximum(norms, 1e-12))
        mean, _ = self.model.encode(self.tensor(lines), widths=custom_widths)
        free_fraction = [1 - sum(row == i + 1 for row, _ in fixed) / width for i, width in enumerate(widths)]
        strengths = [self.mutation.global_strength] + [self.mutation.line_strength * math.sqrt(value) for value in free_fraction]
        alpha = torch.tensor(strengths, device=self.device, dtype=mean.dtype).view(1, -1, 1)
        noise = torch.as_tensor(bounded, device=self.device, dtype=mean.dtype).unsqueeze(0)
        latent = (1 - alpha.square()).clamp_min(0).sqrt() * mean + alpha * noise
        # 同一矩阵同时确定编辑位置：幅度大的位置优先，其他原字作为已知模板。
        # 先锁住多数原字，模板注意力才能为被修改字提供前后文，避免集中改坏前几句。
        scored_positions = []
        for row, width in enumerate(widths):
            scores = np.interp(np.linspace(0, shape[1] - 1, width), np.arange(shape[1]), bounded[row + 1])
            for column, score in enumerate(scores):
                coordinate = (row + 1, column + 1)
                if coordinate not in fixed:
                    scored_positions.append((abs(float(score)), coordinate))
        free_count = len(scored_positions)
        if not free_count:
            raise ValueError("所有位置均已固定，没有可用于生成新诗的自由位置。")
        minimum = max(1, math.ceil(free_count * self.mutation.min_change_ratio))
        maximum = max(minimum, math.ceil(free_count * self.mutation.max_change_ratio))
        editable_count = max(minimum, min(maximum, math.ceil(free_count * self.mutation.editable_fraction)))
        ordered = sorted(scored_positions, key=lambda item: (-item[0], item[1]))
        editable = {coordinate for _, coordinate in ordered[:editable_count]}
        template_fixed = dict(fixed)
        for _, (row, column) in scored_positions:
            if (row, column) not in editable:
                template_fixed[(row, column)] = surface_lines[row - 1][column - 1]
        source = [self.indices.get(char, UNK) for line in lines for char in line]
        candidates = self._beam(widths, template_fixed, z=latent, source=source, source_text="".join(surface_lines),
                                change_bounds=(minimum, editable_count))
        ranked = self.evaluate_candidates(candidates, surface_lines, fixed, original_model_lines=lines)
        chosen = ranked[0]
        if chosen["poem"] == "\n".join(surface_lines):
            raise RuntimeError("变异解码没有满足至少修改一个自由位置的要求。")
        return {**chosen, "seed": seed if seed is None or seed < 2**53 else str(seed), "matrix_shape": list(shape),
                "mutation_algorithm": self.mutation_algorithm,
                "editable_positions": [list(coordinate) for coordinate in sorted(editable)],
                "matrix": matrix.tolist() if seed is None else None,
                "matrix_sha256": hashlib.sha256(matrix.astype("<f8").tobytes()).hexdigest(),
                "mutation_config": asdict(self.mutation),
                "fixed": [[row, col, char] for (row, col), char in sorted(fixed.items())],
                "model_sha256": self.model_sha256}

    def mutate(self, poem, code):
        """两个必需输入；返回诗文字符串。约束可事先设置到 generator.fixed。"""
        return self.mutate_details(poem, code)["poem"]

    @torch.inference_mode()
    def similarity(self, first, second):
        a, b = split_poem(first), split_poem(second)
        def encode(lines):
            widths = list(map(len, lines))
            return self.model.encode(self.tensor(lines), widths=None if len(set(widths)) == 1 else widths)[0][:, 0]
        return float(F.cosine_similarity(encode(a), encode(b)).item())
