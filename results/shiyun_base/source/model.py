"""分层 RNN：模板前瞻、句级计划、双层 LSTM 和全诗/逐行潜变量。

输入统一为 [batch, 行数, 每行字数]。训练按形状分桶，桶内没有 PAD。
语言建模分支只读取前文和用户给定的模板；变分分支另外读取原诗。
两类损失不能混为同一个困惑度。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, UNK, MASK = 0, 1, 2, 3


@dataclass
class ModelConfig:
    vocab_size: int
    kind: str = "shiyun"
    embedding: int = 128
    hidden: int = 256
    layers: int = 2
    latent: int = 64
    dropout: float = 0.2


def flatten_poem(tokens: torch.Tensor, widths=None) -> torch.Tensor:
    """推理允许各行长度不同；只拼接真实字符，不把对齐 PAD 当作诗。"""
    return tokens.flatten(1) if widths is None else torch.cat([tokens[:, i, :w] for i, w in enumerate(widths)], 1)


def shifted(tokens: torch.Tensor, widths=None) -> torch.Tensor:
    """左移构造因果输入：BOS, y_0, ..., y_(T-2)。"""
    flat = flatten_poem(tokens, widths)
    return torch.cat((torch.full_like(flat[:, :1], BOS), flat[:, :-1]), dim=1)


def positions(lines: int, width, device: torch.device) -> torch.Tensor:
    """连续位置特征支持可变行数，不依赖只训练过某个行号的查表。"""
    widths = [width] * lines if isinstance(width, int) else list(width)
    lengths = torch.tensor(widths, device=device)
    row = torch.arange(lines, device=device).repeat_interleave(lengths).float()
    col = torch.cat([torch.arange(w, device=device) for w in widths]).float()
    per_char_width = lengths.repeat_interleave(lengths).float()
    return torch.stack((row / max(lines - 1, 1), col / (per_char_width - 1).clamp_min(1),
                        (lines - 1 - row) / max(lines, 1), (per_char_width - 1 - col) / per_char_width,
                        torch.full_like(row, lines / 16), per_char_width / 8), -1)


class CharacterLM(nn.Module):
    """用于公平比较的课件 RNN / 普通两层 LSTM。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding, padding_idx=PAD)
        recurrent = nn.RNN if config.kind == "rnn" else nn.LSTM
        self.rnn = recurrent(config.embedding, config.hidden, config.layers, batch_first=True,
                             dropout=config.dropout if config.layers > 1 else 0)
        self.output = nn.Linear(config.hidden, config.vocab_size)

    def forward(self, tokens: torch.Tensor, widths=None, **unused):
        hidden, _ = self.rnn(self.embedding(shifted(tokens, widths)))
        return {"logits": self.output(hidden)}

    def step(self, previous: torch.Tensor, hidden=None):
        output, hidden = self.rnn(self.embedding(previous[:, None]), hidden)
        return self.output(output[:, 0]), hidden


class ShiyunModel(nn.Module):
    """共享写诗底座；原诗潜变量只在变异分支开启。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        e, h, z = config.embedding, config.hidden, config.latent
        self.embedding = nn.Embedding(config.vocab_size, e, padding_idx=PAD)
        # 行编码器只在整行已知时双向读取：用于原诗编码或已完成行的摘要。
        self.line_encoder = nn.LSTM(e, h // 2, 2, batch_first=True, bidirectional=True, dropout=config.dropout)
        self.poem_encoder = nn.LSTM(h, h // 2, 1, batch_first=True, bidirectional=True)
        self.global_posterior = nn.Linear(h, 2 * z)
        self.line_posterior = nn.Linear(h, 2 * z)
        # MASK 占位的未来字符不是训练目标，模板编码不会偷看未知答案。
        self.template_input = nn.Linear(e + 6, e)
        self.template_encoder = nn.GRU(e, h // 2, batch_first=True, bidirectional=True)
        self.planner = nn.GRU(2 * z + 2 * h + 1, h, batch_first=True)
        self.query = nn.Linear(h + 6, h, bias=False)
        self.key = nn.Linear(h, h, bias=False)
        self.condition = nn.Sequential(nn.Linear(2 * h + 2 * z + 7, e), nn.Tanh())
        self.decoder = nn.LSTM(2 * e, h, config.layers, batch_first=True,
                               dropout=config.dropout if config.layers > 1 else 0)
        self.output = nn.Linear(h, config.vocab_size)
        # 辅助内容预测促使潜变量有信息，避免退化成没有用途的随机输入。
        self.global_bow = nn.Linear(z, config.vocab_size)
        self.line_bow = nn.Linear(2 * z, config.vocab_size)

    def summarize_lines(self, tokens: torch.Tensor, widths=None) -> torch.Tensor:
        batch, lines, width = tokens.shape
        embedded = self.embedding(tokens.reshape(batch * lines, width))
        if widths is not None:
            lengths = torch.tensor(widths, device="cpu").repeat(batch)
            embedded = nn.utils.rnn.pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, (state, _) = self.line_encoder(embedded)
        return torch.cat((state[-2], state[-1]), -1).reshape(batch, lines, -1)

    def encode(self, tokens: torch.Tensor, corruption: float = 0.0, widths=None):
        """返回高斯后验参数 [B, 1+L, Z]；推理使用均值，不隐式采样。"""
        if corruption:
            tokens = tokens.masked_fill(torch.rand(tokens.shape, device=tokens.device) < corruption, MASK)
        line_summary = self.summarize_lines(tokens, widths)
        _, (state, _) = self.poem_encoder(line_summary)
        global_summary = torch.cat((state[-2], state[-1]), -1)
        parameters = torch.cat((self.global_posterior(global_summary)[:, None],
                                self.line_posterior(line_summary)), 1)
        mean, log_variance = parameters.chunk(2, dim=-1)
        return mean, log_variance.clamp(-6, 3)

    def encode_template(self, template: torch.Tensor, widths=None):
        batch, lines, width = template.shape
        actual_widths = [width] * lines if widths is None else list(widths)
        position = positions(lines, actual_widths, template.device).unsqueeze(0).expand(batch, -1, -1)
        features = self.template_input(torch.cat((self.embedding(flatten_poem(template, widths)), position), -1))
        context, _ = self.template_encoder(features)
        pooled = context.reshape(batch, lines, width, -1).mean(2) if widths is None else torch.stack([chunk.mean(1) for chunk in context.split(actual_widths, dim=1)], 1)
        return {"context": context, "keys": self.key(context), "position": position,
                "line_context": pooled, "line_indices": [i for i, w in enumerate(actual_widths) for _ in range(w)]}

    def plan(self, global_z, local_z, line_context, previous_line, mode, state=None):
        """此处只传入上一条完整诗行；不能把本行目标编码作为前文。"""
        features = torch.cat((global_z, local_z, line_context, previous_line, mode), -1)
        result, state = self.planner(features, state)
        return result, state

    def decode_features(self, plans, global_z, local_z, mode, context, keys, position):
        query = self.query(torch.cat((plans, position), -1))
        attention = torch.bmm(query, keys.transpose(1, 2)) / math.sqrt(self.config.hidden)
        attended = torch.bmm(attention.softmax(-1), context)
        return self.condition(torch.cat((plans, attended, global_z, local_z, position, mode), -1))

    def forward(self, tokens: torch.Tensor, template=None, latent_fraction=0.0,
                corruption=0.12, word_dropout=0.25, sample=True, contrastive=False, widths=None):
        batch, lines, width = tokens.shape
        if template is None:
            template = torch.full_like(tokens, MASK)
        known = self.encode_template(template, widths)
        # 行摘要向后错开一行，保证语言建模分支的因果性。
        clean_summary = self.summarize_lines(tokens, widths)
        previous = torch.cat((torch.zeros_like(clean_summary[:, :1]), clean_summary[:, :-1]), 1)
        mode = torch.zeros(batch, 1, 1, device=tokens.device)
        z = torch.zeros(batch, lines + 1, self.config.latent, device=tokens.device)
        auxiliary = {}
        if latent_fraction > 0:
            mean, log_variance = self.encode(tokens, corruption if self.training else 0, widths)
            z = mean + torch.randn_like(mean) * (0.5 * log_variance).exp() if sample else mean
            if latent_fraction >= 1:
                mode.fill_(1)
            else:
                mode = (torch.rand_like(mode) < latent_fraction).float()
            z = z * mode
            auxiliary.update(mean=mean, log_variance=log_variance,
                             global_bow=self.global_bow(mean[:, 0]),
                             line_bow=self.line_bow(torch.cat((mean[:, :1].expand(-1, lines, -1), mean[:, 1:]), -1)))
            if contrastive:
                positive, _ = self.encode(tokens, corruption, widths)
                auxiliary["positive"] = positive[:, 0]
        global_z = z[:, :1].expand(-1, lines, -1)
        local_z = z[:, 1:]
        plans, _ = self.plan(global_z, local_z, known["line_context"], previous, mode.expand(-1, lines, -1))
        repeats = width if widths is None else torch.tensor(widths, device=tokens.device)
        total = lines * width if widths is None else sum(widths)
        features = self.decode_features(plans.repeat_interleave(repeats, 1),
                         global_z.repeat_interleave(repeats, 1), local_z.repeat_interleave(repeats, 1),
                         mode.expand(-1, total, -1), known["context"], known["keys"], known["position"])
        inputs = shifted(tokens, widths)
        if self.training and word_dropout and latent_fraction > 0:
            dropped = (torch.rand(inputs.shape, device=inputs.device) < word_dropout) & mode[:, 0].bool()
            dropped[:, 0] = False
            inputs = inputs.masked_fill(dropped, MASK)
        decoded, _ = self.decoder(torch.cat((self.embedding(inputs), features), -1))
        return {"logits": self.output(decoded), "latent_mode": mode, **auxiliary}

    def step(self, previous, position_index, plan, z, mode, known, hidden=None):
        """增量推理：只读取一个前字和累计状态，不重复输入整个前缀。"""
        batch = previous.shape[0]
        line = known["line_indices"][position_index]
        def expand(tensor):
            return tensor.expand(batch, -1, -1)
        features = self.decode_features(plan, z[:, :1].expand(batch, -1, -1),
                    z[:, line + 1:line + 2].expand(batch, -1, -1), mode.expand(batch, 1, 1),
                    expand(known["context"]), expand(known["keys"]),
                    known["position"][:, position_index:position_index + 1].expand(batch, -1, -1))
        decoded, hidden = self.decoder(torch.cat((self.embedding(previous[:, None]), features), -1), hidden)
        return self.output(decoded[:, 0]), hidden


def make_model(config: ModelConfig) -> nn.Module:
    return ShiyunModel(config) if config.kind == "shiyun" else CharacterLM(config)


def auxiliary_loss(result, target, beta=0.02, bow_weight=0.1, contrast_weight=0.03):
    """各项按维度或字符平均，防止字数变化改变损失的隐含权重。"""
    zero = result["logits"].new_zeros((), dtype=torch.float32)
    if "mean" not in result:
        return zero, {"kl": 0.0, "bow": 0.0, "contrast": 0.0}
    mean, log_variance = result["mean"].float(), result["log_variance"].float()
    kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
    global_log = F.log_softmax(result["global_bow"].float(), -1)
    local_log = F.log_softmax(result["line_bow"].float(), -1)
    bow = -(global_log.gather(1, target.flatten(1)).mean() + local_log.gather(2, target).mean()) / 2
    contrast = zero
    if "positive" in result and len(target) > 1:
        left = F.normalize(mean[:, 0], dim=-1)
        right = F.normalize(result["positive"].float(), dim=-1)
        similarity = left @ right.T / 0.15
        labels = torch.arange(len(target), device=target.device)
        contrast = (F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.T, labels)) / 2
    loss = beta * kl + bow_weight * bow + contrast_weight * contrast
    return loss, {"kl": kl.detach(), "bow": bow.detach(), "contrast": contrast.detach()}
