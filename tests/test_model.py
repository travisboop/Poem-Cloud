"""检查因果性、增量解码一致性和梯度，而不只检查张量维度。"""

import unittest
import torch
from shiyun.model import ModelConfig, ShiyunModel, MASK, BOS, auxiliary_loss, flatten_poem


class ModelMechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(47)
        self.model = ShiyunModel(ModelConfig(vocab_size=50, embedding=16, hidden=32, latent=8)).eval()
        self.tokens = torch.randint(4, 50, (1, 4, 5))

    def test_future_unknown_characters_cannot_change_previous_logits(self):
        other = self.tokens.clone()
        other[:, 2:] = torch.randint(4, 50, other[:, 2:].shape)
        with torch.no_grad():
            a = self.model(self.tokens)["logits"]
            b = self.model(other)["logits"]
        torch.testing.assert_close(a[:, :10], b[:, :10], atol=1e-6, rtol=1e-5)

    def check_incremental(self, widths=None, use_latent=False):
        model, tokens = self.model, self.tokens
        actual_widths = widths or [5] * 4
        template = torch.full_like(tokens, MASK)
        template[:, -1, 1] = 11
        with torch.no_grad():
            expected = model(tokens, template, latent_fraction=float(use_latent), sample=False, widths=widths)["logits"]
            known = model.encode_template(template, widths)
            z = model.encode(tokens, widths=widths)[0] if use_latent else torch.zeros(1, 5, 8)
            mode = torch.full((1, 1, 1), float(use_latent))
            hidden = planner_state = None
            previous = torch.tensor([BOS])
            result, index = [], 0
            for line, width in enumerate(actual_widths):
                summary = torch.zeros(1, 1, 32) if line == 0 else model.summarize_lines(tokens[:, line - 1:line, :actual_widths[line - 1]])
                plan, planner_state = model.plan(z[:, :1], z[:, line + 1:line + 2], known["line_context"][:, line:line + 1], summary, mode, planner_state)
                for column in range(width):
                    output, hidden = model.step(previous, index, plan, z, mode, known, hidden)
                    result.append(output)
                    previous = tokens[:, line, column]
                    index += 1
            actual = torch.stack(result, 1)
        torch.testing.assert_close(expected, actual, atol=2e-6, rtol=2e-5)

    def test_incremental_matches_full_language_branch(self):
        self.check_incremental()

    def test_incremental_matches_full_variational_branch(self):
        self.check_incremental(use_latent=True)

    def test_unequal_lines_have_no_padding_in_generation(self):
        self.check_incremental(widths=[3, 5, 4, 2], use_latent=True)

    def test_all_joint_losses_have_finite_gradients(self):
        self.model.train()
        tokens = self.tokens.expand(3, -1, -1).clone()
        result = self.model(tokens, latent_fraction=1, contrastive=True)
        loss = torch.nn.functional.cross_entropy(result["logits"].transpose(1, 2), tokens.flatten(1))
        extra, _ = auxiliary_loss(result, tokens)
        (loss + extra).backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
