"""用小型随机权重验证接口契约；这些输出不作为训练效果展示。"""

import unittest
import numpy as np
import torch
from shiyun.model import ModelConfig, make_model
from shiyun.generate import PoemGenerator
from shiyun.cloud import grow_cloud


class GenerationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(92)
        vocabulary = ["<PAD>", "<BOS>", "<UNK>", "<MASK>"] + list("春江花月夜山水清风新年快乐云雨梦人归来天地长明")
        model = make_model(ModelConfig(len(vocabulary), embedding=16, hidden=32, latent=8))
        cls.generator = PoemGenerator(model, vocabulary)
        cls.original = "春江花月夜\n山水清风来\n新年快乐云\n天地长明月"

    def test_arbitrary_positions_and_unequal_lines(self):
        fixed = {(1, 2): "月", (2, 5): "云", (3, 1): "新"}
        result = self.generator.generate(3, [3, 5, 4], fixed, seed=7).splitlines()
        self.assertEqual(list(map(len, result)), [3, 5, 4])
        for (row, column), char in fixed.items():
            self.assertEqual(result[row - 1][column - 1], char)

    def test_out_of_vocabulary_fixed_character_is_preserved(self):
        result = self.generator.generate(2, 3, {(1, 2): "龘"}, seed=7)
        self.assertEqual(result.splitlines()[0][1], "龘")

    def test_traditional_fixed_and_unedited_source_are_literal(self):
        generated = self.generator.generate(2, 3, {(1, 1): "樂"}, seed=7)
        self.assertEqual(generated.splitlines()[0][0], "樂")
        original = "春江花月夜\n山水清風來\n新年快樂雲\n天地長明月"
        result = self.generator.mutate_details(original, 853, {(1, 1): "樂"})
        editable = {tuple(value) for value in result["editable_positions"]}
        changed = result["poem"].splitlines()
        self.assertEqual(changed[0][0], "樂")
        for row, line in enumerate(original.splitlines(), 1):
            for column, char in enumerate(line, 1):
                if (row, column) not in editable and (row, column) != (1, 1):
                    self.assertEqual(changed[row - 1][column - 1], char)

    def test_matrix_and_seed_produce_the_same_new_poem(self):
        matrix = np.random.default_rng(123).standard_normal((5, 8))
        a = self.generator.mutate(self.original, 123)
        b = self.generator.mutate(self.original, matrix)
        self.assertEqual(a, b)
        self.assertNotEqual(a, self.original)
        self.assertEqual(list(map(len, a.splitlines())), [5] * 4)

    def test_surface_aliases_count_only_actual_character_changes(self):
        import math
        vocabulary = ["<PAD>", "<BOS>", "<UNK>", "<MASK>", "干", "乾", "春", "月"]
        model = make_model(ModelConfig(len(vocabulary), embedding=16, hidden=32, latent=8))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.output.bias[vocabulary.index("乾")] = 12
        generator = PoemGenerator(model, vocabulary)
        for original in ["乾乾", "春乾乾乾乾\n乾乾乾乾乾\n乾乾乾乾乾\n乾乾乾乾乾"]:
            result = generator.mutate_details(original, 0)
            old, new = original.replace("\n", ""), result["poem"].replace("\n", "")
            actual_changes = sum(a != b for a, b in zip(old, new))
            self.assertGreaterEqual(actual_changes, max(1, math.ceil(len(old) * 0.12)))
            self.assertLessEqual(actual_changes, math.ceil(len(old) * 0.60))
            self.assertEqual(result["edit_ratio"], actual_changes / len(old))

    def test_repeated_matrix_is_reproducible(self):
        matrix = np.zeros((5, 8))
        self.assertEqual(self.generator.mutate(self.original, matrix), self.generator.mutate(self.original, matrix))

    def test_large_numeric_seed_survives_json_metadata(self):
        seed = 10**30 + 17
        result = self.generator.mutate_details(self.original, str(seed))
        self.assertEqual(result["seed"], str(seed))
        self.assertEqual(result["poem"], self.generator.mutate(self.original, seed))

    def test_custom_matrix_metadata_can_be_replayed(self):
        import json
        matrix = np.random.default_rng(715).normal(size=(5, 8))
        result = self.generator.mutate_details(self.original, matrix)
        restored = json.loads(json.dumps(result))
        self.assertIsNone(restored["seed"])
        self.assertEqual(result["poem"], self.generator.mutate(self.original, restored["matrix"]))

    def test_invalid_matrix_and_locked_poem_are_rejected(self):
        with self.assertRaises(ValueError):
            self.generator.mutate(self.original, np.zeros((4, 8)))
        with self.assertRaises(ValueError):
            self.generator.mutate(self.original, np.full((5, 8), np.nan))
        fixed = {(row + 1, col + 1): char for row, line in enumerate(self.original.splitlines()) for col, char in enumerate(line)}
        with self.assertRaises(ValueError):
            self.generator.mutate_details(self.original, 1, fixed)

    def test_mutation_respects_constraints_and_edit_budget(self):
        fixed = {(1, 1): "新", (2, 3): "月", (4, 5): "春"}
        result = self.generator.mutate_details(self.original, 17, fixed)
        lines = result["poem"].splitlines()
        for (row, col), char in fixed.items():
            self.assertEqual(lines[row - 1][col - 1], char)
        self.assertGreater(result["edit_ratio"], 0)
        self.assertLessEqual(result["edit_ratio"], 11 / 17)

    def test_unequal_source_lines_are_supported(self):
        original = "春江花\n山水清风来\n新年快乐"
        result = self.generator.mutate(original, 1)
        self.assertEqual(list(map(len, result.splitlines())), [3, 5, 4])

    def test_sparse_editing_preserves_unselected_original_positions(self):
        fixed = {(1, 1): "新"}
        result = self.generator.mutate_details(self.original, 853, fixed)
        editable = {tuple(coordinate) for coordinate in result["editable_positions"]}
        original, changed = self.original.splitlines(), result["poem"].splitlines()
        actual_changes = set()
        for row, line in enumerate(original, 1):
            for column, char in enumerate(line, 1):
                if (row, column) not in fixed and changed[row - 1][column - 1] != char:
                    actual_changes.add((row, column))
        self.assertTrue(actual_changes)
        self.assertTrue(actual_changes <= editable)
        self.assertNotIn((1, 1), editable)
        self.assertLessEqual(len(editable), 7)
        self.assertEqual(result["mutation_algorithm"], "sparse-latent-v1")

    def test_unknown_source_characters_have_a_literal_copy_path(self):
        for original in [self.original[:-1] + "龘", "\n".join(["龘" * 5] * 4)]:
            result = self.generator.mutate_details(original, 1)
            self.assertNotIn("<UNK>", result["poem"])
            self.assertEqual(list(map(len, result["poem"].splitlines())), [5] * 4)
            self.assertNotEqual(result["poem"], original)
            self.assertLessEqual(result["edit_ratio"], 0.6)

    def test_cloud_has_unique_nodes_and_valid_parentage(self):
        cloud = grow_cloud(self.generator, self.original, branching=2, depth=1, max_nodes=3,
                           seed=5, minimum_parent_similarity=-1, minimum_root_similarity=-1)
        ids = {node["id"] for node in cloud["nodes"]}
        self.assertGreaterEqual(len(ids), 2)
        self.assertEqual(len(ids), len(cloud["nodes"]))
        for node in cloud["nodes"][1:]:
            self.assertIn(node["parent"], ids)
            self.assertEqual(node["depth"], 1)
            self.assertIsNotNone(node["seed"])
            self.assertLess(node["seed"], 2**53)


if __name__ == "__main__":
    unittest.main()
