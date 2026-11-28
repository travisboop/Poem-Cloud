"""用确定性候选器检查诗云的规模、终止条件和流式通知。"""

import unittest

from app import integer
from shiyun.cloud import grow_cloud
from shiyun.generate import MutationConfig


class CandidateGenerator:
    model_sha256 = "test-candidates"
    mutation = MutationConfig()
    fixed = {}

    def __init__(self, duplicate=False):
        self.calls = 0
        self.duplicate = duplicate

    def mutate_details(self, poem, seed):
        self.calls += 1
        return {"poem": poem if self.duplicate else "春" + chr(0x4E00 + self.calls),
                "seed": seed, "similarity": 1.0, "repeat_ratio": 0.0, "base_nll": 1.0}

    def similarity(self, first, second):
        return 1.0


class CloudScaleTests(unittest.TestCase):
    def test_branching_and_depth_can_exceed_eight(self):
        wide = grow_cloud(CandidateGenerator(), "明月", branching=12, depth=1)
        self.assertEqual(len(wide["nodes"]), 13)
        self.assertEqual(wide["nodes"][0]["accepted_children"], 12)
        deep = grow_cloud(CandidateGenerator(), "明月", branching=1, depth=12)
        self.assertEqual(len(deep["nodes"]), 13)
        self.assertEqual(deep["nodes"][-1]["depth"], 12)

    def test_default_has_no_hidden_node_cap(self):
        cloud = grow_cloud(CandidateGenerator(), "明月", branching=3, depth=7)
        self.assertEqual(len(cloud["nodes"]), 3280)
        self.assertIsNone(cloud["config"]["max_nodes"])
        depths = {node["id"]: node["depth"] for node in cloud["nodes"]}
        for node in cloud["nodes"][1:]:
            self.assertEqual(node["depth"], depths[node["parent"]] + 1)

    def test_explicit_script_budget_is_still_respected(self):
        cloud = grow_cloud(CandidateGenerator(), "明月", branching=12, depth=12, max_nodes=5)
        self.assertEqual(len(cloud["nodes"]), 5)

    def test_large_requested_depth_does_not_allocate_empty_levels(self):
        cloud = grow_cloud(CandidateGenerator(duplicate=True), "明月", branching=1, depth=10**30)
        self.assertEqual(cloud["statistics"]["per_depth"], {"0": 1})
        self.assertEqual(cloud["config"]["depth"], str(10**30))
        root_only = grow_cloud(CandidateGenerator(), "明月", branching=10**30, depth=0)
        self.assertEqual(len(root_only["nodes"]), 1)

    def test_stream_starts_with_root_and_can_interrupt_generation(self):
        generator = CandidateGenerator()
        events = []

        def disconnected(event):
            events.append(event)
            if event["type"] == "progress":
                raise BrokenPipeError("browser stopped generation")

        with self.assertRaises(BrokenPipeError):
            grow_cloud(generator, "明月", branching=100, depth=100, on_event=disconnected)
        self.assertEqual(events[0]["type"], "node")
        self.assertIsNone(events[0]["node"]["parent"])
        self.assertEqual(generator.calls, 1)

    def test_invalid_counts_are_rejected_without_truncation(self):
        for values in ({"branching": 0}, {"branching": 1.5}, {"branching": True},
                       {"depth": -1}, {"depth": 1.5}, {"seed": -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                grow_cloud(CandidateGenerator(), "明月", **values)
        self.assertEqual(integer("9007199254740993", "种子"), 9007199254740993)
        for value in ("", "-1", "1.5", 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                integer(value, "代数")


if __name__ == "__main__":
    unittest.main()
