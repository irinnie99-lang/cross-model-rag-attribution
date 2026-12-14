import json
import unittest
from pathlib import Path

from prepare import prepare


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((EXAMPLES / "cited_answer.json").read_text(encoding="utf-8"))

    def test_example_and_offsets(self):
        item, refs = prepare(self.record)
        self.assertEqual(item, json.loads((EXAMPLES / "fixed_answer.json").read_text(encoding="utf-8")))
        self.assertEqual(refs, [[1], [0]])
        spans = [item["fixed_answer"][s["start"]:s["end"]] for s in item["units"]]
        self.assertEqual(spans, ["The Willow reading group meets on Thursday at 6 pm .",
                                 "It will meet in Room 17 ."])

    def test_change_only_citations(self):
        self.record["sentences"] = ["On June 1, 2025 [0], [1][2]."]
        first, ids = prepare(self.record)
        self.assertEqual(ids, [[0, 1, 2]])
        self.assertEqual(first["fixed_answer"], "On June 1, 2025 .")
        self.record["sentences"] = ["On June 1, 2025 [2]."]
        second, _ = prepare(self.record)
        self.assertEqual(first, second)

    def test_unknown_or_ambiguous_marker(self):
        for marker in ["[99]", "[1,2]", "[[1]]", "[01]"]:
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                prepare({**self.record, "sentences": [f"Room 17 {marker}."]})
