import json
import unittest

from compare import PILOT, classify, compare


class CompareTests(unittest.TestCase):
    def test_equal_sets_can_have_different_order_and_duplicate_markers(self):
        self.assertEqual(classify([1, 0, 0], [0, 1]), "same")

    def test_empty_proxy_is_distinct_from_a_partial_omission(self):
        self.assertEqual(classify([0, 1], []), "no proxy citation")
        self.assertEqual(classify([0, 1], [1]), "removed only")
        self.assertEqual(classify([1], [0, 1]), "added only")
        self.assertEqual(classify([0, 1], [1, 2]), "added and removed")

    def test_one_mismatch_changes_the_whole_answer(self):
        data = [{"query_id": 1, "document_ids": [0, 2], "sentences": [
            {"sentence_id": 1, "gemini": [0], "proxy": [0]},
            {"sentence_id": 2, "gemini": [2], "proxy": [0]},
        ]}]
        _, counts = compare(data)
        self.assertEqual(counts["same"], 1)
        self.assertEqual(counts["answers_same"], 0)
        data[0]["sentences"][1]["proxy"] = [1]
        with self.assertRaisesRegex(ValueError, "unknown document"):
            compare(data)

    def test_snapshot_matches_the_recorded_pilot(self):
        rows, counts = compare(json.loads(PILOT.read_text(encoding="utf-8")))
        self.assertEqual((counts["same"], len(rows)), (6, 11))
        self.assertEqual((counts["single_same"], counts["single"]), (2, 2))
        self.assertEqual((counts["multi_same"], counts["multi"]), (3, 8))
        self.assertEqual(counts["answers_same"], 5)
