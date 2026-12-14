"""Offline tests for input boundaries, score filtering and document ranking."""

import math
import unittest

import proxy


class CharacterTokenizer:
    """Use one character per token so expected boundaries can be checked by hand."""

    def apply_chat_template(self, messages, **kwargs):
        return "<user>" + messages[0]["content"] + "</user><model>\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def convert_ids_to_tokens(self, token_id):
        return chr(token_id)


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "question": "Which stations?",
            "documents": [{"idx": 0, "text": "West"}, {"idx": 3, "text": "East"}],
            "fixed_answer": "West. East.",
            "units": [{"start": 0, "end": 5}, {"start": 6, "end": 11}],
        }

    def test_prompts_differ_only_in_document_blocks(self):
        proxy.validate(self.item)
        tok = CharacterTokenizer()
        full, without, blocks = proxy.prompts(tok, self.item)
        passage_text = "Document [0]:\nWest\n\nDocument [3]:\nEast\n\n"
        self.assertIn(passage_text, full)
        self.assertEqual(full.replace(passage_text, ""), without)
        self.assertIn("Question: Which stations?", without)
        _, targets, context = proxy.encode(tok, full, self.item, blocks)
        _, alt, _ = proxy.encode(tok, without, self.item, [])
        self.assertEqual([x["token_id"] for x in targets], [x["token_id"] for x in alt])
        self.assertEqual([x["unit"] for x in targets], [1] * 5 + [None] + [2] * 5)
        self.assertEqual("".join(x["piece"] for x in context if x["document_idx"] == 0),
                         "Document [0]:\nWest\n\n")

    def test_rejects_uncovered_text_and_original_markers(self):
        with self.assertRaises(ValueError):
            proxy.validate({**self.item, "units": self.item["units"][:1]})
        with self.assertRaisesRegex(ValueError, "citation"):
            proxy.validate({**self.item, "fixed_answer": "West [0]. East."})

    def test_cti_sampling_order_and_population_threshold(self):
        mean, final, ranked = proxy.select_cti([0.0, 1.0, 2.0])
        self.assertEqual(mean, 1)
        self.assertEqual(ranked, [2, 1])
        self.assertAlmostEqual(final, 1 + math.sqrt(2 / 3))

    def test_cci_uses_the_range_not_the_number_of_tokens(self):
        cutoff, filtered = proxy.filter_cci([2.0, 95.0, 100.0, 99.0])
        self.assertAlmostEqual(cutoff, 95.1)
        self.assertEqual(filtered, [0, 0, 100, 99])

    def test_only_final_positions_vote_and_empty_units_stay_empty(self):
        context = [{"document_idx": x} for x in [0, 0, 3, 5, 6]]
        rows = [
            {"unit": 1, "passes_final_cti": True, "filtered_context_scores": [2, 3, 4, 1, 2]},
            {"unit": 1, "passes_final_cti": True, "filtered_context_scores": [0, 1, 0, 0, 0]},
            {"unit": 2, "passes_final_cti": False, "filtered_context_scores": [9] * 5},
        ]
        first, second = proxy.aggregate(self.item["units"], context, rows)
        self.assertEqual(first["document_scores"], {0: 6, 3: 4, 5: 1, 6: 2})
        self.assertEqual(first["mirage_citations"], [0, 3, 6])
        self.assertEqual(second["mirage_citations"], [])


if __name__ == "__main__":
    unittest.main()
