"""Replay the document choice for q1457 from saved scores with no model or API."""

import json
from pathlib import Path

from compare import PILOT, classify
from proxy import aggregate, filter_cci, select_cti


def main():
    path = Path(__file__).parent / "examples" / "q1457_scores.json"
    case = json.loads(path.read_text(encoding="utf-8"))
    questions = json.loads(PILOT.read_text(encoding="utf-8"))
    question = next(q for q in questions if q["query_id"] == case["query_id"])
    sentence, = question["sentences"]
    context = [{"document_idx": doc} for doc, count in case["document_token_counts"]
               for _ in range(count)]
    scores = case["cti_scores"]
    mean, final, ranked = select_cti(scores)
    if ranked != [r["output_index"] for r in case["cci"]]:
        raise ValueError("The saved gradient rows do not match the CTI preselection.")
    print(f"q1457 | CTI mean {mean:.7f} | final threshold {final:.7f}")
    rows = []
    for row in case["cci"]:
        i = row["output_index"]
        cutoff, filtered = filter_cci(row["gradient_norms"])
        passed = scores[i] >= final
        print(f"  Answer token {i}: CTI {scores[i]:.7f}, CCI cutoff {cutoff:.7f}, "
              f"{'included' if passed else 'excluded'}")
        # This answer has a single sentence. Both preselected positions belong to it.
        rows.append({"unit": 1, "passes_final_cti": passed, "filtered_context_scores": filtered})
    result, = aggregate(case["units"], context, rows)
    predicted = result["mirage_citations"]
    print("Document scores:", result["document_scores"])
    print("Gemini:", sentence["gemini"], "| Proxy:", predicted,
          "|", classify(sentence["gemini"], predicted))
    if predicted != sentence["proxy"]:
        raise ValueError("The replay disagrees with the original pilot run.")


if __name__ == "__main__":
    main()
