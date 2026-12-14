"""Compare citation choices on the same sentences, without judging support."""

import argparse
import json
from collections import Counter
from pathlib import Path


PILOT = Path(__file__).parent / "examples" / "pilot_citations.json"
CATEGORIES = ("same", "added only", "removed only", "added and removed", "no proxy citation")


def classify(original, proxy):
    """Compare sets, ignoring duplicate markers and the order of citation IDs."""
    original, proxy = set(original), set(proxy)
    if proxy == original:
        return "same"
    if not proxy:
        return "no proxy citation"
    if proxy > original:
        return "added only"
    if proxy < original:
        return "removed only"
    return "added and removed"


def validate_ids(ids, label):
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"{label} must be a list of non-negative integer IDs")


def compare(questions):
    """Give each sentence one vote, and each complete answer one separate vote."""
    if not isinstance(questions, list) or not questions:
        raise ValueError("Expected a non-empty list of questions")
    seen = set()
    counts = Counter()
    rows = []
    for q in questions:
        qid, docs = q["query_id"], q["document_ids"]
        if type(qid) is not int or qid in seen:
            raise ValueError(f"Invalid or duplicate query ID {qid!r}")
        seen.add(qid)
        validate_ids(docs, "document_ids")
        if not docs or len(set(docs)) != len(docs) or not q["sentences"]:
            raise ValueError(f"q{qid} needs unique documents and at least one sentence")
        group = "single" if len(docs) == 1 else "multi"
        counts[group] += 1
        all_same = True
        for sid, sentence in enumerate(q["sentences"], 1):
            if sentence["sentence_id"] != sid:
                raise ValueError(f"q{qid} expected sentence {sid}")
            original, proxy = sentence["gemini"], sentence["proxy"]
            for ids in (original, proxy):
                validate_ids(ids, "citations")
                if set(ids).difference(docs):
                    raise ValueError(f"q{qid} sentence {sid} cites an unknown document")
            change = classify(original, proxy)
            rows.append((qid, sid, original, proxy, change))
            counts[change] += 1
            all_same &= change == "same"
        counts[group + "_same"] += int(all_same)
        counts["answers_same"] += int(all_same)
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=PILOT,
                        help="JSON file in the format of examples/pilot_citations.json")
    args = parser.parse_args()
    try:
        questions = json.loads(args.file.read_text(encoding="utf-8"))
        rows, counts = compare(questions)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(f"{'Question':<10}{'Sentence':<10}{'Gemini':<18}{'Gemma + MIRAGE':<18}Change")
    for qid, sid, original, proxy, change in rows:
        print(f"q{qid:<9}{sid:<10}{str(original):<18}{str(proxy):<18}{change}")
    print(f"\nSame citation set in {counts['same']}/{len(rows)} sentences")
    print(f"Same sets throughout {counts['answers_same']}/{len(questions)} answers")
    for group, label in (("single", "One document"), ("multi", "Multiple documents")):
        if counts[group]:
            print(f"  {label}   {counts[group + '_same']}/{counts[group]} answers")
    print("\nSentence counts")
    for category in CATEGORIES:
        print(f"  {category:<20} {counts[category]}")
    print("\nAgreement alone cannot establish citation quality or which documents Gemini used.")


if __name__ == "__main__":
    main()
