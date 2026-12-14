"""Separate inline citations from the words a proxy model will score."""

import argparse
import json
import re
from pathlib import Path


MARKER = re.compile(r"\[(0|[1-9][0-9]*)\]")
GROUP = re.compile(r"\[(?:0|[1-9][0-9]*)\](?:[ \t]*,?[ \t]*\[(?:0|[1-9][0-9]*)\])*")


def prepare(record):
    """Keep punctuation and spaces outside citation groups exactly as supplied."""
    documents, seen = [], set()
    for doc in record["documents"]:
        idx = doc["idx"]
        if type(idx) is not int or idx < 0 or idx in seen:
            raise ValueError(f"Invalid or duplicate document ID {idx!r}")
        if not isinstance(doc["text"], str) or not doc["text"].strip():
            raise ValueError(f"Missing text in document {idx}")
        seen.add(idx)
        documents.append({"idx": idx, "text": doc["text"]})
    if not documents or not isinstance(record["question"], str) or not record["question"].strip():
        raise ValueError("Provide a question and at least one document.")
    sentences = record["sentences"]
    if not isinstance(sentences, list) or not sentences:
        raise ValueError("Supply the original answer as a non-empty list of sentences.")
    fixed, units, references = "", [], []
    for number, sentence in enumerate(sentences, start=1):
        if not isinstance(sentence, str):
            raise ValueError(f"Expected text for sentence {number}")
        ids = [int(n) for n in MARKER.findall(sentence)]
        if not set(ids) <= seen:
            raise ValueError(f"Unknown citation in sentence {number}")
        text = GROUP.sub("", sentence)
        if "[" in text or "]" in text or not any(c.isalnum() for c in text):
            raise ValueError(f"Check the text and bracket format of sentence {number}")
        if fixed:
            fixed += " "
        start = len(fixed)
        fixed += text
        units.append({"start": start, "end": len(fixed)})
        references.append(ids)
    proxy_input = {"question": record["question"], "documents": documents,
                   "fixed_answer": fixed, "units": units}
    return proxy_input, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    item, refs = prepare(json.loads(args.source.read_text(encoding="utf-8")))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("fixed_answer.json", item), ("original_citations.json", refs)):
        path = args.out_dir / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
