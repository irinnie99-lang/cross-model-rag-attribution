# Cross-model citation attribution for RAG

**Can an open model identify which passages matter for an answer written by a closed model?**

In this master's thesis pilot, Gemini wrote an answer with citations. I kept its wording fixed, removed the citation markers, and used Gemma 3 with an adaptation of [MIRAGE](https://aclanthology.org/2024.emnlp-main.347/) to assign citations to the same sentences. This lets me compare the two sets of document choices without changing the claims being cited.

## Try the pilot on a laptop

Run these commands from the repository root with Python 3.11. Both use the standard library and saved measurements. No API key, model download or GPU is needed.

```bash
python3 compare.py
python3 replay.py
```

[compare.py](compare.py) reads the [citation IDs](examples/pilot_citations.json) for all ten questions. It treats `[1][2]` and `[2][1]` as the same set. A whole answer counts as a match only when every sentence matches.

| What matched? | Exact agreement |
| --- | ---: |
| Sentences | 6 of 11 |
| Complete answers | 5 of 10 |
| Answers with one passage available | 2 of 2 |
| Answers with multiple passages available | 3 of 8 |

Two of the five matching answers had only one passage to choose from. On the other eight questions, three answers matched throughout. This small pilot measures agreement. To judge whether the citations support a claim, a reviewer still needs to read the passages. To test whether they influenced Gemini, we would need further experiments, such as changing the evidence and observing how Gemini responds.

## Trace one disagreement

For **q1457**, Gemini gave a date and cited passages `[1][3][4][6]`. The proxy selected `[5]`. Why?

1. [replay.py](replay.py) loads the [saved token scores](examples/q1457_scores.json). Of the two answer positions selected for gradient analysis, only position 9, the token for *August*, clears the final threshold.
2. One input token survives the gradient filter at that position. It corresponds to *subcontinent* in passage 5. That passage does not give the full date.
3. Passage 5 therefore receives the only positive score. The proxy also has a three-citation limit, so an exact match to the four original citations was impossible even before scoring.

The replay recomputes the thresholds and document ranking from the original numerical values. It includes no passage text. The example illustrates why a strong gradient alone cannot verify a factual claim.

## How Gemma scores an answer it did not write

Gemma sees the question, passages and the beginning of the fixed answer. At each position it scores the next token already supplied by Gemini. This is called **teacher forcing**. All probabilities and gradients come from Gemma. The original citation choices stay outside the model input.

| Step | What [proxy.py](proxy.py) computes |
| --- | --- |
| Context-sensitive token identification (CTI) | Compare Gemma's full next-token distributions with and without the passage blocks using `KL(P_without ‖ P_with)`. Preselect positions at or above the mean. Only positions at or above the mean plus one population standard deviation contribute to the final ranking. |
| Context cue identification (CCI) | Sample a reference token without passages. With passages, take the gradient of the target minus reference log probability with respect to the input embeddings. When the two tokens coincide, subtract the fixed no-context target log probability instead. |
| Citation assignment | Take the L2 norm of each input gradient in the passage blocks, including headers and separators. Keep values at least `min + 0.95 × (max − min)` for that answer position. Sum them by document within each sentence and return up to three positive-scoring documents. |

## Try your own fixed answer

The [reading group example](examples/cited_answer.json) is fictional and separate from the HAGRID results. It shows the full input format. Each sentence is a string. Use separate numeric markers such as `[0], [1]` and keep the original document IDs.

```bash
python3 prepare.py examples/cited_answer.json --out-dir outputs/demo
python3 proxy.py --input outputs/demo/fixed_answer.json --check-only
python3 -m unittest discover -s tests
```

[prepare.py](prepare.py) joins the supplied sentences with one space. It removes markers and separators within a citation group, preserving the rest of the text, including a space before a period. It stores original citations separately in `original_citations.json`. The [fixed input](examples/fixed_answer.json) contains the question, passages, answer and sentence boundaries. Offsets count Python characters and exclude the end index.

### Optional GPU run

Use an environment with a BF16-capable CUDA GPU and a local [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) snapshot, including the tokenizer and generation configuration. The pilot used Python 3.11, PyTorch 2.6.0 with CUDA 12.4, and checkpoint revision `093f9f388b31de276ce2de164bdc2081324b9767`. Install the matching CUDA build of PyTorch for your system, then run the following with your own model path.

```bash
python3 -m pip install -r requirements-gpu.txt
python3 proxy.py --input examples/fixed_answer.json \
  --model-dir /path/to/gemma-3-4b-it --output outputs/attribution.json
```

Inspect `units[].mirage_citations` and `units[].document_scores` first. The `cti`, `cci` and `context_tokens` arrays provide the token evidence. The script refuses inputs above 2,048 tokens. It samples one reference token per preselected position with seed 42, temperature 0.7, top-p 0.95 and the checkpoint's top-k setting. The proxy never regenerates the answer.

## Scope and provenance

- **Sample.** I used the English [HAGRID development split](https://huggingface.co/datasets/miracl/hagrid/tree/main/hagrid-v1.0-en). I excluded a debugging question (3120), sampled 20 IDs in file order with Python's `random.Random(42).sample`, and used the first 10. The inputs contained 1–6 preselected passages per question.
- **Answers.** The pilot used one new cited answer per question from `gemini-3.5-flash-lite`. The original HAGRID annotations apply to other answers. The repository provides the resulting citation IDs and one numerical trace, without raw responses, model weights or API calls.
- **Method.** This is a compact PyTorch adaptation of [Qi et al. (2024)](https://aclanthology.org/2024.emnlp-main.347/). It follows the [MIRAGE implementation](https://github.com/Betswish/MIRAGE/tree/3471fdf95ddf550687e3cb86769b66136370876e) for the KL direction and log-probability contrast. It uses Gemma's chat template and explicit character spans. The [upstream license](LICENSES/MIRAGE.txt) is included for attribution.
- **Verification.** Replaying the saved scores recovers the original document rankings for all 11 sentences. The compact GPU runner has not been rerun end to end on those inputs. Full-sequence and prefix-only forward passes showed some numerical differences in the original pilot. Their impact on citation choices is still open.
