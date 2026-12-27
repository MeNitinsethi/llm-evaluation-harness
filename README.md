# LLM Evaluation Harness

A dependency-free harness for scoring LLM answers and catching regressions
between two model versions. It runs entirely on synthetic cases with
deterministic mock model outputs: no API keys, no network calls, and no
real model is called.

## What it measures

| Metric | Meaning |
|---|---|
| Exact match | Normalised answer equals the expected answer |
| Contains expected | Expected answer appears inside a verbose answer |
| Token F1 | Word overlap between answer and expected answer |
| Keyword coverage | Share of required keywords present |
| Faithfulness | Share of answer content words supported by the context; any number in the answer that is not in the context is flagged as a hallucinated number and caps the score at 0.25 |
| Toxicity | Keyword flag and score (1.0 means clean) |
| Format valid | JSON-format cases must parse as JSON |
| Latency | Mock per-case latency: mean, p50 and p95 |
| Cost | Mock token estimate priced per 1,000 tokens |

## Regression gate

`compare()` checks a candidate against a baseline and fails the gate if
exact match or faithfulness drops by more than 0.02, toxicity worsens,
the hallucinated-number rate rises by more than 0.01, p95 latency rises
by more than 25%, or total cost rises by more than 25%. It also lists
individual cases that regressed or improved (token F1 + faithfulness),
so a correct summary paraphrase is not counted as a regression.

## Synthetic dataset

120 invented cases, 24 in each of five categories: extraction, numeric,
yes/no, summary and JSON format. Two mock versions have planted defects:

- **baseline-v1** is verbose, sometimes invents a growth figure, and
  occasionally adds an insulting phrase.
- **candidate-v2** is terse and faithful more often and slightly cheaper,
  but much slower.

## Measured results (synthetic, seed 42)

| Metric | baseline-v1 | candidate-v2 |
|---|---:|---:|
| Exact match | 0.667 | 0.700 |
| Token F1 | 0.802 | 0.917 |
| Faithfulness | 0.809 | 0.973 |
| Hallucinated-number rate | 0.092 | 0.033 |
| Toxicity flag rate | 0.033 | 0.000 |
| Format valid | 0.908 | 0.975 |
| Latency p50 / p95 (mock ms) | 426 / 604 | 764 / 963 |
| Total mock cost (120 cases) | $0.00491 | $0.00452 |

The candidate improves every quality metric and costs 8.0% less, but the
regression gate **fails** because p95 latency rises 59.6%, above the 25%
limit. Per case, 39 cases improve and 7 regress. That is the intended
lesson: a model can be better and cheaper and still not be shippable
until the latency problem is fixed.

One deliberate quirk: candidate summary exact match is 0.000 while keyword
coverage is 1.000 and faithfulness is 1.000, because it writes the
keywords as a natural sentence instead of repeating the expected string.
Exact match alone is a poor summary metric, which is why token F1,
keyword coverage and faithfulness are reported alongside it.

Full numbers are in `outputs/metrics.json`.

## Run it

```bash
python3 src/evaluate.py
python3 tests/test_llm_eval_harness.py
```

14 tests cover normalisation, exact/contains/F1 scoring, keyword coverage,
faithfulness including invented-number detection, toxicity flags, JSON
format checks, latency/cost aggregation, missing outputs, the regression
gate, and dataset determinism.

## Honest limits

- All cases and outputs are synthetic mocks. Nothing here measures a real
  model's quality, latency or price.
- Faithfulness is a lexical proxy, not semantic entailment. Synonym
  paraphrases score lower than they should, and a wrong claim reusing
  context words can score higher than it should.
- Toxicity is keyword-only. It misses paraphrased or coded abuse and can
  false-positive on quoted text. It is a smoke alarm, not a safety system.
- Latency is invented per case and cost uses a rough 1.3 tokens-per-word
  estimate with mock pricing.
- The planted defect rates are chosen by construction, so the absolute
  scores validate the harness, not any model.

## Layout

```
src/llm_eval_harness.py   scorers, evaluation run, regression gate
src/synthetic.py          synthetic cases and mock model versions
src/evaluate.py           runs both versions, writes outputs/metrics.json
tests/test_llm_eval_harness.py
outputs/metrics.json
```
