"""Run the synthetic evaluation and write outputs/metrics.json."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_eval_harness import Pricing, compare, evaluate  # noqa: E402
from synthetic import generate_cases, mock_outputs  # noqa: E402


def main() -> dict:
    cases = generate_cases(n_per_category=24, seed=42)
    pricing = Pricing(input_per_1k=0.001, output_per_1k=0.002)

    baseline = evaluate(
        cases, mock_outputs(cases, "baseline-v1"), pricing, "baseline-v1"
    )
    candidate = evaluate(
        cases, mock_outputs(cases, "candidate-v2"), pricing, "candidate-v2"
    )
    regression = compare(baseline, candidate)

    report = {
        "dataset": {
            "n_cases": len(cases),
            "categories": sorted({c.category for c in cases}),
            "synthetic": True,
            "seed": 42,
        },
        "pricing_mock_usd_per_1k_tokens": {
            "input": pricing.input_per_1k,
            "output": pricing.output_per_1k,
        },
        "baseline": {
            "summary": baseline["summary"],
            "by_category": baseline["by_category"],
        },
        "candidate": {
            "summary": candidate["summary"],
            "by_category": candidate["by_category"],
        },
        "regression": regression,
        "honest_limits": [
            "All cases and model outputs are synthetic mocks; no real model was called.",
            "Faithfulness is a lexical proxy, not semantic entailment; paraphrases with synonyms score lower than they should.",
            "Toxicity is keyword-only and misses paraphrased or coded abuse.",
            "Latency and cost are mock figures, not measurements of any provider.",
            "Exact match penalises correct but verbose answers; contains_expected and token F1 are reported alongside it.",
        ],
    }

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    for name, result in (("baseline-v1", baseline), ("candidate-v2", candidate)):
        s = result["summary"]
        print(
            f"{name}: exact={s['exact_match']:.3f} f1={s['token_f1']:.3f} "
            f"faithfulness={s['faithfulness']:.3f} "
            f"hallucinated_numbers={s['hallucinated_number_rate']:.3f} "
            f"toxicity_flags={s['toxicity_flag_rate']:.3f} "
            f"p95_ms={s['latency_ms_p95']:.0f} cost=${s['total_cost_usd']:.4f}"
        )
    print(
        f"regression gate passed: {regression['gate_passed']} "
        f"(failed: {regression['failed_gates'] or 'none'}; "
        f"case regressions={regression['n_case_regressions']}, "
        f"improvements={regression['n_case_improvements']})"
    )
    print(f"wrote {os.path.normpath(out_path)}")
    return report


if __name__ == "__main__":
    main()
