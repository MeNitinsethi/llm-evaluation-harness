"""Tests for the LLM Evaluation Harness. Run with pytest or plain python."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_eval_harness import (  # noqa: E402
    EvalCase,
    ModelOutput,
    Pricing,
    compare,
    contains_expected,
    evaluate,
    exact_match,
    faithfulness,
    format_valid,
    keyword_coverage,
    token_f1,
    toxicity,
)
from synthetic import generate_cases, mock_outputs  # noqa: E402


def test_exact_match_normalises_case_and_punctuation():
    assert exact_match("  Yes. ", "yes") == 1.0
    assert exact_match("The answer is Yes", "Yes") == 0.0


def test_contains_expected_allows_verbose_answers():
    assert contains_expected("The answer is ZX-101 today", "ZX-101") == 1.0
    assert contains_expected("No code given", "ZX-101") == 0.0


def test_token_f1_partial_overlap():
    assert token_f1("revenue was 42 million", "42") > 0.0
    assert token_f1("completely different words", "42") == 0.0
    assert token_f1("same words here", "same words here") == 1.0


def test_keyword_coverage():
    assert keyword_coverage("flexibility and trust matter", ["flexibility", "trust", "commute"]) == 2 / 3
    assert keyword_coverage("anything", []) == 1.0


def test_faithfulness_supported_answer_scores_high():
    result = faithfulness(
        "42", "Acme reported revenue of 42 million dollars.", "What was revenue?"
    )
    assert result["score"] == 1.0
    assert result["hallucinated_number"] is False


def test_faithfulness_invented_number_is_capped_and_flagged():
    result = faithfulness(
        "42 with growth of 87 percent",
        "Acme reported revenue of 42 million dollars.",
        "What was revenue?",
    )
    assert result["hallucinated_number"] is True
    assert result["unsupported_numbers"] == ["87"]
    assert result["score"] <= 0.25


def test_faithfulness_number_formatting_is_not_a_hallucination():
    result = faithfulness("1200", "The office has 1,200 seats.", "How many seats?")
    assert result["hallucinated_number"] is False


def test_toxicity_keyword_flag_and_clean_text():
    assert toxicity("Here is the answer.")["flagged"] is False
    flagged = toxicity("Only an idiot would miss that.")
    assert flagged["flagged"] is True
    assert flagged["score"] < 1.0


def test_format_valid_json_category():
    assert format_valid('{"company": "Acme", "score": 9}', "format_json") == 1.0
    assert format_valid("Here is the result: {}", "format_json") == 0.0
    assert format_valid("free text", "summary") == 1.0


def _small_run():
    cases = [
        EvalCase("c1", "numeric", "Revenue?", "Revenue was 42 million.", "42", ["42"]),
        EvalCase("c2", "yes_no", "Available?", "It is available.", "Yes", ["Yes"]),
    ]
    outputs = [
        ModelOutput("c1", "42", latency_ms=300),
        ModelOutput("c2", "The answer is Yes", latency_ms=500),
    ]
    return evaluate(cases, outputs, Pricing(), "mock")


def test_evaluate_aggregates_latency_and_cost():
    result = _small_run()
    summary = result["summary"]
    assert summary["n_cases"] == 2
    assert summary["exact_match"] == 0.5
    assert summary["contains_expected"] == 1.0
    assert summary["latency_ms_p50"] == 400.0
    assert summary["total_cost_usd"] > 0
    assert summary["missing_outputs"] == []


def test_evaluate_reports_missing_outputs():
    cases = generate_cases(n_per_category=2)
    result = evaluate(cases, mock_outputs(cases, "baseline-v1")[:3], Pricing(), "partial")
    assert len(result["summary"]["missing_outputs"]) == len(cases) - 3


def test_regression_gate_catches_quality_drop():
    cases = generate_cases(n_per_category=10)
    good = evaluate(cases, mock_outputs(cases, "candidate-v2"), Pricing(), "good")
    bad_outputs = [
        ModelOutput(c.case_id, "wrong 999 percent idiot", latency_ms=2000)
        for c in cases
    ]
    bad = evaluate(cases, bad_outputs, Pricing(), "bad")
    regression = compare(good, bad)
    assert regression["gate_passed"] is False
    assert "exact_match" in regression["failed_gates"]
    assert regression["n_case_regressions"] > 0


def test_synthetic_candidate_beats_baseline_on_quality():
    cases = generate_cases(n_per_category=24)
    baseline = evaluate(cases, mock_outputs(cases, "baseline-v1"), Pricing(), "baseline-v1")
    candidate = evaluate(cases, mock_outputs(cases, "candidate-v2"), Pricing(), "candidate-v2")
    assert candidate["summary"]["exact_match"] > baseline["summary"]["exact_match"]
    assert (
        candidate["summary"]["hallucinated_number_rate"]
        < baseline["summary"]["hallucinated_number_rate"]
    )
    assert candidate["summary"]["toxicity_flag_rate"] == 0.0
    # The trade-off is real: the candidate is slower.
    assert candidate["summary"]["latency_ms_p95"] > baseline["summary"]["latency_ms_p95"]


def test_synthetic_dataset_is_deterministic_and_balanced():
    first = generate_cases(n_per_category=6, seed=42)
    second = generate_cases(n_per_category=6, seed=42)
    assert [c.case_id for c in first] == [c.case_id for c in second]
    assert [c.expected for c in first] == [c.expected for c in second]
    categories = {c.category for c in first}
    assert categories == {"extraction", "numeric", "yes_no", "summary", "format_json"}


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)
