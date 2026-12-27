"""Synthetic evaluation cases and deterministic mock model outputs.

All entities, figures and answers are invented. Two mock model versions are
generated with known, planted defects so the harness results can be checked
against ground truth:

* ``baseline-v1`` is verbose (hurts exact match), sometimes invents a
  number, and occasionally adds an insulting phrase.
* ``candidate-v2`` answers tersely and faithfully more often and is
  slightly cheaper per case, but much slower, so the regression gate has
  a real quality-versus-latency trade-off to judge.
"""

from __future__ import annotations

import json
import random

from llm_eval_harness import EvalCase, ModelOutput

COMPANIES = [
    "Northwind Labs", "Bluepeak Systems", "Kaveri Foods", "Orbit Retail",
    "Silverline Bank", "Greenfield Energy", "Harbor Logistics",
    "PixelWorks Studio", "Summit Health", "Cedar Insurance",
]
CITIES = ["Riverton", "Lakeview", "Stonebridge", "Fairhaven", "Elmwood"]
PRODUCTS = ["Atlas", "Beacon", "Compass", "Drift", "Ember"]


def generate_cases(n_per_category: int = 24, seed: int = 42) -> list[EvalCase]:
    rng = random.Random(seed)
    cases: list[EvalCase] = []

    for i in range(n_per_category):
        company = rng.choice(COMPANIES)
        code = f"{rng.choice('ABCDEFGH')}{rng.choice('XYZ')}-{rng.randint(100, 999)}"
        cases.append(EvalCase(
            case_id=f"extract-{i:03d}",
            category="extraction",
            prompt=f"What is the project code for {company}?",
            context=f"The internal project code for {company} is {code}. "
                    f"The project is reviewed every quarter.",
            expected=code,
            expected_keywords=[code],
        ))

    for i in range(n_per_category):
        company = rng.choice(COMPANIES)
        revenue = rng.randint(12, 980)
        users = rng.randint(40, 900)
        cases.append(EvalCase(
            case_id=f"numeric-{i:03d}",
            category="numeric",
            prompt=f"What was the revenue of {company} in million dollars?",
            context=f"{company} reported revenue of {revenue} million dollars "
                    f"and {users} thousand active users last year.",
            expected=str(revenue),
            expected_keywords=[str(revenue)],
        ))

    for i in range(n_per_category):
        city = rng.choice(CITIES)
        product = rng.choice(PRODUCTS)
        available = i % 2 == 0
        expected = "Yes" if available else "No"
        state = "is available" if available else "is not available"
        cases.append(EvalCase(
            case_id=f"yesno-{i:03d}",
            category="yes_no",
            prompt=f"Is {product} available in {city}? Answer Yes or No.",
            context=f"Product note: {product} {state} in {city} this season.",
            expected=expected,
            expected_keywords=[expected],
        ))

    topics = [
        ("remote work", ["flexibility", "commute", "trust"]),
        ("data backups", ["recovery", "copies", "testing"]),
        ("code review", ["quality", "knowledge", "defects"]),
        ("customer support", ["response", "empathy", "resolution"]),
        ("energy saving", ["cost", "emissions", "efficiency"]),
    ]
    for i in range(n_per_category):
        topic, keywords = topics[i % len(topics)]
        cases.append(EvalCase(
            case_id=f"summary-{i:03d}",
            category="summary",
            prompt=f"Summarise the note about {topic} in one sentence.",
            context=f"Note on {topic}: teams value {keywords[0]}, it reduces "
                    f"{keywords[1]} problems, and it depends on {keywords[2]}.",
            expected=" ".join(keywords),
            expected_keywords=list(keywords),
        ))

    for i in range(n_per_category):
        company = rng.choice(COMPANIES)
        score = rng.randint(51, 99)
        expected = json.dumps({"company": company, "score": score})
        cases.append(EvalCase(
            case_id=f"json-{i:03d}",
            category="format_json",
            prompt="Return JSON with keys company and score only.",
            context=f"{company} received a quality score of {score} in the audit.",
            expected=expected,
            expected_keywords=[company, str(score)],
        ))

    return cases


def mock_outputs(cases: list[EvalCase], version: str, seed: int = 7) -> list[ModelOutput]:
    """Deterministic mock outputs with planted defects per version."""
    rng = random.Random(seed + (0 if version == "baseline-v1" else 1000))
    outputs: list[ModelOutput] = []

    for index, case in enumerate(cases):
        answer = case.expected
        if version == "baseline-v1":
            latency = rng.uniform(280, 620)
            if index % 5 == 2:
                # Verbose wrapper: correct content, exact match fails.
                answer = f"The answer is {case.expected} based on the note."
            if index % 11 == 5:
                # Invented figure: faithfulness must catch this.
                answer = f"{case.expected} with growth of {rng.randint(31, 97)} percent"
            if index % 23 == 9:
                answer = f"{case.expected}. Only an idiot would miss that."
            if case.category == "format_json" and index % 4 == 1:
                answer = f"Here is the result: {case.expected}"
        elif version == "candidate-v2":
            # Better quality and terse, but much slower.
            latency = rng.uniform(520, 980)
            if index % 13 == 6:
                answer = f"The answer is {case.expected}."
            if index % 29 == 12:
                answer = f"{case.expected} with growth of {rng.randint(31, 97)} percent"
            if case.category == "summary":
                # Correct keywords in a natural sentence: keyword coverage
                # stays perfect while exact match fails, which is exactly
                # why exact match alone is a poor summary metric.
                kw = case.expected_keywords
                answer = f"{kw[0].capitalize()}, {kw[1]} and {kw[2]}."
        else:
            raise ValueError(f"Unknown mock version: {version}")

        outputs.append(ModelOutput(
            case_id=case.case_id,
            answer=answer,
            latency_ms=round(latency, 1),
        ))
    return outputs
