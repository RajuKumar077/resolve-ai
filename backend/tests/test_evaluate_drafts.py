import json
from pathlib import Path

import pytest

from app.experiments.evaluate_drafts import judge_row, make_report, parse_judgement


class StubJudge:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, system, user):
        return self.answer


def valid_answer(**overrides):
    result = {
        "relevance": 5,
        "groundedness": 4,
        "citation_support": "supported",
        "reason": "The cited source supports the concise reply.",
        "unsupported_claims": [],
    }
    return json.dumps({**result, **overrides})


def test_parse_judgement_allows_model_preamble():
    parsed = parse_judgement("<think>Checking references.</think>\n" + valid_answer())

    assert parsed["relevance"] == 5
    assert parsed["citation_support"] == "supported"


@pytest.mark.parametrize(
    "answer",
    [
        "not json",
        valid_answer(relevance=6),
        valid_answer(groundedness=True),
        valid_answer(citation_support="maybe"),
        valid_answer(unsupported_claims="not an array"),
    ],
)
def test_parse_judgement_rejects_invalid_values(answer):
    with pytest.raises(ValueError):
        parse_judgement(answer)


def test_judge_row_skips_cases_without_draft():
    judged = judge_row({"draft": "", "draft_status": "out_of_scope"}, StubJudge("unused"))

    assert judged["judge_citation_support"] == "not_applicable"
    assert judged["judge_relevance_1_to_5"] == ""


def test_judge_row_marks_uncited_reply_as_missing_citation():
    judged = judge_row(
        {"draft": "Sign in to cancel it.", "citation_numbers": "[]"},
        StubJudge(valid_answer(citation_support="supported")),
    )

    assert judged["judge_citation_support"] == "missing"


def test_make_report_marks_ai_judgement_as_assistive_only():
    rows = [
        {
            "draft": "The answer [1].",
            "judge_relevance_1_to_5": "5",
            "judge_groundedness_1_to_5": "4",
            "judge_citation_support": "supported",
        },
        {
            "draft": "Unsupported answer.",
            "judge_relevance_1_to_5": "4",
            "judge_groundedness_1_to_5": "2",
            "judge_citation_support": "missing",
        },
    ]

    report = make_report(rows, "stub", Path("sample.csv"))

    assert report["human_review_complete"] is False
    assert report["cases_passing_assistive_gate"] == 1
    assert report["citation_support_counts"] == {"missing": 1, "supported": 1}
