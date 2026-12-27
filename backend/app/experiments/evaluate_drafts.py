"""Use a local LLM judge to review draft relevance, grounding, and citations.

This is an assistive evaluation only. Human review remains the acceptance gate.
Run from backend/: python -m app.experiments.evaluate_drafts
"""

import argparse
import csv
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from app.llm.ollama import OllamaClient


logger = logging.getLogger(__name__)
JUDGE_SYSTEM = """You are a strict quality evaluator for customer-support reply drafts.
Judge only the supplied customer message, retrieved reference answers, citations, and draft.
Do not reward politeness or length by itself. Do not assume facts that are not in the references.

Return exactly one JSON object with these keys:
{
  \"relevance\": integer from 1 to 5,
  \"groundedness\": integer from 1 to 5,
  \"citation_support\": \"supported\" | \"partial\" | \"unsupported\" | \"missing\",
  \"reason\": short string,
  \"unsupported_claims\": array of short strings
}

Relevance: 1 means unrelated; 3 means partly answers; 5 directly and usefully answers the request.
Groundedness: 1 means mostly invented or contradicted; 3 mixes supported and unsupported claims;
5 means every material claim is supported by a supplied reference.
Citation support: supported means citations support all material claims; partial means they support
only some; unsupported means cited references do not support them; missing means no citation.
A draft with no factual claims may still have relevance, but cite any reference used."""


class Judge(Protocol):
    def generate(self, system: str, user: str) -> str: ...


def build_judge_prompt(row: dict[str, str]) -> str:
    sources = json.loads(row.get("retrieved_sources_json") or "[]")
    citations = json.loads(row.get("citation_numbers") or "[]")
    numbered_sources = [
        {
            "number": number,
            "intent": source.get("intent"),
            "instruction": source.get("instruction"),
            "answer": source.get("response"),
            "similarity_score": source.get("score"),
        }
        for number, source in enumerate(sources, start=1)
    ]
    return json.dumps(
        {
            "customer_message": row.get("customer_message", ""),
            "expected_intent": row.get("expected_intent", ""),
            "predicted_intent": row.get("predicted_intent", ""),
            "draft_status": row.get("draft_status", ""),
            "draft": row.get("draft", ""),
            "citation_numbers_in_draft": citations,
            "retrieved_references": numbered_sources,
        },
        ensure_ascii=False,
    )


def parse_judgement(text: str) -> dict:
    """Parse and validate one JSON judgement, including models that add a preamble."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Judge response did not contain a JSON object")
    try:
        result = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError("Judge response contained invalid JSON") from error

    for key in ("relevance", "groundedness"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"Judge field {key!r} must be an integer from 1 to 5")
    allowed_support = {"supported", "partial", "unsupported", "missing"}
    if result.get("citation_support") not in allowed_support:
        raise ValueError("Judge field 'citation_support' has an invalid value")
    if not isinstance(result.get("reason"), str):
        raise ValueError("Judge field 'reason' must be a string")
    claims = result.get("unsupported_claims")
    if not isinstance(claims, list) or not all(isinstance(claim, str) for claim in claims):
        raise ValueError("Judge field 'unsupported_claims' must be an array of strings")
    return result


def judge_row(row: dict[str, str], judge: Judge) -> dict[str, str]:
    if not row.get("draft", "").strip():
        return {
            "judge_relevance_1_to_5": "",
            "judge_groundedness_1_to_5": "",
            "judge_citation_support": "not_applicable",
            "judge_reason": "No draft was returned for this case.",
            "judge_unsupported_claims": "[]",
            "judge_error": "",
        }

    try:
        result = parse_judgement(judge.generate(JUDGE_SYSTEM, build_judge_prompt(row)))
        if not json.loads(row.get("citation_numbers") or "[]"):
            result["citation_support"] = "missing"
        return {
            "judge_relevance_1_to_5": str(result["relevance"]),
            "judge_groundedness_1_to_5": str(result["groundedness"]),
            "judge_citation_support": result["citation_support"],
            "judge_reason": result["reason"],
            "judge_unsupported_claims": json.dumps(result["unsupported_claims"], ensure_ascii=False),
            "judge_error": "",
        }
    except (ValueError, KeyError, TypeError) as error:
        return {
            "judge_relevance_1_to_5": "",
            "judge_groundedness_1_to_5": "",
            "judge_citation_support": "unscored",
            "judge_reason": "",
            "judge_unsupported_claims": "[]",
            "judge_error": str(error),
        }


def make_report(rows: list[dict[str, str]], judge_model: str, input_path: Path) -> dict:
    scored = [row for row in rows if row["judge_relevance_1_to_5"]]
    relevance = [int(row["judge_relevance_1_to_5"]) for row in scored]
    groundedness = [int(row["judge_groundedness_1_to_5"]) for row in scored]
    citation_counts = Counter(row["judge_citation_support"] for row in rows)
    passing = sum(
        int(row["judge_relevance_1_to_5"]) >= 4
        and int(row["judge_groundedness_1_to_5"]) >= 4
        and row["judge_citation_support"] == "supported"
        for row in scored
    )
    return {
        "evaluation_type": "local_llm_judge_assistance_only",
        "human_review_complete": False,
        "judge_model": judge_model,
        "input": str(input_path),
        "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cases_total": len(rows),
        "cases_with_draft": sum(bool(row.get("draft")) for row in rows),
        "cases_scored": len(scored),
        "cases_unscored": sum(row["judge_citation_support"] == "unscored" for row in rows),
        "mean_relevance_1_to_5": round(sum(relevance) / len(relevance), 3) if relevance else None,
        "mean_groundedness_1_to_5": round(sum(groundedness) / len(groundedness), 3) if groundedness else None,
        "citation_support_counts": dict(sorted(citation_counts.items())),
        "cases_passing_assistive_gate": passing,
        "assistive_gate": "relevance >= 4, groundedness >= 4, citation_support == supported",
        "note": "AI-judge estimates are not human approval and must be reviewed before tuning or deployment decisions.",
    }


def run(input_path: Path, details_path: Path, report_path: Path, judge: Judge, judge_model: str) -> dict:
    with input_path.open(newline="", encoding="utf-8-sig") as file:
        source_rows = list(csv.DictReader(file))
    if not source_rows:
        raise ValueError(f"No evaluation cases found in {input_path}")

    detail_rows = []
    total = len(source_rows)
    for index, source_row in enumerate(source_rows, start=1):
        detail = {**source_row, **judge_row(source_row, judge)}
        detail_rows.append(detail)
        logger.info("Judged draft case %s/%s", index, total)

    fields = list(detail_rows[0])
    with details_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    report = make_report(detail_rows, judge_model, input_path)
    report["details"] = str(details_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("eval/draft_review_sample.csv"))
    parser.add_argument("--details", type=Path, default=Path("eval/draft_review_ai_judged.csv"))
    parser.add_argument("--report", type=Path, default=Path("eval/draft_eval_report.json"))
    parser.add_argument("--judge-model", default="qwen3:8b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    judge = OllamaClient(args.ollama_url, args.judge_model, timeout=args.timeout, temperature=0.0)
    report = run(args.input, args.details, args.report, judge, args.judge_model)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
