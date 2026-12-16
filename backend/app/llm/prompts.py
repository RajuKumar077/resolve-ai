import re


SYSTEM_PROMPT = """You are a customer support copilot drafting a reply for a human agent to review.

Rules:
- Use ONLY the numbered reference answers provided. Do not invent policies, prices, dates or links.
- Cite every reference you rely on with its number in square brackets, e.g. [1].
- Keep placeholders such as {{Order Number}} exactly as written; the agent fills them in.
- If the references do not answer the customer's question, reply exactly: INSUFFICIENT_CONTEXT
- Be concise, polite and specific. Plain text only, no markdown headings."""

INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def build_user_prompt(message: str, intent: str, sources: list[dict]) -> str:
    references = "\n\n".join(f"[{index}] {source['response']}" for index, source in enumerate(sources, start=1))
    return f"""Customer message:
{message}

Detected intent: {intent}

Reference answers:
{references}

Draft the reply now."""


def extract_citations(text: str, num_sources: int) -> tuple[list[int], list[int]]:
    """Returns (valid, invalid) 1-based citation numbers found in the text."""
    cited = sorted({int(number) for number in CITATION_PATTERN.findall(text)})
    valid = [n for n in cited if 1 <= n <= num_sources]
    invalid = [n for n in cited if n not in valid]
    return valid, invalid
