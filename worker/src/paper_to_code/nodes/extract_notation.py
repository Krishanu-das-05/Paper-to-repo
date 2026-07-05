"""Extract notation table from a parsed paper.

Uses the LLM to identify symbol → definition → where introduced mappings
from the parsed paper content. The notation table is passed to all later nodes.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from paper_to_code.clients.llm import get_langfuse_handler, get_llm
from paper_to_code.models.artifacts import NotationTable
from paper_to_code.models.pipeline import PipelineState

_MAX_RETRIES = 2

_SYSTEM_PROMPT = """\
You are a precise academic notation extractor. Given sections of a research paper, \
identify ALL mathematical symbols/notation used and produce a structured notation table.

For each symbol, provide:
1. The symbol exactly as used (LaTeX form preferred, e.g. \\pi_{\\theta})
2. Its definition/meaning in plain English
3. Where it is first introduced (section title or equation number, e.g. "Eq. 4" or "Section 3")

Rules:
- Include Greek letters, subscripted variables, function names, and operators
- Include both standalone symbols (θ) and composed expressions (π_θ) if they have distinct meanings
- Do NOT include standard operators (+, -, =) unless given special meaning
- Be precise about subscripts and superscripts
- If a symbol appears in an equation, reference the equation number
- Include at minimum: all symbols appearing in the main loss/objective function
- The "symbol" field must be a SHORT symbol or expression (e.g. "Z(x)"), NOT a full equation
- For partition functions or normalizing constants, note tractability

Output valid JSON only. No markdown fencing, no commentary.
Format:
{"entries": [{"symbol": "...", "definition": "...", "introduced_in": "..."}]}
"""

_RETRY_PROMPT = """\
Your previous response failed JSON/schema validation with this error:

{error}

Please output ONLY valid JSON matching this exact schema:
{{"entries": [{{"symbol": "string", "definition": "string", "introduced_in": "string"}}]}}

Try again with the same notation extraction task.
"""


def _build_paper_content(state: PipelineState) -> str:
    parsed = state.parsed_paper
    if not parsed:
        raise ValueError("No parsed paper available")

    parts: list[str] = []
    for section in parsed.sections:
        if section.title.lower() in ("references", "acknowledgements", "acknowledgments"):
            continue
        parts.append(f"\n## {section.title}\n")
        for para in section.paragraphs:
            parts.append(para.text)
            for eq in para.equations:
                if eq.latex:
                    parts.append(f"  [Equation {eq.number}]: {eq.latex}")
                elif eq.pdf_context:
                    parts.append(f"  [Equation {eq.number}]: {eq.pdf_context}")

    return "\n".join(parts)


def _parse_and_validate(content: str) -> NotationTable:
    """Parse JSON string and validate against NotationTable schema."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    data = json.loads(cleaned)
    return NotationTable(**data)


def extract_notation(state: PipelineState) -> dict:
    """Extract notation table from parsed paper using LLM with validation retries."""
    content = _build_paper_content(state)

    llm = get_llm()
    langfuse = get_langfuse_handler()
    callbacks = [langfuse] if langfuse else []

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"Extract all notation from this paper:\n\n{content}"),
    ]

    last_error: str = ""

    for attempt in range(_MAX_RETRIES + 1):
        if attempt > 0:
            messages.append(HumanMessage(content=_RETRY_PROMPT.format(error=last_error)))

        response = llm.invoke(messages, config={"callbacks": callbacks})
        raw = response.content
        response_text = raw if isinstance(raw, str) else str(raw)

        try:
            table = _parse_and_validate(response_text)
            table = _postprocess(table)
            return {"notation_table": table}
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            messages.append(response)

    raise ValueError(
        f"Failed to get valid notation table after {_MAX_RETRIES + 1} attempts. "
        f"Last error: {last_error}"
    )


def _postprocess(table: NotationTable) -> NotationTable:
    """Remove entries where the symbol is a full equation rather than a short symbol."""
    filtered = []
    for e in table.entries:
        if len(e.symbol) > 60:
            continue
        if "=" in e.symbol:
            continue
        if e.symbol.startswith("\\max") or e.symbol.startswith("\\min"):
            continue
        filtered.append(e)
    return NotationTable(entries=filtered)
