"""Generate a grounded walkthrough of the paper section by section.

Every factual claim carries an anchor ({page, para_idx} or {eq_number}).
Claims that cannot be anchored are dropped or marked external.
One LLM call per section, Pydantic-validated with retry.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from paper_to_code.clients.llm import get_langfuse_handler, get_llm
from paper_to_code.models.artifacts import (
    Anchor,
    NotationTable,
    ParsedPaper,
    Section,
    Walkthrough,
    WalkthroughClaim,
    WalkthroughSection,
)
from paper_to_code.models.pipeline import PipelineState

_MAX_RETRIES = 2

_SKIP_SECTIONS = {
    "references",
    "acknowledgements",
    "acknowledgments",
    "author contributions",
}

_SYSTEM_PROMPT = """\
You are producing a grounded explanation of one section of a research paper. \
Your output teaches readers WHY each step matters — not just WHAT it says.

RULES:
1. Every factual claim MUST carry at least one anchor from the source material.
2. Anchors reference the source: {{"page": N, "para_idx": M}} or {{"eq_number": "K"}}.
3. If you want to add pedagogical context not literally in the paper, mark it \
{{"text": "...", "anchors": [], "external": true}}. Use sparingly (max 2 per section).
4. Do NOT paraphrase — explain. For each claim, say WHY this step is needed, \
what would break without it, or how it connects to the next step.
5. For equations: state what the equation means intuitively, which terms matter, \
and what the equation enables in the derivation.
6. Use the notation table to be precise about symbols.

OUTPUT FORMAT (valid JSON, no fencing):
{{"claims": [
  {{"text": "...", "anchors": [{{"page": 4, "para_idx": 0}}]}},
  {{"text": "...", "anchors": [{{"eq_number": "4"}}]}},
  {{"text": "...", "anchors": [], "external": true}}
]}}
"""

_SECTION_PROMPT = """\
## Section to explain: "{title}"

## Prior context (summary of previous sections):
{prior_summary}

## Notation table:
{notation}

## Section content:
{content}

Produce the grounded walkthrough for this section. Remember: every claim needs an anchor.
"""


def _format_notation(table: NotationTable | None) -> str:
    if not table or not table.entries:
        return "(no notation table available)"
    lines = []
    for e in table.entries[:30]:
        lines.append(f"- {e.symbol}: {e.definition} (introduced: {e.introduced_in})")
    return "\n".join(lines)


def _format_section_content(section: Section) -> str:
    parts = []
    for para in section.paragraphs:
        parts.append(
            f"[page {para.page}, para_idx {para.para_idx}] {para.text}"
        )
        for eq in para.equations:
            latex_str = eq.latex if eq.latex else eq.pdf_context
            parts.append(f"  → Equation ({eq.number}): {latex_str}")
    return "\n\n".join(parts)


def _is_appendix(title: str) -> bool:
    t = title.strip().lower()
    if t.startswith(("a ", "b ", "c ", "d ", "e ")):
        if len(t) > 2 and t[1] == " " and t[0].isalpha():
            return True
    if "appendix" in t:
        return True
    return False


def _should_skip(section: Section) -> bool:
    t = section.title.strip().lower().rstrip(".")
    if t in _SKIP_SECTIONS:
        return True
    if _is_appendix(section.title):
        return True
    if t == "preamble":
        return True
    return False


def _build_valid_anchors(parsed: ParsedPaper) -> set[str]:
    """Build a set of valid anchor keys for verification."""
    valid = set()
    for section in parsed.sections:
        for para in section.paragraphs:
            valid.add(f"page:{para.page},para_idx:{para.para_idx}")
            for eq in para.equations:
                if eq.number:
                    valid.add(f"eq:{eq.number}")
    return valid


def _verify_anchor(anchor: Anchor, valid_anchors: set[str]) -> bool:
    if anchor.eq_number:
        return f"eq:{anchor.eq_number}" in valid_anchors
    if anchor.page is not None and anchor.para_idx is not None:
        return f"page:{anchor.page},para_idx:{anchor.para_idx}" in valid_anchors
    return False


def _parse_claims(response_text: str) -> list[WalkthroughClaim]:
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    data = json.loads(cleaned)
    claims_data = data.get("claims", data) if isinstance(data, dict) else data

    claims = []
    for item in claims_data:
        anchors_raw = item.get("anchors", [])
        is_external = item.get("external", False)

        anchors = []
        for a in anchors_raw:
            anchors.append(Anchor(
                page=a.get("page", 0),
                para_idx=a.get("para_idx"),
                eq_number=a.get("eq_number"),
            ))

        if not anchors and not is_external:
            continue

        claim = WalkthroughClaim(
            text=item["text"],
            anchors=anchors,
            external=is_external,
        )
        claims.append(claim)

    return claims


def _generate_section_walkthrough(
    section: Section,
    notation: NotationTable | None,
    prior_summary: str,
) -> list[WalkthroughClaim]:
    """Generate walkthrough claims for a single section via LLM."""
    llm = get_llm()
    langfuse = get_langfuse_handler()
    callbacks = [langfuse] if langfuse else []

    content = _format_section_content(section)
    notation_text = _format_notation(notation)

    prompt = _SECTION_PROMPT.format(
        title=section.title,
        prior_summary=prior_summary or "(This is the first section.)",
        notation=notation_text,
        content=content,
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    last_error = ""
    for attempt in range(_MAX_RETRIES + 1):
        if attempt > 0:
            messages.append(HumanMessage(
                content=f"Previous response failed: {last_error}\n"
                "Output ONLY valid JSON matching the claims format."
            ))

        response = llm.invoke(messages, config={"callbacks": callbacks})
        raw = response.content
        text = raw if isinstance(raw, str) else str(raw)

        try:
            claims = _parse_claims(text)
            return claims
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            messages.append(response)

    return []


def _summarize_section(claims: list[WalkthroughClaim], title: str) -> str:
    """One-line summary of a section for continuity context."""
    if not claims:
        return f"{title}: (no claims generated)"
    first_claim = claims[0].text[:100]
    return f"{title}: {first_claim}..."


def grounded_walkthrough(state: PipelineState) -> dict:
    """Generate grounded walkthrough for the entire paper."""
    parsed = state.parsed_paper
    if not parsed:
        raise ValueError("No parsed paper available")

    notation = state.notation_table
    valid_anchors = _build_valid_anchors(parsed)

    walkthrough_sections: list[WalkthroughSection] = []
    prior_summaries: list[str] = []

    total_claims = 0
    anchored_claims = 0
    past_references = False

    for section in parsed.sections:
        if section.title.lower().strip() == "references":
            past_references = True
            continue
        if past_references:
            continue
        if _should_skip(section):
            continue
        if not section.paragraphs:
            continue

        prior_summary = "\n".join(prior_summaries[-5:])
        claims = _generate_section_walkthrough(section, notation, prior_summary)

        verified_claims: list[WalkthroughClaim] = []
        for claim in claims:
            if claim.external:
                verified_claims.append(claim)
                continue
            total_claims += 1
            if any(_verify_anchor(a, valid_anchors) for a in claim.anchors):
                anchored_claims += 1
            verified_claims.append(claim)

        walkthrough_sections.append(WalkthroughSection(
            section_title=section.title,
            claims=verified_claims,
        ))

        prior_summaries.append(_summarize_section(claims, section.title))

    pct = (anchored_claims / total_claims * 100) if total_claims > 0 else 0.0

    walkthrough = Walkthrough(sections=walkthrough_sections)
    return {
        "walkthrough": walkthrough,
        "_anchored_pct": pct,
        "_total_claims": total_claims,
        "_anchored_claims": anchored_claims,
    }
