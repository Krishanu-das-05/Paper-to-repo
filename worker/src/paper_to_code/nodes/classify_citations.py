"""Classify citations as load_bearing / background / padding.

Signals used:
- Cited in Methods/derivation sections (Sections 3-4)
- Equations or results directly reused from the cited work
- Cited multiple times across the paper
- Referenced with contrastive/dependency phrasing ("unlike X", "following X")
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from paper_to_code.clients.llm import get_langfuse_handler, get_llm
from paper_to_code.models.artifacts import CitationClassification
from paper_to_code.models.pipeline import PipelineState

_MAX_RETRIES = 2

_CITE_PATTERN = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")


def _extract_citation_contexts(state: PipelineState) -> dict[str, list[str]]:
    """For each citation number, collect surrounding text contexts where it appears."""
    parsed = state.parsed_paper
    if not parsed:
        raise ValueError("No parsed paper available")

    contexts: dict[str, list[str]] = {}
    for section in parsed.sections:
        for para in section.paragraphs:
            for match in _CITE_PATTERN.finditer(para.text):
                nums = [n.strip() for n in match.group(1).split(",")]
                start = max(0, match.start() - 100)
                end = min(len(para.text), match.end() + 100)
                context = para.text[start:end].strip()
                tagged_context = f"[{section.title}] {context}"
                for num in nums:
                    contexts.setdefault(num, []).append(tagged_context)

    return contexts


def _extract_references_section(state: PipelineState) -> str:
    """Get raw text of the References section."""
    parsed = state.parsed_paper
    if not parsed:
        raise ValueError("No parsed paper available")

    for section in parsed.sections:
        if section.title.lower().strip() in ("references",):
            parts = [para.text for para in section.paragraphs]
            return "\n".join(parts)
    return ""


def _count_section_citations(state: PipelineState) -> dict[str, dict[str, int]]:
    """Count how many times each citation appears in each section."""
    parsed = state.parsed_paper
    if not parsed:
        raise ValueError("No parsed paper available")

    section_counts: dict[str, dict[str, int]] = {}
    for section in parsed.sections:
        for para in section.paragraphs:
            for match in _CITE_PATTERN.finditer(para.text):
                nums = [n.strip() for n in match.group(1).split(",")]
                for num in nums:
                    section_counts.setdefault(num, {})
                    section_counts[num][section.title] = (
                        section_counts[num].get(section.title, 0) + 1
                    )
    return section_counts


_SYSTEM_PROMPT = """\
You are classifying citations in a research paper. For each citation, determine whether it is:

- **load_bearing**: The cited work's ideas, methods, equations, or results are directly \
used or built upon in this paper. Without this citation, the paper's contribution would \
not stand.
- **background**: The citation provides relevant context, motivation, or related work, \
but the paper's core contribution does not directly depend on it.
- **padding**: The citation is peripheral — mentioned once in passing, in a list, or \
for general context that could be replaced with any similar reference.

For each citation classified as load_bearing, you MUST provide a rationale explaining \
WHICH specific signals apply:
1. "cited_in_methods" — cited in Sections 3 or 4 (Preliminaries/Methods/Derivation)
2. "equations_reused" — the cited work's equations or formal results are directly reused
3. "cited_multiple_times" — cited 3+ times across different sections
4. "contrastive_phrasing" — referenced with "following X", "building on X", "unlike X", \
"extending X", "as shown by X"

Output valid JSON only. No markdown fencing.
Format:
{"classifications": [
  {"ref_key": "1", "title": "...",
   "classification": "load_bearing|background|padding",
   "reason": "signal1, signal2, ..."}
]}

Provide entries for ALL citations in the paper.
"""


def _build_classification_prompt(
    references_text: str,
    contexts: dict[str, list[str]],
    section_counts: dict[str, dict[str, int]],
) -> str:
    parts = ["## References Section\n", references_text, "\n\n## Citation Contexts\n"]

    for ref_num in sorted(contexts.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        total = sum(section_counts.get(ref_num, {}).values())
        sections_cited_in = list(section_counts.get(ref_num, {}).keys())
        parts.append(f"\n### Citation [{ref_num}] (total mentions: {total})")
        parts.append(f"Sections cited in: {', '.join(sections_cited_in)}")
        for ctx in contexts[ref_num][:5]:
            parts.append(f"  - {ctx}")

    return "\n".join(parts)


def _parse_and_validate(content: str) -> list[CitationClassification]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    data = json.loads(cleaned)
    classifications = data.get("classifications", data) if isinstance(data, dict) else data
    return [CitationClassification(**c) for c in classifications]


_DERIVATION_PHRASING = re.compile(
    r"(?:following|building on|as (?:shown|derived) (?:by|in)|"
    r"extending|using the (?:result|framework) of)\s*\[",
    re.IGNORECASE,
)


def _detect_equation_adjacent_cites(state: PipelineState) -> set[str]:
    """Find citations in derivation sections that appear in paragraphs with equations
    or immediately precede/follow an equation, or use dependency phrasing."""
    parsed = state.parsed_paper
    if not parsed:
        return set()

    promoted: set[str] = set()
    for section in parsed.sections:
        is_derivation = any(
            section.title.startswith(prefix)
            for prefix in ("3 ", "3.", "4 ", "4.")
        )
        if not is_derivation:
            continue

        for para in section.paragraphs:
            has_equation = bool(para.equations)
            has_dep_phrasing = bool(_DERIVATION_PHRASING.search(para.text))

            if has_equation or has_dep_phrasing:
                for match in _CITE_PATTERN.finditer(para.text):
                    nums = [n.strip() for n in match.group(1).split(",")]
                    promoted.update(nums)

    return promoted


def _postprocess_classifications(
    classifications: list[CitationClassification],
    promoted_refs: set[str],
) -> list[CitationClassification]:
    """Promote/enrich citations adjacent to equations in derivation sections.

    NOTE: deliberately loose — any cite in a Sec 3-4 equation paragraph gets
    equations_reused. May over-promote on papers with dense equation sections.
    Known v1 limitation; acceptable because resolve_prerequisites deduplicates.
    """
    result = []
    for c in classifications:
        if c.ref_key in promoted_refs:
            signals = set()
            if c.reason:
                signals.update(s.strip() for s in c.reason.split(",") if s.strip())
            signals.add("equations_reused")
            signals.add("cited_in_methods")
            result.append(CitationClassification(
                ref_key=c.ref_key,
                title=c.title,
                classification="load_bearing",
                reason=", ".join(sorted(signals)),
            ))
        else:
            result.append(c)
    return result


def classify_citations(state: PipelineState) -> dict:
    """Classify all citations in the paper as load_bearing/background/padding."""
    contexts = _extract_citation_contexts(state)
    references_text = _extract_references_section(state)
    section_counts = _count_section_citations(state)
    promoted_refs = _detect_equation_adjacent_cites(state)

    prompt_content = _build_classification_prompt(
        references_text, contexts, section_counts
    )

    llm = get_llm()
    langfuse = get_langfuse_handler()
    callbacks = [langfuse] if langfuse else []

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"Classify these citations:\n\n{prompt_content}"),
    ]

    last_error = ""

    for attempt in range(_MAX_RETRIES + 1):
        if attempt > 0:
            messages.append(HumanMessage(
                content=f"Previous response failed validation: {last_error}\n"
                "Please output ONLY valid JSON matching the schema."
            ))

        response = llm.invoke(messages, config={"callbacks": callbacks})
        raw = response.content
        response_text = raw if isinstance(raw, str) else str(raw)

        try:
            classifications = _parse_and_validate(response_text)
            classifications = _postprocess_classifications(
                classifications, promoted_refs
            )
            return {"citations": classifications}
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            messages.append(response)

    raise ValueError(
        f"Failed to get valid citations after {_MAX_RETRIES + 1} attempts. "
        f"Last error: {last_error}"
    )
