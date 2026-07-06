"""Resolve prerequisite concepts from top load_bearing citations.

For each top citation:
- Fetch arXiv abstract via API (by title search), or fall back to citation context
- Produce a "what you need from this paper" note
- Build concept dependency graph as concepts + concept_edges
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from paper_to_code.clients.llm import get_langfuse_handler, get_llm
from paper_to_code.models.artifacts import CitationClassification, PrerequisiteNote
from paper_to_code.models.pipeline import PipelineState

_MAX_PREREQUISITES = 5

_ARXIV_SEARCH_URL = "https://export.arxiv.org/api/query"

_SIGNAL_PRIORITY = {
    "equations_reused": 3,
    "contrastive_phrasing": 2,
    "cited_in_methods": 1,
    "cited_multiple_times": 1,
}


_SELECT_SYSTEM_PROMPT = """\
You are selecting the 5 most important prerequisite concepts for understanding a paper.

Given a list of load-bearing citations with their signals, select exactly 5 that represent \
DISTINCT mathematical/methodological prerequisites a reader needs. Rules:
- MUST include: the main RL/optimization algorithm the paper replaces (e.g. PPO)
- MUST include: the end-to-end pipeline/framework the paper improves upon (e.g. the \
SFT → reward modeling → RL pipeline from Ouyang/Stiennon/Ziegler)
- MUST include: the preference/choice model whose equations appear in the math
- MUST include: the KL-constrained RL formulation if equations are derived from it
- Deduplicate: if multiple citations represent the same concept, pick ONE representative
- EXCLUDE contemporaneous/parallel work published in the same year as or after \
the analyzed paper — prerequisites are things published BEFORE that the math \
builds on. Check the year in each citation title against the paper's pub year
- EXCLUDE datasets, benchmarks, and evaluation-only papers
- Prefer citations with equations_reused signal over those with only contrastive_phrasing

Output valid JSON: {"selected_ref_keys": ["5", "23", ...]}
Only the ref_key strings, exactly 5 of them.
"""


def _year_from_arxiv_id(arxiv_id: str) -> int:
    """Derive publication year from arXiv ID (YYMM.NNNNN format)."""
    parts = arxiv_id.split("/")[-1]
    yymm = parts.split(".")[0] if "." in parts else parts[:4]
    try:
        yy = int(yymm[:2])
        return 2000 + yy
    except (ValueError, IndexError):
        return 2023


def _select_top_citations(
    citations: list[CitationClassification],
    arxiv_id: str = "",
) -> list[CitationClassification]:
    """Use LLM to select 5 most important distinct prerequisite concepts."""
    load_bearing = [c for c in citations if c.classification == "load_bearing"]

    if len(load_bearing) <= _MAX_PREREQUISITES:
        return load_bearing

    pub_year = _year_from_arxiv_id(arxiv_id)

    citation_list = "\n".join(
        f"[{c.ref_key}] {c.title} | signals: {c.reason}"
        for c in load_bearing
    )

    llm = get_llm()
    langfuse = get_langfuse_handler()
    callbacks = [langfuse] if langfuse else []

    messages = [
        SystemMessage(content=_SELECT_SYSTEM_PROMPT),
        HumanMessage(
            content=f"The paper being analyzed was published in {pub_year}.\n"
            f"Select 5 prerequisites from these load-bearing citations:\n\n"
            f"{citation_list}"
        ),
    ]

    response = llm.invoke(messages, config={"callbacks": callbacks})
    raw = response.content
    text = raw if isinstance(raw, str) else str(raw)

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        selected_keys = set(data["selected_ref_keys"])
    except (json.JSONDecodeError, KeyError):
        def _score(c: CitationClassification) -> int:
            signals = [s.strip() for s in (c.reason or "").split(",")]
            return sum(_SIGNAL_PRIORITY.get(s, 0) for s in signals)

        load_bearing.sort(key=_score, reverse=True)
        return load_bearing[:_MAX_PREREQUISITES]

    selected = [c for c in load_bearing if c.ref_key in selected_keys]
    if len(selected) < _MAX_PREREQUISITES:
        remaining = [c for c in load_bearing if c.ref_key not in selected_keys]
        selected.extend(remaining[: _MAX_PREREQUISITES - len(selected)])

    return selected[:_MAX_PREREQUISITES]


def _search_arxiv(title: str) -> dict | None:
    """Search arXiv API by title, return {arxiv_id, title, abstract} or None."""
    clean_title = re.sub(r",?\s*\d{4}\.?\s*$", "", title).strip()
    clean_title = re.sub(r"[^\w\s]", "", clean_title).strip()

    title_norm = re.sub(r"\s+", " ", clean_title).lower()

    for query in [f'ti:"{clean_title[:100]}"', f"ti:{clean_title[:80]}"]:
        try:
            with httpx.Client(timeout=30, verify=False) as client:
                resp = client.get(
                    _ARXIV_SEARCH_URL,
                    params={"search_query": query, "max_results": "5"},
                )
                resp.raise_for_status()
        except (httpx.HTTPError, httpx.HTTPStatusError):
            continue

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError:
            continue

        for entry in root.findall("atom:entry", ns):
            entry_title = entry.findtext("atom:title", "", ns).strip()
            entry_title_norm = re.sub(r"\s+", " ", entry_title).lower()

            if _title_similarity(entry_title_norm, title_norm) > 0.5:
                abstract = entry.findtext("atom:summary", "", ns).strip()
                arxiv_id_url = entry.findtext("atom:id", "", ns)
                arxiv_id = (
                    arxiv_id_url.split("/abs/")[-1]
                    if "/abs/" in arxiv_id_url
                    else None
                )
                return {
                    "arxiv_id": arxiv_id,
                    "title": entry_title,
                    "abstract": abstract,
                }

    return None


def _title_similarity(a: str, b: str) -> float:
    """Simple word-overlap Jaccard similarity."""
    words_a = set(a.split())
    words_b = set(b.split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


_SYSTEM_PROMPT = """\
You are producing prerequisite notes for a paper explainer system. Given:
1. A citation from a paper (with its title and abstract or context)
2. How it is cited in the main paper (the contexts where it appears)

Produce a JSON object with:
- "concept_name": A short, canonical name for the key concept this paper contributes \
(e.g. "Bradley-Terry preference model", "PPO-based RLHF", \
"KL-constrained reward maximization"). 2-5 words.
- "summary": 2-3 sentences stating specifically which concept/equation/method \
the main paper borrows from this work, and what a reader must understand \
before reading the main paper. Be concrete — name the equation or idea.

Output valid JSON only, no markdown fencing.
Format: {"concept_name": "...", "summary": "..."}
"""


def _get_citation_contexts(ref_key: str, state: PipelineState) -> list[str]:
    """Get all contexts where this citation appears in the paper."""
    parsed = state.parsed_paper
    if not parsed:
        return []

    cite_pattern = re.compile(r"\[" + re.escape(ref_key) + r"(?:,|\])")
    contexts = []
    for section in parsed.sections:
        for para in section.paragraphs:
            if cite_pattern.search(para.text):
                start = max(0, para.text.find(f"[{ref_key}") - 150)
                end = min(len(para.text), para.text.find(f"[{ref_key}") + 200)
                contexts.append(f"[{section.title}] {para.text[start:end]}")
    return contexts[:5]


def _generate_prerequisite_note(
    citation: CitationClassification,
    arxiv_info: dict | None,
    contexts: list[str],
) -> tuple[str, str]:
    """Use LLM to produce concept_name and summary for a prerequisite."""
    llm = get_llm()
    langfuse = get_langfuse_handler()
    callbacks = [langfuse] if langfuse else []

    if arxiv_info:
        source_info = (
            f"Title: {arxiv_info['title']}\n"
            f"Abstract: {arxiv_info['abstract'][:500]}"
        )
    else:
        source_info = f"Title: {citation.title or 'Unknown'}\n(No abstract available)"

    context_text = "\n".join(f"- {c}" for c in contexts)

    prompt = (
        f"Citation: {citation.title}\n\n"
        f"Source info:\n{source_info}\n\n"
        f"How it is cited in the main paper (DPO):\n{context_text}\n\n"
        f"Signals: {citation.reason}"
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm.invoke(messages, config={"callbacks": callbacks})
    raw = response.content
    text = raw if isinstance(raw, str) else str(raw)

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    data = json.loads(cleaned)
    return data["concept_name"], data["summary"]


def resolve_prerequisites(state: PipelineState) -> dict:
    """Resolve top load_bearing citations into prerequisite concepts."""
    citations = state.citations
    if not citations:
        raise ValueError("No citations available — run classify_citations first")

    top_citations = _select_top_citations(citations, arxiv_id=state.arxiv_id)

    prerequisites: list[PrerequisiteNote] = []
    concepts: list[dict] = []
    edges: list[dict] = []

    dpo_concept = {
        "name": "Direct Preference Optimization",
        "summary": (
            "A method to fine-tune language models directly from human preference "
            "data without explicit reward modeling or RL, by reparameterizing the "
            "reward function through the optimal policy."
        ),
    }
    concepts.append(dpo_concept)

    for citation in top_citations:
        arxiv_info = None
        if citation.title:
            arxiv_info = _search_arxiv(citation.title)

        contexts = _get_citation_contexts(citation.ref_key, state)

        try:
            concept_name, summary = _generate_prerequisite_note(
                citation, arxiv_info, contexts
            )
        except (json.JSONDecodeError, KeyError):
            concept_name = citation.title or f"Ref {citation.ref_key}"
            summary = f"Cited as load-bearing in DPO. Signals: {citation.reason}"

        prereq = PrerequisiteNote(
            concept_name=concept_name,
            source_arxiv_id=arxiv_info["arxiv_id"] if arxiv_info else None,
            summary=summary,
        )
        prerequisites.append(prereq)

        concepts.append({"name": concept_name, "summary": summary})
        edges.append({
            "prerequisite": concept_name,
            "dependent": "Direct Preference Optimization",
            "rationale": citation.reason,
        })

    return {"prerequisites": prerequisites, "_concepts": concepts, "_edges": edges}
