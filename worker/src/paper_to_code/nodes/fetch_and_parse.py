"""Fetch arXiv PDF and parse into structured sections/paragraphs with page anchors.

No LLM calls — uses PyMuPDF (fitz) for deterministic extraction.
Equations are detected by LaTeX-like patterns or font heuristics and kept
attached to their surrounding prose paragraphs. Real LaTeX is extracted
from the arXiv e-print source tarball when available.
"""

from __future__ import annotations

import io
import re
import tarfile
import tempfile
from pathlib import Path

import fitz
import httpx

from paper_to_code.models.artifacts import Equation, Paragraph, ParsedPaper, Section
from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.latex_macros import expand_macros, extract_macros

_ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"
_ARXIV_EPRINT_URL = "https://arxiv.org/e-print/{arxiv_id}"

_EQUATION_NUMBER_PATTERN = re.compile(r"\((\d+(?:\.\d+)?)\)")

_NUMBERED_HEADING_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z].{2,})$")

_UNNUMBERED_HEADINGS = {
    "abstract",
    "introduction",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "related work",
    "discussion",
}

_MATH_CHARS = set("=∑∫∏≤≥∈∀∃→←↔λθπσβα∇∂±∓×÷∞≈≠≡∝⊂⊃∪∩")

_LATEX_EQUATION_ENVS = re.compile(
    r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}"
    r"(.*?)"
    r"\\end\{\1\*?\}",
    re.DOTALL,
)

_LATEX_LABEL_PATTERN = re.compile(r"\\label\{[^}]*?(?:eq[:\-_]?)?([^}]*)\}")
_LATEX_TAG_PATTERN = re.compile(r"\\tag\{([^}]+)\}")


def _download_pdf(arxiv_id: str, dest: Path) -> Path:
    url = _ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    with httpx.Client(follow_redirects=True, timeout=60, verify=False) as client:
        resp = client.get(url)
        resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _download_eprint(arxiv_id: str) -> bytes | None:
    url = _ARXIV_EPRINT_URL.format(arxiv_id=arxiv_id)
    try:
        with httpx.Client(follow_redirects=True, timeout=60, verify=False) as client:
            resp = client.get(url)
            resp.raise_for_status()
        return resp.content
    except (httpx.HTTPError, httpx.HTTPStatusError):
        return None


def _extract_tex_sources(eprint_bytes: bytes) -> str:
    """Extract concatenated .tex content from an e-print tarball or single .tex file."""
    try:
        with tarfile.open(fileobj=io.BytesIO(eprint_bytes), mode="r:*") as tar:
            tex_contents = []
            for member in tar.getmembers():
                if member.name.endswith(".tex"):
                    f = tar.extractfile(member)
                    if f:
                        tex_contents.append(f.read().decode("utf-8", errors="replace"))
            return "\n".join(tex_contents)
    except (tarfile.TarError, Exception):
        try:
            return eprint_bytes.decode("utf-8", errors="replace")
        except Exception:
            return ""


def _extract_latex_equations(tex_source: str) -> dict[str, str]:
    """Extract equation number → LaTeX body mapping from .tex source.

    Handles: \\begin{equation}...\\end{equation}, align, gather, multline, eqnarray.
    Equation numbers come from \\label{} or sequential numbering.
    """
    equations: dict[str, str] = {}
    eq_counter = 0

    for match in _LATEX_EQUATION_ENVS.finditer(tex_source):
        env_name = match.group(1)
        body = match.group(2).strip()

        is_starred = match.group(0).startswith(f"\\begin{{{env_name}*}}")
        if is_starred:
            continue

        if env_name in ("align", "gather", "eqnarray"):
            lines = re.split(r"\\\\", body)
            for line in lines:
                line_stripped = line.strip()
                if "\\nonumber" in line_stripped or "\\notag" in line_stripped:
                    continue
                eq_counter += 1

                tag_match = _LATEX_TAG_PATTERN.search(line_stripped)
                if tag_match:
                    eq_num = tag_match.group(1).strip()
                else:
                    eq_num = str(eq_counter)

                clean = re.sub(r"\\label\{[^}]+\}", "", line_stripped)
                clean = re.sub(r"\\tag\{[^}]+\}", "", clean)
                clean = clean.strip().rstrip("&").strip()
                if clean:
                    equations[eq_num] = clean
        else:
            eq_counter += 1

            tag_match = _LATEX_TAG_PATTERN.search(body)
            if tag_match:
                eq_num = tag_match.group(1).strip()
            else:
                eq_num = str(eq_counter)

            clean = re.sub(r"\\label\{[^}]+\}", "", body)
            clean = re.sub(r"\\tag\{[^}]+\}", "", clean)
            clean = clean.strip()
            if clean:
                equations[eq_num] = clean

    return equations


def _enrich_equations_with_latex(
    parsed: ParsedPaper, latex_equations: dict[str, str]
) -> ParsedPaper:
    """Match extracted LaTeX equations to Equation objects by number."""
    if not latex_equations:
        for section in parsed.sections:
            for para in section.paragraphs:
                for eq in para.equations:
                    eq.latex_available = False
        parsed.latex_available = False
        return parsed

    for section in parsed.sections:
        for para in section.paragraphs:
            for eq in para.equations:
                if eq.number and eq.number in latex_equations:
                    eq.latex = latex_equations[eq.number]
                    eq.latex_available = True
                else:
                    eq.latex_available = False

    return parsed


def _compute_median_font_size(doc: fitz.Document) -> float:
    sizes: list[float] = []
    for page in doc:
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("text", "").strip():
                        sizes.append(span["size"])
    if not sizes:
        return 10.0
    sizes.sort()
    return sizes[len(sizes) // 2]


def _block_text(block: dict) -> str:
    lines = []
    for line in block.get("lines", []):
        line_text = "".join(span.get("text", "") for span in line.get("spans", []))
        lines.append(line_text)
    return " ".join(lines).strip()


def _block_has_bold_or_large(block: dict, median_size: float) -> bool:
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if not span.get("text", "").strip():
                continue
            flags = span.get("flags", 0)
            is_bold = bool(flags & 2**4)
            is_large = span.get("size", 0) > median_size * 1.15
            if is_bold or is_large:
                return True
    return False


def _classify_block(block: dict, median_size: float) -> str:
    if block.get("type") != 0:
        return "skip"

    text = _block_text(block)
    if not text:
        return "skip"

    if _is_heading(text, block, median_size):
        return "heading"

    if _is_math_fragment(text):
        return "math_fragment"

    return "prose"


def _is_heading(text: str, block: dict, median_size: float) -> bool:
    if len(text) > 150:
        return False

    words = text.split()
    alpha_words = [w for w in words if any(c.isalpha() for c in w)]
    if len(alpha_words) < 1:
        return False

    m = _NUMBERED_HEADING_PATTERN.match(text)
    if m:
        heading_text = m.group(2)
        if len(heading_text.split()) >= 2 or _block_has_bold_or_large(block, median_size):
            return True

    normalized = text.lower().strip().rstrip(".")
    if normalized in _UNNUMBERED_HEADINGS:
        return True

    if _block_has_bold_or_large(block, median_size) and len(words) <= 10:
        if all(c.isalpha() or c.isspace() or c in ":-" for c in text):
            return True

    return False


def _is_math_fragment(text: str) -> bool:
    if len(text) > 300:
        return False

    stripped = text.strip()
    total_non_space = sum(1 for c in stripped if not c.isspace())
    if total_non_space == 0:
        return True

    alpha_chars = sum(1 for c in stripped if c.isalpha())
    alpha_ratio = alpha_chars / total_non_space if total_non_space else 0

    if len(stripped) < 80:
        starts_with_upper_word = bool(re.match(r"^[A-Z][a-z]{2,}", stripped))
        ends_with_period = stripped.endswith(".")
        if not (starts_with_upper_word and ends_with_period):
            if alpha_ratio < 0.85 or not starts_with_upper_word:
                return True

    if alpha_ratio < 0.35 and len(stripped) < 150:
        return True

    math_indicators = sum(1 for c in stripped if c in _MATH_CHARS)
    if math_indicators >= 3 and len(stripped) < 120:
        return True

    return False


def _detect_equations(text: str, page: int, para_idx: int) -> list[Equation]:
    equations = []
    for match in _EQUATION_NUMBER_PATTERN.finditer(text):
        eq_num = match.group(1)
        try:
            num_val = float(eq_num.replace(".", ""))
            if num_val > 100:
                continue
        except ValueError:
            continue

        context_start = max(0, match.start() - 100)
        context_end = min(len(text), match.end() + 10)
        context = text[context_start:context_end].strip()

        has_math = any(c in context for c in _MATH_CHARS)
        has_math_words = any(
            s in context.lower()
            for s in ["log", "max", "min", "arg", "exp", "sum", "prod", "sup", "inf"]
        )
        has_operators = bool(re.search(r"[a-zA-Zπθσβα]\s*[=<>≤≥]", context))
        has_parens_math = bool(re.search(r"[a-zA-Z]\([a-zA-Z|,]", context))

        if has_math or has_math_words or has_operators or has_parens_math:
            equations.append(Equation(
                number=eq_num,
                pdf_context=context,
                latex=None,
                latex_available=True,
                page=page,
                para_idx=para_idx,
            ))
    return equations


def _is_orphan_fragment(para: Paragraph) -> bool:
    """A paragraph is an orphan fragment if it's short and not a real sentence."""
    text = para.text.strip()
    if len(text) > 120:
        return False
    starts_with_upper_word = bool(re.match(r"^[A-Z][a-z]{2,}", text))
    ends_with_period = text.endswith(".")
    if starts_with_upper_word and ends_with_period:
        return False
    alpha_chars = sum(1 for c in text if c.isalpha())
    total = sum(1 for c in text if not c.isspace())
    if total == 0:
        return True
    alpha_ratio = alpha_chars / total
    if alpha_ratio < 0.85 or not starts_with_upper_word:
        return True
    return False


def _merge_paragraphs(raw_items: list[dict]) -> list[Paragraph]:
    """Merge math fragments into adjacent prose paragraphs."""
    paragraphs: list[Paragraph] = []
    pending_fragments: list[str] = []

    for item in raw_items:
        if item["kind"] == "math_fragment":
            pending_fragments.append(item["text"])
        else:
            if pending_fragments and paragraphs:
                last = paragraphs[-1]
                merged_text = last.text + " " + " ".join(pending_fragments)
                new_equations = _detect_equations(merged_text, last.page, last.para_idx)
                paragraphs[-1] = Paragraph(
                    text=merged_text,
                    page=last.page,
                    para_idx=last.para_idx,
                    equations=new_equations,
                )
                pending_fragments = []
            elif pending_fragments:
                combined = " ".join(pending_fragments)
                para_idx = len(paragraphs)
                equations = _detect_equations(combined, item["page"], para_idx)
                paragraphs.append(Paragraph(
                    text=combined,
                    page=item["page"],
                    para_idx=para_idx,
                    equations=equations,
                ))
                pending_fragments = []

            para_idx = len(paragraphs)
            equations = _detect_equations(item["text"], item["page"], para_idx)
            paragraphs.append(Paragraph(
                text=item["text"],
                page=item["page"],
                para_idx=para_idx,
                equations=equations,
            ))

    if pending_fragments and paragraphs:
        last = paragraphs[-1]
        merged_text = last.text + " " + " ".join(pending_fragments)
        new_equations = _detect_equations(merged_text, last.page, last.para_idx)
        paragraphs[-1] = Paragraph(
            text=merged_text,
            page=last.page,
            para_idx=last.para_idx,
            equations=new_equations,
        )
    elif pending_fragments:
        combined = " ".join(pending_fragments)
        equations = _detect_equations(combined, 1, 0)
        paragraphs.append(Paragraph(
            text=combined, page=1, para_idx=0, equations=equations,
        ))

    # Fix #1: merge any remaining orphan fragments into the previous paragraph
    cleaned: list[Paragraph] = []
    for para in paragraphs:
        if _is_orphan_fragment(para) and cleaned:
            prev = cleaned[-1]
            merged_text = prev.text + " " + para.text
            merged_eqs = _detect_equations(merged_text, prev.page, prev.para_idx)
            cleaned[-1] = Paragraph(
                text=merged_text,
                page=prev.page,
                para_idx=prev.para_idx,
                equations=merged_eqs,
            )
        else:
            cleaned.append(para)

    # Re-index para_idx after merging
    for i, para in enumerate(cleaned):
        para.para_idx = i
        for eq in para.equations:
            eq.para_idx = i

    return cleaned


def _parse_heading_text(text: str) -> tuple[int, str]:
    m = _NUMBERED_HEADING_PATTERN.match(text)
    if m:
        numbering = m.group(1)
        level = numbering.count(".") + 1
        return level, text
    return 1, text


def _parse_document(doc: fitz.Document, arxiv_id: str) -> ParsedPaper:
    median_size = _compute_median_font_size(doc)

    title = ""
    sections: list[Section] = []
    current_items: list[dict] = []
    current_section_meta: dict | None = None

    def _flush_section():
        nonlocal current_items, current_section_meta
        if current_section_meta is None:
            current_section_meta = {"title": "Preamble", "level": 0, "page": 1}
        if current_items or current_section_meta:
            paragraphs = _merge_paragraphs(current_items)
            sections.append(Section(
                title=current_section_meta["title"],
                level=current_section_meta["level"],
                page=current_section_meta["page"],
                paragraphs=paragraphs,
            ))
        current_items = []

    for page_num, page in enumerate(doc):
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

        for block in blocks:
            if block.get("type") != 0:
                continue

            text = _block_text(block)
            if not text:
                continue

            if page_num == 0 and not title:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("size", 0) > median_size * 1.3:
                            title = text
                            break
                    if title:
                        break
                if title:
                    continue

            classification = _classify_block(block, median_size)

            if classification == "heading":
                _flush_section()
                level, heading_title = _parse_heading_text(text)
                current_section_meta = {
                    "title": heading_title,
                    "level": level,
                    "page": page_num + 1,
                }
                current_items = []

            elif classification == "math_fragment":
                if current_section_meta is None:
                    current_section_meta = {"title": "Preamble", "level": 0, "page": 1}
                current_items.append({
                    "kind": "math_fragment",
                    "text": text,
                    "page": page_num + 1,
                })

            elif classification == "prose":
                if current_section_meta is None:
                    current_section_meta = {"title": "Preamble", "level": 0, "page": 1}
                current_items.append({
                    "kind": "prose",
                    "text": text,
                    "page": page_num + 1,
                })

    _flush_section()

    if not title:
        title = sections[0].title if sections else "Untitled"

    return ParsedPaper(
        arxiv_id=arxiv_id,
        title=title,
        authors=[],
        sections=sections,
    )


def fetch_and_parse(state: PipelineState) -> dict:
    """Download arXiv PDF and parse into structured form, then enrich with LaTeX source."""
    arxiv_id = state.arxiv_id

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / f"{arxiv_id.replace('/', '_')}.pdf"
        _download_pdf(arxiv_id, pdf_path)
        doc = fitz.open(str(pdf_path))
        parsed = _parse_document(doc, arxiv_id)
        doc.close()

    eprint_bytes = _download_eprint(arxiv_id)
    if eprint_bytes:
        tex_source = _extract_tex_sources(eprint_bytes)
        macros = extract_macros(tex_source)
        latex_equations = _extract_latex_equations(tex_source)
        expanded_equations = {
            num: expand_macros(body, macros) for num, body in latex_equations.items()
        }
        parsed = _enrich_equations_with_latex(parsed, expanded_equations)
    else:
        for section in parsed.sections:
            for para in section.paragraphs:
                for eq in para.equations:
                    eq.latex_available = False
        parsed.latex_available = False

    return {"parsed_paper": parsed}
