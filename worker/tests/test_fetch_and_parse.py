"""Run fetch_and_parse on DPO paper and dump Section 4 for review."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse


def main():
    state = PipelineState(arxiv_id="2305.18290")
    result = fetch_and_parse(state)
    parsed = result["parsed_paper"]

    print(f"Title: {parsed.title}")
    print(f"Sections found: {len(parsed.sections)}")
    print(f"Section titles:")
    for i, sec in enumerate(parsed.sections):
        print(f"  [{i}] (p{sec.page}) {sec.title}")

    print("\n" + "=" * 80)
    print("SECTION 4 DETAIL:")
    print("=" * 80)

    sec4_candidates = [s for s in parsed.sections if s.title.startswith("4 ") or s.title.startswith("4.")]
    if not sec4_candidates:
        sec4_candidates = [s for s in parsed.sections if "4" in s.title[:3]]

    for sec in sec4_candidates:
        print(f"\n### {sec.title} (page {sec.page})")
        for para in sec.paragraphs:
            print(f"\n  [p{para.page}, para {para.para_idx}] {para.text[:200]}...")
            if para.equations:
                for eq in para.equations:
                    print(f"    EQ({eq.number}):")
                    print(f"      pdf_context: {eq.pdf_context[:100]}")
                    print(f"      latex: {eq.latex[:120] if eq.latex else 'N/A'}")
                    print(f"      latex_available: {eq.latex_available}")

    with open("parsed_dpo.json", "w", encoding="utf-8") as f:
        json.dump(parsed.model_dump(), f, indent=2, ensure_ascii=False)
    print("\n\nFull output saved to parsed_dpo.json")


if __name__ == "__main__":
    main()
