"""Run fetch_and_parse + classify_citations on DPO paper."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.classify_citations import classify_citations
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse


def main():
    print("=== Step 1: fetch_and_parse ===")
    state = PipelineState(arxiv_id="2305.18290")
    result = fetch_and_parse(state)
    state = state.model_copy(update=result)
    print(f"Parsed: {state.parsed_paper.title}")

    print("\n=== Step 2: classify_citations ===")
    result = classify_citations(state)
    citations = result["citations"]

    load_bearing = [c for c in citations if c.classification == "load_bearing"]
    background = [c for c in citations if c.classification == "background"]
    padding = [c for c in citations if c.classification == "padding"]

    print(f"\nTotal citations classified: {len(citations)}")
    print(f"  load_bearing: {len(load_bearing)}")
    print(f"  background:   {len(background)}")
    print(f"  padding:      {len(padding)}")

    print("\n=== LOAD-BEARING CITATIONS (ranked) ===")
    for i, c in enumerate(load_bearing, 1):
        title = c.title or "(no title)"
        print(f"\n  {i}. [{c.ref_key}] {title}")
        print(f"     Rationale: {c.reason}")

    with open("citations_dpo.json", "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in citations], f, indent=2, ensure_ascii=False)
    print("\n\nFull output saved to citations_dpo.json")


if __name__ == "__main__":
    main()
