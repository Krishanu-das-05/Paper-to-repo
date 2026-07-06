"""Run fetch_and_parse + classify_citations + resolve_prerequisites on DPO paper."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.classify_citations import classify_citations
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse
from paper_to_code.nodes.resolve_prerequisites import resolve_prerequisites


def main():
    print("=== Step 1: fetch_and_parse ===")
    state = PipelineState(arxiv_id="2305.18290")
    result = fetch_and_parse(state)
    state = state.model_copy(update=result)
    print(f"Parsed: {state.parsed_paper.title}")

    print("\n=== Step 2: classify_citations ===")
    result = classify_citations(state)
    state = state.model_copy(update=result)
    load_bearing = [c for c in state.citations if c.classification == "load_bearing"]
    print(f"Load-bearing: {len(load_bearing)}")

    print("\n=== Step 3: resolve_prerequisites ===")
    result = resolve_prerequisites(state)
    prerequisites = result["prerequisites"]
    concepts = result["_concepts"]
    edges = result["_edges"]

    print(f"\nChosen prerequisites: {len(prerequisites)}")
    print("\n" + "=" * 80)
    print("PREREQUISITES (ranked by signal strength)")
    print("=" * 80)

    for i, prereq in enumerate(prerequisites, 1):
        print(f"\n  {i}. {prereq.concept_name}")
        if prereq.source_arxiv_id:
            print(f"     arXiv: {prereq.source_arxiv_id}")
        else:
            print(f"     (non-arXiv / not found)")
        print(f"     What you need:")
        print(f"       {prereq.summary}")

    print("\n" + "=" * 80)
    print("CONCEPT EDGES")
    print("=" * 80)
    for edge in edges:
        print(f"  {edge['prerequisite']}")
        print(f"    → {edge['dependent']}")
        print(f"    rationale: {edge['rationale']}")
        print()

    output = {
        "prerequisites": [p.model_dump() for p in prerequisites],
        "concepts": concepts,
        "edges": edges,
    }
    with open("prerequisites_dpo.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("Saved to prerequisites_dpo.json")


if __name__ == "__main__":
    main()
