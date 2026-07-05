"""Run fetch_and_parse + extract_notation on DPO paper."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.extract_notation import extract_notation
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse


def main():
    print("=== Step 1: fetch_and_parse ===")
    state = PipelineState(arxiv_id="2305.18290")
    result = fetch_and_parse(state)
    state = state.model_copy(update=result)
    print(f"Parsed paper: {state.parsed_paper.title}")
    print(f"Sections: {len(state.parsed_paper.sections)}")

    print("\n=== Step 2: extract_notation ===")
    result = extract_notation(state)
    table = result["notation_table"]
    print(f"Notation entries: {len(table.entries)}")
    print("\n=== FULL NOTATION TABLE ===")
    for i, entry in enumerate(table.entries):
        print(f"  {i+1:2d}. {entry.symbol:30s} | {entry.definition:60s} | {entry.introduced_in}")

    with open("notation_table.json", "w", encoding="utf-8") as f:
        json.dump(table.model_dump(), f, indent=2, ensure_ascii=False)
    print("\nSaved to notation_table.json")


if __name__ == "__main__":
    main()
