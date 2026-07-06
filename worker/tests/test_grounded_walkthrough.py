"""Run fetch_and_parse + extract_notation + grounded_walkthrough on DPO paper."""

import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.extract_notation import extract_notation
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse
from paper_to_code.nodes.grounded_walkthrough import grounded_walkthrough


def main():
    print("=== Step 1: fetch_and_parse ===")
    state = PipelineState(arxiv_id="2305.18290")
    result = fetch_and_parse(state)
    state = state.model_copy(update=result)
    print(f"Parsed: {state.parsed_paper.title}")

    print("\n=== Step 2: extract_notation ===")
    result = extract_notation(state)
    state = state.model_copy(update=result)
    print(f"Notation entries: {len(state.notation_table.entries)}")

    print("\n=== Step 3: grounded_walkthrough ===")
    result = grounded_walkthrough(state)
    walkthrough = result["walkthrough"]
    pct = result["_anchored_pct"]
    total = result["_total_claims"]
    anchored = result["_anchored_claims"]

    print(f"\nSections processed: {len(walkthrough.sections)}")
    print(f"Total claims: {total}")
    print(f"Anchored claims: {anchored}")
    print(f"Anchored percentage: {pct:.1f}%")

    print("\n" + "=" * 80)
    print("SECTION 4 WALKTHROUGH (full)")
    print("=" * 80)

    for ws in walkthrough.sections:
        if ws.section_title.startswith("4 "):
            for i, claim in enumerate(ws.claims, 1):
                anchor_str = ""
                if claim.external:
                    anchor_str = "[EXTERNAL]"
                elif claim.anchors:
                    parts = []
                    for a in claim.anchors:
                        if a.eq_number:
                            parts.append(f"eq:{a.eq_number}")
                        else:
                            parts.append(f"p{a.page},para {a.para_idx}")
                    anchor_str = f"[{'; '.join(parts)}]"
                else:
                    anchor_str = "[NO ANCHOR]"
                print(f"\n  {i:2d}. {anchor_str}")
                print(f"      {claim.text}")

    print("\n" + "=" * 80)
    print("ALL SECTIONS SUMMARY")
    print("=" * 80)
    for ws in walkthrough.sections:
        n_claims = len(ws.claims)
        n_ext = sum(1 for c in ws.claims if c.external)
        print(f"  {ws.section_title[:50]:50s} | {n_claims} claims ({n_ext} external)")

    with open("walkthrough_dpo.json", "w", encoding="utf-8") as f:
        json.dump(walkthrough.model_dump(), f, indent=2, ensure_ascii=False)
    print("\nSaved to walkthrough_dpo.json")


if __name__ == "__main__":
    main()
