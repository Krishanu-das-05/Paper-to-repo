"""LangGraph pipeline skeleton.

Implemented: fetch_and_parse, extract_notation, classify_citations.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from paper_to_code.models.pipeline import PipelineState
from paper_to_code.nodes.classify_citations import classify_citations
from paper_to_code.nodes.extract_notation import extract_notation
from paper_to_code.nodes.fetch_and_parse import fetch_and_parse
from paper_to_code.nodes.grounded_walkthrough import grounded_walkthrough
from paper_to_code.nodes.resolve_prerequisites import resolve_prerequisites


def _stub(name: str):
    def _node(state: PipelineState) -> dict:
        raise NotImplementedError(f"Node '{name}' is not yet implemented")

    _node.__name__ = name
    return _node


builder = StateGraph(PipelineState)

builder.add_node("fetch_and_parse", fetch_and_parse)
builder.add_node("extract_notation", extract_notation)
builder.add_node("classify_citations", classify_citations)
builder.add_node("resolve_prerequisites", resolve_prerequisites)
builder.add_node("grounded_walkthrough", grounded_walkthrough)
builder.add_node("implementation_spec", _stub("implementation_spec"))
builder.add_node("animation_planner", _stub("animation_planner"))
builder.add_node("render_loop", _stub("render_loop"))

builder.set_entry_point("fetch_and_parse")
builder.add_edge("fetch_and_parse", "extract_notation")
builder.add_edge("extract_notation", "classify_citations")
builder.add_edge("classify_citations", "resolve_prerequisites")
builder.add_edge("resolve_prerequisites", "grounded_walkthrough")
builder.add_edge("grounded_walkthrough", "implementation_spec")
builder.add_edge("implementation_spec", "animation_planner")
builder.add_edge("animation_planner", "render_loop")
builder.add_edge("render_loop", END)

pipeline = builder.compile()
