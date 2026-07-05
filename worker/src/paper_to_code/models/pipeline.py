from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from paper_to_code.models.artifacts import (
    AnimationPlan,
    ImplSpec,
    NotationTable,
    ParsedPaper,
    Walkthrough,
)


class PipelineState(BaseModel):
    arxiv_id: str
    job_id: str | None = None
    paper_id: str | None = None

    parsed_paper: ParsedPaper | None = None
    notation_table: NotationTable | None = None
    citations: list[Any] = Field(default_factory=list)
    prerequisites: list[Any] = Field(default_factory=list)
    walkthrough: Walkthrough | None = None
    impl_spec: ImplSpec | None = None
    animation_plan: AnimationPlan | None = None

    render_attempts: int = 0
    final_video_path: str | None = None
    error: str | None = None
