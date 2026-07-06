from __future__ import annotations

from pydantic import BaseModel, Field


class Equation(BaseModel):
    number: str | None = None
    pdf_context: str
    latex: str | None = None
    latex_available: bool = True
    page: int
    para_idx: int


class Paragraph(BaseModel):
    text: str
    page: int
    para_idx: int
    equations: list[Equation] = Field(default_factory=list)


class Section(BaseModel):
    title: str
    level: int = 1
    page: int
    paragraphs: list[Paragraph] = Field(default_factory=list)


class ParsedPaper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    latex_available: bool = True


class NotationEntry(BaseModel):
    symbol: str
    definition: str
    introduced_in: str


class NotationTable(BaseModel):
    entries: list[NotationEntry] = Field(default_factory=list)


class CitationClassification(BaseModel):
    ref_key: str
    title: str | None = None
    classification: str  # load_bearing | background | padding
    reason: str


class PrerequisiteNote(BaseModel):
    concept_name: str
    source_arxiv_id: str | None = None
    summary: str


class Anchor(BaseModel):
    page: int
    para_idx: int | None = None
    eq_number: str | None = None


class WalkthroughClaim(BaseModel):
    text: str
    anchors: list[Anchor] = Field(default_factory=list)
    external: bool = False


class WalkthroughSection(BaseModel):
    section_title: str
    claims: list[WalkthroughClaim] = Field(default_factory=list)


class Walkthrough(BaseModel):
    sections: list[WalkthroughSection] = Field(default_factory=list)


class FunctionSignature(BaseModel):
    name: str
    args: list[str] = Field(default_factory=list)
    returns: str
    equation_ref: str | None = None
    description: str


class Hyperparameter(BaseModel):
    name: str
    symbol: str | None = None
    default_value: str | None = None
    description: str


class ImplSpec(BaseModel):
    mechanism: str
    functions: list[FunctionSignature] = Field(default_factory=list)
    hyperparameters: list[Hyperparameter] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


class Shot(BaseModel):
    order: int
    description: str
    elements_appearing: list[str] = Field(default_factory=list)
    transforms: list[str] = Field(default_factory=list)
    viewer_conclusion: str


class AnimationPlan(BaseModel):
    mechanism: str
    shots: list[Shot] = Field(default_factory=list)


class RenderAttempt(BaseModel):
    attempt: int
    code: str
    success: bool
    error: str | None = None
    critique: str | None = None
    frame_paths: list[str] = Field(default_factory=list)
