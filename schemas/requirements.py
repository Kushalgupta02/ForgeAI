"""Intake interviewer and structured requirements schemas."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class ClarifyingQuestion(BaseModel):
    """Targeted clarifying question emitted only for genuine ambiguities."""

    question_id: str
    dimension: str = Field(
        description="e.g., audience, scope, tone, refusal_behavior, output_expectations, tool_requirements"
    )
    question: str
    why_needed: str
    default_assumption: str


class ClarifyingAnswer(BaseModel):
    """Requester response or unattended default assumption."""

    question_id: str
    question: str
    answer: str
    used_default: bool = False


class RequirementsSpec(BaseModel):
    """Structured requirements approved prior to agent generation."""

    agent_name: str
    purpose: str
    brief: str
    audience: str
    scope: str
    in_scope_topics: list[str] = Field(default_factory=list)
    out_of_scope_topics: list[str] = Field(default_factory=list)
    tone: str = "clear, concise, professional"
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    expected_behavior: list[str] = Field(default_factory=list)
    output_expectations: str = (
        "Provide accurate, grounded answers with explicit source citations and concise structure."
    )
    tool_needs: list[str] = Field(default_factory=list)
    grounding_constraints: list[str] = Field(
        default_factory=lambda: [
            "Answer only from retrieved document chunks and verified tool outputs.",
            "Do not fabricate facts, numbers, dates, or policies missing from sources.",
            "Cite supporting source filenames and sections when answering.",
        ]
    )
    assumptions: list[str] = Field(default_factory=list)
    clarifying_qa: list[ClarifyingAnswer] = Field(default_factory=list)
    approved_by_human: bool = False
    human_edit_notes: Optional[str] = None
