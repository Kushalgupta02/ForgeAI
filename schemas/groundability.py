"""Groundability guard schemas."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


SupportLevel = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]


class CapabilityAssessment(BaseModel):
    """Groundability assessment for a requested brief/requirement item."""

    requirement_id: str
    requested_capability: str
    support_level: SupportLevel
    supporting_sources: list[str] = Field(default_factory=list)
    supporting_tools: list[str] = Field(default_factory=list)
    explanation: str
    missing_source_or_gap: Optional[str] = None
    scope_action: str = Field(
        description="How the agent scope should be handled (keep, narrow, refuse_gap)"
    )


class GroundabilityReport(BaseModel):
    """Complete Groundability Guard report executed before agent generation."""

    overall_status: Literal["FULLY_GROUNDED", "PARTIALLY_GROUNDED", "INSUFFICIENT_GROUNDING"]
    overall_groundability_score: float = Field(ge=0.0, le=1.0)
    assessments: list[CapabilityAssessment] = Field(default_factory=list)
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    flagged_gaps: list[str] = Field(default_factory=list)
    refined_scope_notes: list[str] = Field(default_factory=list)
    can_proceed: bool = True
    blocking_reason: Optional[str] = None
