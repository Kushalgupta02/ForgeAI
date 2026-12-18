"""Critic-optimizer failure classification, targeted patches, and regression schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


FailureCategory = Literal[
    "RETRIEVAL_MISS",
    "PROMPT_DEFECT",
    "HALLUCINATION",
    "WRONG_REFUSAL",
    "TOOL_SELECTION_ERROR",
    "OUTPUT_CONTRACT_VIOLATION",
    "INSUFFICIENT_CONTEXT",
    "EVAL_DEFECT",
]


class FailureDiagnosis(BaseModel):
    """Root-cause classification for a single failed evaluation case."""

    case_id: str
    category: FailureCategory
    severity: Literal["high", "medium", "low"] = "medium"
    evidence: str
    root_cause: str
    recommended_component: str


class TargetedPatch(BaseModel):
    """Logged atomic modification applied by the optimizer (never full regeneration)."""

    patch_id: str
    iteration: int
    failure_ids: list[str] = Field(default_factory=list)
    failure_categories: list[FailureCategory] = Field(default_factory=list)
    diagnosis: str
    component_changed: str
    before_value: Any
    after_value: Any
    reason: str
    applied: bool = True


class RegressionDelta(BaseModel):
    """Full-suite regression comparison between before and after a patch."""

    newly_fixed_ids: list[str] = Field(default_factory=list)
    still_failing_ids: list[str] = Field(default_factory=list)
    regressed_ids: list[str] = Field(default_factory=list)
    still_passing_ids: list[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    score_delta: float
    pass_rate_before: float
    pass_rate_after: float


class IterationRecord(BaseModel):
    """Complete audit record for one Critic-Optimizer iteration."""

    iteration: int
    diagnoses: list[FailureDiagnosis] = Field(default_factory=list)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    patches_applied: list[TargetedPatch] = Field(default_factory=list)
    score_before: float
    score_after: Optional[float] = None
    regression_delta: Optional[RegressionDelta] = None
    stopped_reason: Optional[str] = None


class OptimizationHistory(BaseModel):
    """Full optimization trace across up to 3 iterations."""

    max_iterations: int = 3
    iterations_executed: int = 0
    stop_reason: str = ""
    initial_score: float = 0.0
    final_score: float = 0.0
    records: list[IterationRecord] = Field(default_factory=list)
