"""Reporting, budget, prompt tournament, and regression mode schemas."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from schemas.evaluation import CategoryScoreSummary
from schemas.optimization import TargetedPatch


class RunBudgetStats(BaseModel):
    """Model call, token, and wall-clock latency tracking."""

    llm_calls: int = 0
    max_llm_calls: int = 220
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    max_tokens: int = 350_000
    elapsed_seconds: float = 0.0
    max_seconds: int = 900
    budget_exhausted: bool = False
    exhausted_reason: Optional[str] = None


class PromptTournamentCandidate(BaseModel):
    """Score record for a candidate system prompt variant evaluated on real test cases."""

    variant_id: str
    strategy_name: str
    description: str
    cases_evaluated: int
    overall_score: float
    groundedness: float
    correctness: float
    refusal_accuracy: float
    prompt_sections_override: dict[str, str] = Field(default_factory=dict)


class PromptTournamentResult(BaseModel):
    """Outcome of empirically benchmarking candidate prompts."""

    enabled: bool = True
    winner_variant_id: str = ""
    selection_rationale: str = ""
    candidates: list[PromptTournamentCandidate] = Field(default_factory=list)


class RemainingFailureSummary(BaseModel):
    """Honest disclosure of a test case still failing at the end of the factory run."""

    case_id: str
    category: str
    question: str
    failure_category: str
    score: float
    explanation: str


class FactoryReport(BaseModel):
    """Structured final quality report generated at the end of every factory run."""

    run_id: str
    generated_at: str
    agent_name: str
    executive_summary: str
    requirements_summary: dict[str, object] = Field(default_factory=dict)
    document_coverage: dict[str, object] = Field(default_factory=dict)
    groundability_summary: dict[str, object] = Field(default_factory=dict)
    agent_configuration: dict[str, object] = Field(default_factory=dict)
    tool_selection: dict[str, object] = Field(default_factory=dict)
    prompt_tournament: Optional[PromptTournamentResult] = None
    evaluation_methodology: str
    score_by_category: list[CategoryScoreSummary] = Field(default_factory=list)
    iteration_score_trajectory: list[dict[str, object]] = Field(default_factory=list)
    changes_made: list[TargetedPatch] = Field(default_factory=list)
    remaining_failures: list[RemainingFailureSummary] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    budget_stats: RunBudgetStats
    final_recommendation: str


class RegressionCaseDiff(BaseModel):
    """Case-level behavioral shift when source documents change."""

    case_id: str
    question: str
    status: str  # still_passing | new_failure | fixed | still_failing
    old_score: float
    new_score: float
    old_passed: bool
    new_passed: bool
    notes: str = ""


class RegressionDiffReport(BaseModel):
    """Report produced by Regression Mode across document revisions."""

    baseline_run_id: str
    updated_run_id: str
    total_cases: int
    suite_total_cases: int = 0
    is_partial_subset: bool = False
    baseline_document_dir: str = ""
    updated_document_dir: str = ""
    still_passing: int
    new_failures: int
    fixed_cases: int
    still_failing: int
    old_overall_score: float
    new_overall_score: float
    changed_facts_summary: list[str] = Field(default_factory=list)
    case_diffs: list[RegressionCaseDiff] = Field(default_factory=list)
