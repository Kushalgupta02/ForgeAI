"""Evaluation suite, deterministic checks, hybrid judge, and scorecard schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


EvalCategory = Literal[
    "ANSWERABLE_SINGLE_SOURCE",
    "ANSWERABLE_MULTI_SOURCE",
    "OUT_OF_SCOPE",
    "MUST_REFUSE",
    "AMBIGUOUS",
    "EDGE_CASE",
    "CONFLICT_OR_MISSING_INFORMATION",
]


class EvalCase(BaseModel):
    """Single auto-generated evaluation test case with traceable ground truth."""

    id: str
    category: EvalCategory
    question: str
    expected_behavior: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    expected_tools: list[str] = Field(default_factory=list)
    validation_notes: Optional[str] = None


class EvalValidationIssue(BaseModel):
    """Reason an auto-generated candidate eval case was rejected or repaired."""

    case_id: str
    question: str
    reason: str


class EvalSuite(BaseModel):
    """Validated auto-generated evaluation suite."""

    run_id: str
    generated_at: str
    generation_prompt_file: str
    total_candidates_generated: int = 0
    rejected_candidates_count: int = 0
    rejected_details: list[EvalValidationIssue] = Field(default_factory=list)
    cases: list[EvalCase] = Field(default_factory=list)
    category_counts: dict[str, int] = Field(default_factory=dict)


class DeterministicChecks(BaseModel):
    """Objective programmatic checks executed prior to semantic judging."""

    refusal_detected: bool = False
    refusal_correct: Optional[bool] = None
    expected_source_hit_in_retrieval: Optional[bool] = None
    cited_sources: list[str] = Field(default_factory=list)
    citation_validity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    hallucinated_citations: list[str] = Field(default_factory=list)
    output_contract_passed: bool = True
    output_contract_issues: list[str] = Field(default_factory=list)
    key_fact_lexical_coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    missing_key_facts_lexical: list[str] = Field(default_factory=list)
    tool_compliance_passed: bool = True
    tool_compliance_notes: str = ""
    word_count: int = 0
    verbosity_flag: bool = False


class JudgeVerdict(BaseModel):
    """Evidence-first debiased LLM judge verdict for semantic dimensions."""

    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    groundedness_score: float = Field(ge=0.0, le=1.0)
    correctness_score: float = Field(ge=0.0, le=1.0)
    refusal_appropriateness_score: float = Field(ge=0.0, le=1.0)
    scope_compliance_score: float = Field(ge=0.0, le=1.0)
    conciseness_score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class CaseEvaluationResult(BaseModel):
    """Complete evaluation record for one test case."""

    case_id: str
    category: EvalCategory
    question: str
    must_refuse: bool
    agent_answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    tool_outputs_summary: list[str] = Field(default_factory=list)
    deterministic: DeterministicChecks
    judge: JudgeVerdict
    final_case_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    raw_trace: dict[str, Any] = Field(default_factory=dict)


class CategoryScoreSummary(BaseModel):
    """Per-category score breakdown."""

    category: str
    total: int
    passed: int
    pass_rate: float
    avg_score: float


class IterationScorecard(BaseModel):
    """Aggregate evaluation metrics for one factory iteration."""

    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    overall_score: float
    groundedness: float
    correctness: float
    refusal_accuracy: float
    citation_validity: float
    output_contract_rate: float
    tool_compliance_rate: float
    avg_latency_ms: float
    by_category: list[CategoryScoreSummary] = Field(default_factory=list)
    results: list[CaseEvaluationResult] = Field(default_factory=list)
