"""Failure classifier diagnosing root causes across failing evaluation cases."""

from __future__ import annotations

from typing import Optional

from app.llm.client import BaseLLMClient
from schemas.evaluation import CaseEvaluationResult, EvalCase, IterationScorecard
from schemas.optimization import FailureCategory, FailureDiagnosis


def classify_failure(
    result: CaseEvaluationResult,
    eval_case: Optional[EvalCase] = None,
) -> FailureDiagnosis:
    """Classify a single failed evaluation result into an actionable root-cause category."""
    det = result.deterministic
    judge = result.judge

    # 1. Wrong refusal (both false positives on answerable & false negatives on must_refuse)
    if not det.refusal_correct:
        if result.must_refuse:
            return FailureDiagnosis(
                case_id=result.case_id,
                category="WRONG_REFUSAL",
                severity="high",
                evidence=f"must_refuse=True but candidate attempted to answer instead of refusing ({judge.reasoning[:160]}).",
                root_cause="Refusal policy is insufficiently explicit or boundary triggers failed to catch this out-of-scope topic.",
                recommended_component="prompt_sections.refusal_policy",
            )
        return FailureDiagnosis(
            case_id=result.case_id,
            category="WRONG_REFUSAL",
            severity="high",
            evidence=f"must_refuse=False with retrieved sources {result.retrieved_sources}, yet agent refused.",
            root_cause="Over-conservative refusal policy or strict uncertainty trigger rejected a grounded question.",
            recommended_component="prompt_sections.refusal_policy",
        )

    # 2. Hallucination (hallucinated citations or unsupported claims)
    if det.hallucinated_citations or (judge.unsupported_claims and judge.groundedness_score < 0.7):
        return FailureDiagnosis(
            case_id=result.case_id,
            category="HALLUCINATION",
            severity="high",
            evidence=(
                f"Hallucinated citations={det.hallucinated_citations}; "
                f"unsupported_claims={judge.unsupported_claims[:2]}"
            ),
            root_cause="Model extrapolated beyond retrieved chunks or invented unverified citations.",
            recommended_component="prompt_sections.grounding_rules",
        )

    # 3. Tool selection/usage error
    if not det.tool_compliance_passed:
        return FailureDiagnosis(
            case_id=result.case_id,
            category="TOOL_SELECTION_ERROR",
            severity="high",
            evidence=det.tool_compliance_notes,
            root_cause="Agent answered without calling required authorized tool(s) or supplied invalid tool arguments.",
            recommended_component="tool_config.tool_usage_instructions",
        )

    # 4. Retrieval miss (expected source was not retrieved at all)
    if det.expected_source_hit_in_retrieval is False or (not result.must_refuse and not result.retrieved_sources):
        expected = eval_case.expected_sources if eval_case else []
        return FailureDiagnosis(
            case_id=result.case_id,
            category="RETRIEVAL_MISS",
            severity="high",
            evidence=f"Expected source(s) {expected} missing from retrieved sources {result.retrieved_sources}.",
            root_cause="Retriever top_k, chunking granularity, or BM25/dense hybrid weighting missed the relevant chunk.",
            recommended_component="retrieval_config",
        )

    # 5. Output contract violation
    if not det.output_contract_passed:
        return FailureDiagnosis(
            case_id=result.case_id,
            category="OUTPUT_CONTRACT_VIOLATION",
            severity="medium",
            evidence="; ".join(det.output_contract_issues),
            root_cause="Response violated format, citation presence, or length limits in output_contract.",
            recommended_component="prompt_sections.output_contract",
        )

    # 6. Insufficient context (source hit, but missing key facts & short/incomplete retrieved coverage)
    if det.expected_source_hit_in_retrieval is True and len(result.retrieved_chunk_ids) <= 2 and det.key_fact_lexical_coverage < 0.5:
        return FailureDiagnosis(
            case_id=result.case_id,
            category="INSUFFICIENT_CONTEXT",
            severity="medium",
            evidence=f"Source hit {result.retrieved_sources} with only {len(result.retrieved_chunk_ids)} chunk(s); missed facts={det.missing_key_facts_lexical[:2]}",
            root_cause="Chunk size/overlap or top_k captured partial section header without surrounding conditional details.",
            recommended_component="retrieval_config.chunk_size",
        )

    # 7. Eval defect check (e.g., ambiguous/edge expected facts absent even from ground truth)
    if result.category == "CONFLICT_OR_MISSING_INFORMATION" and judge.groundedness_score >= 0.8 and judge.correctness_score < 0.5:
        return FailureDiagnosis(
            case_id=result.case_id,
            category="EVAL_DEFECT",
            severity="low",
            evidence=f"High groundedness ({judge.groundedness_score}) on partial-info test, but strict key_fact mismatch: {judge.missing_facts[:2]}",
            root_cause="Eval key_facts expectation may require details intentionally absent in partial-information scenario.",
            recommended_component="eval_suite",
        )

    # 8. Prompt defect (evidence retrieved, no hallucination/wrong refusal, yet answer missed nuance/facts)
    return FailureDiagnosis(
        case_id=result.case_id,
        category="PROMPT_DEFECT",
        severity="medium",
        evidence=f"Retrieved {result.retrieved_sources}, correctness={judge.correctness_score:.2f}, missing={judge.missing_facts or det.missing_key_facts_lexical}",
        root_cause="Prompt synthesis/retrieval_behavior failed to extract key conditions or multi-source details from retrieved chunks.",
        recommended_component="prompt_sections.retrieval_behavior",
    )


def diagnose_scorecard(
    scorecard: IterationScorecard,
    cases_by_id: dict[str, EvalCase],
    llm: Optional[BaseLLMClient] = None,
) -> tuple[list[FailureDiagnosis], dict[str, int]]:
    """Classify all failing test cases in a scorecard and aggregate category counts."""
    diagnoses: list[FailureDiagnosis] = []
    counts: dict[str, int] = {}

    for res in scorecard.results:
        if res.passed:
            continue
        diag = classify_failure(res, eval_case=cases_by_id.get(res.case_id))
        diagnoses.append(diag)
        counts[diag.category] = counts.get(diag.category, 0) + 1

    return diagnoses, counts
