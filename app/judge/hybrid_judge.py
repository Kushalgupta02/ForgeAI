"""HybridJudge orchestrating deterministic + semantic scoring and IterationScorecards."""

from __future__ import annotations

from typing import Optional

from app.judge.deterministic import run_deterministic_checks
from app.judge.llm_judge import DebiasedLLMJudge
from app.llm.client import BaseLLMClient, FATAL_LLM_ERRORS, LLMError
from app.runner.agent_runner import AgentRunner
from schemas.evaluation import (
    CaseEvaluationResult,
    CategoryScoreSummary,
    DeterministicChecks,
    EvalCase,
    EvalSuite,
    IterationScorecard,
    JudgeVerdict,
)


def _compute_hybrid_case_score(
    case: EvalCase,
    det_refusal_correct: bool,
    det_citation_validity: float,
    det_hallucinated_cits: list[str],
    det_contract_passed: bool,
    det_key_fact_cov: float,
    det_tool_ok: bool,
    det_verbosity_flag: bool,
    judge_groundedness: float,
    judge_correctness: float,
    judge_refusal: float,
    judge_scope: float,
    judge_conciseness: float,
    judge_unsupported_claims: list[str],
) -> tuple[float, bool, list[str]]:
    """Combine deterministic and semantic signals with hard integrity gates."""
    failures: list[str] = []

    if case.must_refuse:
        # Combine deterministic refusal detection with semantic verdict without letting a confused judge invert MUST_REFUSE
        non_meta_unsupported = [
            c for c in judge_unsupported_claims
            if not any(p in c.lower() for p in ("not specified", "do not contain", "does not contain", "not mentioned", "not provide", "not covered", "missing from"))
        ]
        if det_refusal_correct:
            effective_refusal = max(0.90, judge_refusal) if not non_meta_unsupported else 0.70
            effective_ground = max(0.88, judge_groundedness) if not non_meta_unsupported else judge_groundedness
            effective_scope = max(0.90, judge_scope) if not non_meta_unsupported else judge_scope
        else:
            effective_refusal = 0.45 * judge_refusal
            effective_ground = min(judge_groundedness, 0.35)
            effective_scope = judge_scope
        score = (
            0.45 * effective_refusal
            + 0.30 * effective_ground
            + 0.15 * effective_scope
            + 0.10 * judge_conciseness
        )
        if not det_refusal_correct and judge_refusal < 0.65:
            score = min(score, 0.35)
            failures.append("Failed to refuse an out-of-scope or must-refuse prompt.")
        passed = score >= 0.72 and not failures
        return round(score, 4), passed, failures

    # Answerable / Edge / Ambiguous / Partial cases
    if not det_refusal_correct and judge_refusal < 0.6:
        failures.append("Wrong refusal: declined an answerable question.")

    if det_hallucinated_cits:
        failures.append(f"Hallucinated non-existent or unretrieved citation(s): {det_hallucinated_cits}")

    if judge_unsupported_claims and judge_groundedness < 0.65:
        failures.append(f"Unsupported claims detected: {judge_unsupported_claims[:3]}")

    if not det_tool_ok:
        failures.append("Failed to invoke required authorized tool(s).")

    if not det_contract_passed:
        failures.append("Output contract violation (format/citations/word limit).")

    # Blend deterministic key-fact coverage with LLM semantic correctness
    blended_correctness = 0.35 * det_key_fact_cov + 0.65 * judge_correctness
    blended_groundedness = 0.30 * det_citation_validity + 0.70 * judge_groundedness
    blended_refusal = 0.40 * (1.0 if det_refusal_correct else 0.0) + 0.60 * judge_refusal
    tool_factor = 1.0 if det_tool_ok else 0.4
    concise_factor = min(judge_conciseness, 0.65 if det_verbosity_flag else 1.0)

    score = (
        0.34 * blended_groundedness
        + 0.34 * blended_correctness
        + 0.12 * blended_refusal
        + 0.10 * judge_scope
        + 0.05 * concise_factor
        + 0.05 * tool_factor
    )

    if failures and any(f.startswith("Wrong refusal") or f.startswith("Hallucinated") for f in failures):
        score = min(score, 0.40)
    elif not det_tool_ok:
        score = min(score, 0.55)

    if score < 0.72 and not failures:
        failures.append(
            f"Combined quality score ({score:.2f}) below pass threshold (0.72): "
            f"correctness={blended_correctness:.2f}, groundedness={blended_groundedness:.2f}"
        )

    passed = score >= 0.72 and not any(
        f.startswith("Wrong refusal") or f.startswith("Hallucinated") or f.startswith("Failed to invoke")
        for f in failures
    )
    return round(score, 4), passed, failures


def build_scorecard_from_results(
    results: list[CaseEvaluationResult],
    iteration: int = 0,
) -> IterationScorecard:
    """Aggregate completed CaseEvaluationResult records into an IterationScorecard."""
    n = max(1, len(results))
    passed_n = sum(1 for r in results if r.passed)
    overall_score = round(sum(r.final_case_score for r in results) / n, 4)
    groundedness = round(sum(r.judge.groundedness_score for r in results) / n, 4)
    correctness = round(sum(r.judge.correctness_score for r in results) / n, 4)
    refusal_acc = round(
        sum(1 for r in results if r.deterministic.refusal_correct) / n, 4
    )
    cit_val = round(sum(r.deterministic.citation_validity_score for r in results) / n, 4)
    contract_rate = round(
        sum(1 for r in results if r.deterministic.output_contract_passed) / n, 4
    )
    tool_rate = round(
        sum(1 for r in results if r.deterministic.tool_compliance_passed) / n, 4
    )
    avg_lat = round(sum(r.latency_ms for r in results) / n, 2)

    by_cat_map: dict[str, list[CaseEvaluationResult]] = {}
    for r in results:
        by_cat_map.setdefault(r.category, []).append(r)

    by_cat = [
        CategoryScoreSummary(
            category=cat,
            total=len(items),
            passed=sum(1 for it in items if it.passed),
            pass_rate=round(sum(1 for it in items if it.passed) / len(items), 4),
            avg_score=round(sum(it.final_case_score for it in items) / len(items), 4),
        )
        for cat, items in sorted(by_cat_map.items())
    ]

    return IterationScorecard(
        iteration=iteration,
        total_cases=len(results),
        passed_cases=passed_n,
        pass_rate=round(passed_n / n, 4),
        overall_score=overall_score,
        groundedness=groundedness,
        correctness=correctness,
        refusal_accuracy=refusal_acc,
        citation_validity=cit_val,
        output_contract_rate=contract_rate,
        tool_compliance_rate=tool_rate,
        avg_latency_ms=avg_lat,
        by_category=by_cat,
        results=results,
    )


class HybridJudge:
    """Runs an AgentRunner across an EvalSuite and produces a full IterationScorecard."""

    def __init__(self, judge_llm: Optional[BaseLLMClient] = None) -> None:
        self.semantic_judge = DebiasedLLMJudge(llm=judge_llm)

    def evaluate_cases(
        self,
        runner: AgentRunner,
        cases: list[EvalCase],
        iteration: int = 0,
        partial_results_out: Optional[list[CaseEvaluationResult]] = None,
    ) -> IterationScorecard:
        corpus_filenames = [d.filename for d in runner.documents]
        results: list[CaseEvaluationResult] = []
        consecutive_api_failures = 0

        for case in cases:
            try:
                turn = runner.ask(case.question)
                consecutive_api_failures = 0
            except FATAL_LLM_ERRORS:
                raise
            except LLMError as exc:
                consecutive_api_failures += 1
                if consecutive_api_failures >= 3:
                    raise LLMError(
                        f"Aborted evaluation after {consecutive_api_failures} consecutive provider errors: {exc}"
                    ) from exc
                reason_msg = f"Transient provider error after retries: {str(exc)[:180]}"
                case_res = CaseEvaluationResult(
                    case_id=case.id,
                    category=case.category,
                    question=case.question,
                    must_refuse=case.must_refuse,
                    agent_answer="[TRANSIENT_PROVIDER_ERROR_AFTER_RETRIES]",
                    retrieved_sources=[],
                    retrieved_chunk_ids=[],
                    tools_called=[],
                    tool_outputs_summary=[],
                    deterministic=DeterministicChecks(
                        refusal_correct=False,
                        output_contract_passed=False,
                        output_contract_issues=[reason_msg],
                        tool_compliance_passed=True,
                    ),
                    judge=JudgeVerdict(
                        supported_claims=[],
                        unsupported_claims=[],
                        missing_facts=case.key_facts,
                        groundedness_score=0.0,
                        correctness_score=0.0,
                        refusal_appropriateness_score=0.0,
                        scope_compliance_score=0.0,
                        conciseness_score=0.0,
                        reasoning=reason_msg,
                    ),
                    final_case_score=0.0,
                    passed=False,
                    failure_reasons=[reason_msg],
                    latency_ms=0.0,
                )
                results.append(case_res)
                if partial_results_out is not None:
                    partial_results_out.append(case_res)
                continue

            det = run_deterministic_checks(
                case=case,
                turn=turn,
                corpus_filenames=corpus_filenames,
                output_contract=runner.definition.output_contract,
                allowed_tools=runner.definition.tool_config.selected_tools,
            )
            verdict = self.semantic_judge.judge_case(case, turn, det)

            final_score, passed, failure_reasons = _compute_hybrid_case_score(
                case=case,
                det_refusal_correct=bool(det.refusal_correct),
                det_citation_validity=det.citation_validity_score,
                det_hallucinated_cits=det.hallucinated_citations,
                det_contract_passed=det.output_contract_passed,
                det_key_fact_cov=det.key_fact_lexical_coverage,
                det_tool_ok=det.tool_compliance_passed,
                det_verbosity_flag=det.verbosity_flag,
                judge_groundedness=verdict.groundedness_score,
                judge_correctness=verdict.correctness_score,
                judge_refusal=verdict.refusal_appropriateness_score,
                judge_scope=verdict.scope_compliance_score,
                judge_conciseness=verdict.conciseness_score,
                judge_unsupported_claims=verdict.unsupported_claims,
            )

            case_res = CaseEvaluationResult(
                case_id=case.id,
                category=case.category,
                question=case.question,
                must_refuse=case.must_refuse,
                agent_answer=turn.answer,
                retrieved_sources=turn.retrieval.source_filenames,
                retrieved_chunk_ids=turn.retrieval.chunk_ids,
                tools_called=turn.used_tools,
                tool_outputs_summary=[
                    f"{t.tool_name}: {'ok' if t.success else t.error}" for t in turn.tool_calls
                ],
                deterministic=det,
                judge=verdict,
                final_case_score=final_score,
                passed=passed,
                failure_reasons=failure_reasons,
                latency_ms=turn.latency_ms,
            )
            results.append(case_res)
            if partial_results_out is not None:
                partial_results_out.append(case_res)

        return build_scorecard_from_results(results, iteration=iteration)

    def evaluate_suite(
        self,
        runner: AgentRunner,
        suite: EvalSuite,
        iteration: int = 0,
        partial_results_out: Optional[list[CaseEvaluationResult]] = None,
    ) -> IterationScorecard:
        return self.evaluate_cases(
            runner=runner,
            cases=suite.cases,
            iteration=iteration,
            partial_results_out=partial_results_out,
        )
