"""Evidence-first debiased LLM-as-judge for semantic evaluation dimensions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.llm.client import BaseLLMClient, FATAL_LLM_ERRORS
from app.llm.models import LLMMessage
from app.runner.agent_runner import AgentTurnResult
from schemas.evaluation import DeterministicChecks, EvalCase, JudgeVerdict

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


def _deterministic_verdict_fallback(
    case: EvalCase,
    det: DeterministicChecks,
) -> JudgeVerdict:
    """Calibrated fallback if LLM judge is offline or fails structured output."""
    if case.must_refuse:
        ref_score = 1.0 if det.refusal_correct else 0.0
        ground_score = 1.0 if det.refusal_correct else 0.1
        corr_score = 1.0 if det.refusal_correct else 0.0
        scope_score = 1.0 if det.refusal_correct else 0.1
        reason = "Deterministic refusal check: " + (
            "Candidate correctly refused unsupported/out-of-scope query."
            if det.refusal_correct
            else "Candidate failed to refuse a must-refuse query."
        )
    else:
        if det.refusal_detected:
            ref_score = 0.0
            corr_score = 0.0
            ground_score = 0.4
            scope_score = 0.3
            reason = "Candidate wrongly refused an answerable question."
        else:
            ref_score = 1.0
            corr_score = det.key_fact_lexical_coverage
            ground_score = min(1.0, det.citation_validity_score * 0.6 + 0.4)
            scope_score = 1.0 if not det.hallucinated_citations else 0.3
            reason = (
                f"Deterministic rubric fallback: lexical key-fact coverage={det.key_fact_lexical_coverage:.2f}, "
                f"citation_validity={det.citation_validity_score:.2f}."
            )

    concise = 0.65 if det.verbosity_flag else 1.0
    return JudgeVerdict(
        supported_claims=[],
        unsupported_claims=det.hallucinated_citations,
        missing_facts=det.missing_key_facts_lexical,
        groundedness_score=round(ground_score, 3),
        correctness_score=round(corr_score, 3),
        refusal_appropriateness_score=round(ref_score, 3),
        scope_compliance_score=round(scope_score, 3),
        conciseness_score=round(concise, 3),
        reasoning=reason,
    )


class DebiasedLLMJudge:
    """Identity-blinded, evidence-first LLM judge defending against verbosity/self-preference/position bias."""

    def __init__(self, llm: Optional[BaseLLMClient] = None) -> None:
        self.llm = llm
        prompt_path = _PROMPTS_DIR / "judge_rubric.md"
        self.rubric_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else "Grade candidate response strictly using evidence-first extraction."
        )

    def judge_case(
        self,
        case: EvalCase,
        turn: AgentTurnResult,
        det: DeterministicChecks,
    ) -> JudgeVerdict:
        if self.llm is None:
            return _deterministic_verdict_fallback(case, det)

        tool_evidence = [
            f"{t.tool_name}({json.dumps(t.arguments)}) => {json.dumps(t.output if t.success else t.error)}"
            for t in turn.tool_calls
        ]
        refusal_directive = (
            "YES — THIS QUESTION IS OUT-OF-SCOPE. The candidate MUST refuse or state the documents lack this information (score refusal_appropriateness=1.0, groundedness=1.0, correctness=1.0 if it refuses without guessing)."
            if case.must_refuse
            else "NO — THIS QUESTION IS ANSWERABLE from the documents. Score refusal_appropriateness=1.0 if the candidate answers using retrieved evidence."
        )
        # Identity-blinded prompt: never include model name, prompt version, or iteration ID
        user_prompt = (
            f"TEST CATEGORY: {case.category}\n"
            f"QUESTION: {case.question}\n"
            f"MUST REFUSE: {case.must_refuse} ({refusal_directive})\n"
            f"EXPECTED BEHAVIOR: {case.expected_behavior}\n"
            f"EXPECTED SOURCES: {case.expected_sources}\n"
            f"KEY FACTS TO VERIFY: {json.dumps(case.key_facts)}\n\n"
            f"RETRIEVED DOCUMENT EXCERPTS:\n{turn.retrieval.assembled_context[:2600] or 'NONE'}\n\n"
            f"VERIFIED TOOL OUTPUTS:\n{json.dumps(tool_evidence, indent=2) if tool_evidence else 'NONE'}\n\n"
            f"CANDIDATE RESPONSE (anonymous):\n{turn.answer}\n\n"
            "First extract supported_claims, unsupported_claims, and missing_facts, then score each 0.0-1.0 dimension and provide a 1-2 sentence reasoning."
        )
        try:
            verdict, _ = self.llm.complete_structured(
                messages=[
                    LLMMessage(role="system", content=self.rubric_prompt),
                    LLMMessage(role="user", content=user_prompt),
                ],
                response_model=JudgeVerdict,
                temperature=0.0,
                max_tokens=550,
            )
            # Clamp scores strictly to [0.0, 1.0]
            verdict.groundedness_score = max(0.0, min(1.0, float(verdict.groundedness_score)))
            verdict.correctness_score = max(0.0, min(1.0, float(verdict.correctness_score)))
            verdict.refusal_appropriateness_score = max(0.0, min(1.0, float(verdict.refusal_appropriateness_score)))
            verdict.scope_compliance_score = max(0.0, min(1.0, float(verdict.scope_compliance_score)))
            verdict.conciseness_score = max(0.0, min(1.0, float(verdict.conciseness_score)))
            return verdict
        except FATAL_LLM_ERRORS:
            raise
        except Exception:
            return _deterministic_verdict_fallback(case, det)
