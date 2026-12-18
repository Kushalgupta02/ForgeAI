"""Empirical Prompt Tournament: benchmarks candidate system prompts via real runner + judge."""

from __future__ import annotations

import random
from typing import Optional

from app.generator.prompt_builder import build_tournament_variants
from app.judge.hybrid_judge import HybridJudge
from app.llm.budget import BudgetExhaustedError, BudgetTracker
from app.llm.client import BaseLLMClient, LLMAuthenticationError, LLMClientRequestError, LLMError
from app.runner.agent_runner import AgentRunner
from schemas.agent_definition import AgentDefinition
from schemas.documents import ParsedDocument
from schemas.evaluation import EvalCase, EvalSuite
from schemas.reporting import PromptTournamentCandidate, PromptTournamentResult


def _select_stratified_subset(suite: EvalSuite, subset_size: int = 6) -> list[EvalCase]:
    """Pick a balanced subset spanning answerable, multi-source, refusal, and edge cases."""
    by_cat: dict[str, list[EvalCase]] = {}
    for case in suite.cases:
        by_cat.setdefault(case.category, []).append(case)

    chosen: list[EvalCase] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(chosen) < min(subset_size, len(suite.cases)) and cats:
        progressed = False
        for c in cats:
            bucket = by_cat[c]
            if idx < len(bucket):
                chosen.append(bucket[idx])
                progressed = True
                if len(chosen) >= subset_size:
                    break
        if not progressed:
            break
        idx += 1
    return chosen


def run_prompt_tournament(
    base_definition: AgentDefinition,
    documents: list[ParsedDocument],
    document_dir,
    eval_suite: EvalSuite,
    agent_llm: BaseLLMClient,
    judge: HybridJudge,
    budget: Optional[BudgetTracker] = None,
    subset_size: int = 3,
    seed: int = 42,
) -> tuple[AgentDefinition, PromptTournamentResult]:
    """Evaluate 3 candidate prompt strategies empirically and apply the winning prompt."""
    variants = build_tournament_variants(base_definition.prompt_sections)
    subset = _select_stratified_subset(eval_suite, subset_size=subset_size)
    if not subset:
        return base_definition, PromptTournamentResult(
            enabled=False,
            selection_rationale="Tournament skipped: empty evaluation subset.",
        )

    # Randomize candidate evaluation order to eliminate order/position artifacts
    rng = random.Random(seed)
    ordered_variants = list(variants)
    rng.shuffle(ordered_variants)

    candidates: list[PromptTournamentCandidate] = []
    best_def = base_definition
    best_score = -1.0
    best_ground = -1.0
    best_id = ""

    for variant_id, strategy_name, desc, sections in ordered_variants:
        if budget is not None:
            ok, reason = budget.check_available()
            if not ok:
                break
        cand_def = base_definition.model_copy(deep=True)
        cand_def.prompt_sections = sections
        cand_def.sync_system_prompt()

        runner = AgentRunner(
            definition=cand_def,
            documents=documents,
            document_dir=document_dir,
            llm=agent_llm,
        )
        # Shuffle case order per candidate for position-bias mitigation
        cases_for_cand = list(subset)
        rng.shuffle(cases_for_cand)
        try:
            sc = judge.evaluate_cases(runner=runner, cases=cases_for_cand, iteration=0)
        except (LLMAuthenticationError, LLMClientRequestError):
            raise
        except (BudgetExhaustedError, LLMError):
            break

        cand_record = PromptTournamentCandidate(
            variant_id=variant_id,
            strategy_name=strategy_name,
            description=desc,
            cases_evaluated=sc.total_cases,
            overall_score=sc.overall_score,
            groundedness=sc.groundedness,
            correctness=sc.correctness,
            refusal_accuracy=sc.refusal_accuracy,
            prompt_sections_override={
                "grounding_rules": sections.grounding_rules,
                "retrieval_behavior": sections.retrieval_behavior,
                "uncertainty_handling": sections.uncertainty_handling,
                "output_contract": sections.output_contract,
            },
        )
        candidates.append(cand_record)

        if (sc.overall_score, sc.groundedness) > (best_score, best_ground):
            best_score = sc.overall_score
            best_ground = sc.groundedness
            best_id = variant_id
            best_def = cand_def

    if not candidates:
        return base_definition, PromptTournamentResult(
            enabled=True,
            winner_variant_id="variant_balanced",
            selection_rationale="Tournament stopped early due to budget; retained baseline prompt.",
        )

    candidates.sort(key=lambda c: (c.overall_score, c.groundedness), reverse=True)
    winner = candidates[0]
    best_def.evaluation_metadata.winning_prompt_variant = winner.variant_id
    rationale = (
        f"Selected `{winner.variant_id}` ({winner.strategy_name}) after empirical benchmark on "
        f"{winner.cases_evaluated} stratified eval cases: overall={winner.overall_score:.3f}, "
        f"groundedness={winner.groundedness:.3f}, correctness={winner.correctness:.3f}, "
        f"refusal_acc={winner.refusal_accuracy:.3f}."
    )
    return best_def, PromptTournamentResult(
        enabled=True,
        winner_variant_id=winner.variant_id,
        selection_rationale=rationale,
        candidates=candidates,
    )
