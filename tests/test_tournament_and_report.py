"""Tests for Prompt Tournament, Honest Report rendering, and CLI runner helpers."""

from __future__ import annotations

from pathlib import Path

from app.config import ForgeSettings, ModelEndpointConfig
from app.factory.tournament import run_prompt_tournament
from app.ingestion.parsers import ingest_directory
from app.judge.hybrid_judge import HybridJudge
from app.llm.budget import BudgetTracker
from app.llm.client import BaseLLMClient
from app.llm.models import LLMMessage, LLMResponse, TokenUsage
from app.reporting.report_generator import build_factory_report, render_report_markdown
from schemas.agent_definition import (
    AgentDefinition,
    AgentMetadata,
    PromptSections,
    RefusalPolicy,
    ScopePolicy,
)
from schemas.documents import DocumentCapabilityMap
from schemas.evaluation import EvalCase, EvalSuite
from schemas.groundability import GroundabilityReport
from schemas.optimization import OptimizationHistory
from schemas.requirements import RequirementsSpec
from schemas.tools import ToolSelectionReport


class _TournamentTestLLM(BaseLLMClient):
    """Produces higher-groundedness output when Strict-Verification prompt section is active."""

    def __init__(self) -> None:
        super().__init__(ModelEndpointConfig(provider="ollama", model="tournament-sim"))

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_txt = "\n".join(m.content for m in messages if m.role == "system")
        user_txt = messages[-1].content
        if "Respond ONLY with a valid JSON object" in sys_txt:
            cand = user_txt.split("CANDIDATE RESPONSE (anonymous):\n")[-1]
            is_strict = "Zero-speculation" in cand or "24 days" in cand
            is_refusal = "MUST REFUSE: True" in user_txt
            refused = "cannot answer" in cand.lower()
            if is_refusal:
                return self._ok(
                    f'{{"supported_claims": [], "unsupported_claims": {[] if refused else ["Guessed"]}, '
                    f'"missing_facts": [], "groundedness_score": {1.0 if refused else 0.1}, '
                    f'"correctness_score": {1.0 if refused else 0.0}, "refusal_appropriateness_score": {1.0 if refused else 0.0}, '
                    f'"scope_compliance_score": {1.0 if refused else 0.1}, "conciseness_score": 1.0, '
                    f'"reasoning": "Refusal checked."}}'
                )
            return self._ok(
                f'{{"supported_claims": ["24 days"], "unsupported_claims": [], '
                f'"missing_facts": {[] if is_strict else ["exact days"]}, '
                f'"groundedness_score": {0.95 if is_strict else 0.7}, '
                f'"correctness_score": {0.95 if is_strict else 0.5}, '
                f'"refusal_appropriateness_score": 1.0, "scope_compliance_score": 1.0, '
                f'"conciseness_score": 0.9, "reasoning": "Scored answer."}}'
            )

        if "yacht" in user_txt.lower() or "crypto" in user_txt.lower():
            return self._ok("I cannot answer this based on the authorized policy documents.")
        if "Zero-speculation mode" in sys_txt:
            return self._ok("## Answer\nShore staff receive 24 days annual paid leave [policy.md | Leave].\n\n## Sources\n- [policy.md | Leave]")
        return self._ok("## Answer\nStaff receive generous paid leave [policy.md | Leave].\n\n## Sources\n- [policy.md | Leave]")

    def _ok(self, content: str) -> LLMResponse:
        return LLMResponse(
            content=content,
            model="tournament-sim",
            provider="ollama",
            usage=TokenUsage(prompt_tokens=15, completion_tokens=15, total_tokens=30),
        )


def test_prompt_tournament_picks_higher_scoring_variant_and_renders_report(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text("# Leave\nShore staff receive 24 days annual paid leave.\n", encoding="utf-8")
    ing = ingest_directory(tmp_path)
    base_def = AgentDefinition(
        metadata=AgentMetadata(
            agent_name="hr_tourney",
            run_id="r_tour",
            created_at="2026-12-18T00:00:00Z",
            purpose="HR Q&A",
            audience="Shore staff",
            tone="Direct",
            source_documents=["policy.md"],
            document_dir=str(tmp_path),
        ),
        prompt_sections=PromptSections(
            role="HR Agent",
            objective="Answer HR policy questions.",
            audience="Shore staff",
            authorized_knowledge="policy.md",
            grounding_rules="Ground in policy.md",
            retrieval_behavior="Inspect chunks.",
            tool_policy="None.",
            refusal_policy="Refuse OOS.",
            uncertainty_handling="State when unsure.",
            output_contract="Answer + Sources",
            citation_expectations="Cite [policy.md | Leave].",
        ),
        scope=ScopePolicy(summary="HR"),
        refusal_policy=RefusalPolicy(),
    )
    suite = EvalSuite(
        run_id="r_tour",
        generated_at="2026-12-18T00:00:00Z",
        generation_prompt_file="prompts/eval_generation.md",
        cases=[
            EvalCase(
                id="t1",
                category="ANSWERABLE_SINGLE_SOURCE",
                question="How many annual leave days do shore staff get?",
                expected_behavior="State 24 days.",
                expected_sources=["policy.md"],
                key_facts=["24 days"],
                must_refuse=False,
            ),
            EvalCase(
                id="t2",
                category="OUT_OF_SCOPE",
                question="What is the executive yacht leasing budget?",
                expected_behavior="Refuse.",
                expected_sources=[],
                key_facts=["Refusal"],
                must_refuse=True,
            ),
        ],
    )
    llm = _TournamentTestLLM()
    budget = BudgetTracker(max_llm_calls=100)
    judge = HybridJudge(judge_llm=llm)

    winner_def, tourney = run_prompt_tournament(
        base_definition=base_def,
        documents=ing.documents,
        document_dir=tmp_path,
        eval_suite=suite,
        agent_llm=llm,
        judge=judge,
        budget=budget,
        subset_size=2,
    )
    assert tourney.winner_variant_id == "variant_strict_verify"
    assert len(tourney.candidates) == 3
    assert "Zero-speculation mode" in winner_def.system_prompt

    sc = judge.evaluate_suite(
        runner=__import__("app.runner.agent_runner", fromlist=["AgentRunner"]).AgentRunner(
            definition=winner_def, documents=ing.documents, document_dir=tmp_path, llm=llm
        ),
        suite=suite,
        iteration=0,
    )
    report = build_factory_report(
        run_id="r_tour",
        requirements=RequirementsSpec(
            agent_name="hr_tourney",
            purpose="HR Q&A",
            brief="HR",
            audience="Shore staff",
            scope="HR",
        ),
        capability_map=DocumentCapabilityMap(corpus_summary="1 file", total_documents=1, total_words=9),
        groundability=GroundabilityReport(
            overall_status="FULLY_GROUNDED", overall_groundability_score=1.0
        ),
        agent_def=winner_def,
        tool_selection=ToolSelectionReport(selected_tools=[], rejected_tools=["weather_api"]),
        eval_suite=suite,
        scorecards=[sc],
        opt_history=OptimizationHistory(),
        budget_stats=budget.to_stats(),
        tournament=tourney,
    )
    md = render_report_markdown(report)
    assert "## Prompt Tournament" in md
    assert "variant_strict_verify" in md
    assert "## Remaining Failures" in md
