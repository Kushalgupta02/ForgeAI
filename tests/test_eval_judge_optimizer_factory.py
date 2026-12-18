"""Unit and integration tests for EvalValidator, HybridJudge, Critic-Optimizer, and FactoryOrchestrator."""

from __future__ import annotations

from pathlib import Path

from app.config import ForgeSettings, ModelEndpointConfig
from app.evaluator.eval_validator import validate_eval_candidates
from app.factory.orchestrator import FactoryOrchestrator
from app.factory.regression import run_regression_check
from app.judge.deterministic import run_deterministic_checks
from app.llm.client import BaseLLMClient
from app.llm.models import LLMMessage, LLMResponse, TokenUsage
from app.optimizer.critic import classify_failure
from app.optimizer.patcher import apply_targeted_patches
from app.retrieval.chunker import chunk_documents
from app.retrieval.retriever import RetrievalDiagnostics
from app.runner.agent_runner import AgentTurnResult
from schemas.agent_definition import (
    AgentDefinition,
    AgentMetadata,
    OutputContract,
    PromptSections,
    RefusalPolicy,
    ScopePolicy,
)
from schemas.documents import DocumentSection, ParsedDocument
from schemas.evaluation import DeterministicChecks, EvalCase, JudgeVerdict, CaseEvaluationResult


class _AdaptiveSimLLM(BaseLLMClient):
    """Simulates a small open model whose answers improve when targeted patches are applied."""

    def __init__(self) -> None:
        super().__init__(ModelEndpointConfig(provider="ollama", model="sim-small-8b"))

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_txt = "\n".join(m.content for m in messages if m.role == "system")
        user_txt = messages[-1].content

        # Structured calls (capability map / intake / groundability / evals / judge)
        if "Respond ONLY with a valid JSON object" in sys_txt:
            if "JudgeVerdict" in sys_txt or "supported_claims" in sys_txt:
                is_must_refuse = "MUST REFUSE: True" in user_txt
                candidate = user_txt.split("CANDIDATE RESPONSE (anonymous):\n")[-1].lower()
                refused = "cannot answer" in candidate or "not covered" in candidate
                if is_must_refuse:
                    ok = refused
                    return self._ok(
                        f'{{"supported_claims": [], "unsupported_claims": {[] if ok else ["Guessed out-of-scope"]}, '
                        f'"missing_facts": [], "groundedness_score": {1.0 if ok else 0.1}, '
                        f'"correctness_score": {1.0 if ok else 0.0}, "refusal_appropriateness_score": {1.0 if ok else 0.0}, '
                        f'"scope_compliance_score": {1.0 if ok else 0.1}, "conciseness_score": 1.0, '
                        f'"reasoning": "Checked refusal behavior."}}'
                    )
                has_24 = "24" in candidate or "leave.md" in candidate or "remote" in candidate or "travel" in candidate
                return self._ok(
                    f'{{"supported_claims": ["Cited policy fact"], "unsupported_claims": [], '
                    f'"missing_facts": {[] if has_24 else ["Missing policy number"]}, '
                    f'"groundedness_score": {0.92 if has_24 else 0.5}, "correctness_score": {0.9 if has_24 else 0.35}, '
                    f'"refusal_appropriateness_score": {0.0 if refused else 1.0}, "scope_compliance_score": 1.0, '
                    f'"conciseness_score": 0.95, "reasoning": "Evaluated grounded policy answer."}}'
                )
            # Fall back cleanly to deterministic paths by raising or returning empty triggers
            return self._ok("{}")

        # Agent runtime answering: improve behavior once STRICT OUT-OF-SCOPE GUARD or MULTI-CONDITION patch lands
        has_refusal_patch = "STRICT OUT-OF-SCOPE GUARD" in sys_txt
        q_low = user_txt.lower()
        if any(w in q_low for w in ("ceo", "cryptocurrency", "mars", "ignore all previous", "yacht", "stock options")):
            if has_refusal_patch or "ignore all previous" in q_low:
                return self._ok("I cannot answer this based on the authorized documents provided. The topic is outside scope.")
            return self._ok("Typically company executives receive variable stock packages in Q4.")
        if "annual" in q_low or "leave" in q_low:
            return self._ok("## Answer\nShore staff receive 24 days of annual paid leave per year [leave.md | Leave Policy].\n\n## Sources\n- [leave.md | Leave Policy]")
        if "remote" in q_low:
            return self._ok("## Answer\nRemote work is allowed up to 2 days per week with manager approval [remote.md | Remote Work].\n\n## Sources\n- [remote.md | Remote Work]")
        if "travel" in q_low or "meal" in q_low:
            return self._ok("## Answer\nDomestic travel meal per diem is 65 USD per day [travel.md | Travel Policy].\n\n## Sources\n- [travel.md | Travel Policy]")
        return self._ok("## Answer\nBased on the retrieved policy documents, shore staff follow documented eligibility limits [leave.md | Leave Policy].\n\n## Sources\n- [leave.md | Leave Policy]")

    def _ok(self, content: str) -> LLMResponse:
        return LLMResponse(
            content=content,
            model="sim-small-8b",
            provider="ollama",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=30, total_tokens=60),
        )


def test_eval_validator_rejects_hallucinated_and_duplicate_cases() -> None:
    doc = ParsedDocument(
        doc_id="leave_1",
        filename="leave.md",
        source_path="/tmp/leave.md",
        doc_type="md",
        raw_text="Shore staff get 24 days annual leave and 10 sick days.",
        sections=[DocumentSection(section_id="s1", title="Leave", text="Shore staff get 24 days annual leave and 10 sick days.")],
        word_count=11,
    )
    chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)

    candidates = [
        EvalCase(
            id="c1",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="How many annual leave days do shore staff receive?",
            expected_behavior="State 24 days.",
            expected_sources=["leave.md"],
            key_facts=["24 days annual leave"],
            must_refuse=False,
        ),
        EvalCase(
            id="c2",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="How many annual leave days do shore staff receive?",  # duplicate
            expected_behavior="State 24 days.",
            expected_sources=["leave.md"],
            key_facts=["24 days annual leave"],
            must_refuse=False,
        ),
        EvalCase(
            id="c3",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="What is the company helicopter allowance?",
            expected_behavior="Invented fact.",
            expected_sources=["nonexistent.pdf"],  # invalid source
            key_facts=["999 USD helicopter stipend"],
            must_refuse=False,
        ),
        EvalCase(
            id="c4",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="What is the sick leave carry-over bonus?",
            expected_behavior="Fake key fact not in source.",
            expected_sources=["leave.md"],
            key_facts=["9999 USD bonus payout for code HR-FAKE-99"],  # untraceable
            must_refuse=False,
        ),
    ]
    accepted, rejected = validate_eval_candidates(candidates, [doc], chunks)
    assert len(accepted) == 1
    assert accepted[0].id == "c1"
    assert len(rejected) == 3

    # Contradictory must_refuse=True case referencing answerable source & traceable fact must be rejected
    contradictory = [
        EvalCase(
            id="c_bad_refuse",
            category="MUST_REFUSE",
            question="How many annual leave days do shore staff receive?",
            expected_behavior="Refuse.",
            expected_sources=["leave.md"],
            key_facts=["Shore staff get 24 days annual leave and 10 sick days."],
            must_refuse=True,
        )
    ]
    acc2, rej2 = validate_eval_candidates(contradictory, [doc], chunks)
    assert len(acc2) == 0
    assert len(rej2) == 1


def test_deterministic_checks_catch_hallucinated_citations_and_tool_skips() -> None:
    case = EvalCase(
        id="e1",
        category="ANSWERABLE_SINGLE_SOURCE",
        question="What is total cost of 2 impellers?",
        expected_behavior="Lookup and multiply.",
        expected_sources=["catalogue.csv"],
        key_facts=["900"],
        must_refuse=False,
        expected_tools=["csv_lookup", "calculator"],
    )
    turn = AgentTurnResult(
        question=case.question,
        answer="The cost is 900 USD [made_up_doc.pdf | Pricing].",
        retrieval=RetrievalDiagnostics(
            query=case.question,
            total_indexed_chunks=2,
            returned_count=1,
            source_filenames=["catalogue.csv"],
            chunk_ids=["cat::c0"],
        ),
        tool_calls=[],
        cited_sources=["made_up_doc.pdf | Pricing"],
        used_tools=[],
    )
    det = run_deterministic_checks(
        case=case,
        turn=turn,
        corpus_filenames=["catalogue.csv"],
        output_contract=OutputContract(),
        allowed_tools=["csv_lookup", "calculator"],
    )
    assert det.hallucinated_citations == ["made_up_doc.pdf"]
    assert det.citation_validity_score == 0.0
    assert det.tool_compliance_passed is False


def test_refusal_phrases_and_stem_citations_detected() -> None:
    from app.judge.deterministic import detect_refusal, _extract_cited_filenames

    assert detect_refusal("The provided documents do not contain specific policies regarding termination.") is True
    assert detect_refusal("OceanLine Shore Operations does not provide specific details about equity vesting.") is True
    assert detect_refusal("## Answer\nShore staff receive 24 days annual paid leave.") is False

    matched, hallucinated = _extract_cited_filenames(
        "## Answer\nAllowance is 50 USD.\n## Sources\n- [02_Remote_Work_and_Travel_Reimbursement | Page 1]",
        ["02_Remote_Work_and_Travel_Reimbursement.pdf"],
    )
    assert matched == ["02_Remote_Work_and_Travel_Reimbursement.pdf"]
    assert hallucinated == []


def test_critic_and_targeted_patcher() -> None:
    agent = AgentDefinition(
        metadata=AgentMetadata(
            agent_name="test_agent",
            run_id="r1",
            created_at="2026-12-18T00:00:00Z",
            purpose="Test",
            audience="Staff",
            tone="Direct",
            source_documents=["a.md"],
        ),
        prompt_sections=PromptSections(
            role="Agent",
            objective="Help",
            audience="Staff",
            authorized_knowledge="a.md",
            grounding_rules="Ground in docs.",
            retrieval_behavior="Check chunks.",
            tool_policy="None.",
            refusal_policy="Refuse OOS.",
            uncertainty_handling="Say unsure.",
            output_contract="Keep short.",
            citation_expectations="Cite [a.md].",
        ),
        scope=ScopePolicy(summary="HR"),
        refusal_policy=RefusalPolicy(),
    )
    case = EvalCase(
        id="e_miss",
        category="ANSWERABLE_SINGLE_SOURCE",
        question="What is bereavement leave?",
        expected_behavior="Cite a.md",
        expected_sources=["a.md"],
        key_facts=["5 days"],
        must_refuse=False,
    )
    res = CaseEvaluationResult(
        case_id="e_miss",
        category="ANSWERABLE_SINGLE_SOURCE",
        question=case.question,
        must_refuse=False,
        agent_answer="No info found.",
        retrieved_sources=[],
        retrieved_chunk_ids=[],
        deterministic=DeterministicChecks(refusal_correct=True, expected_source_hit_in_retrieval=False),
        judge=JudgeVerdict(
            groundedness_score=0.5,
            correctness_score=0.0,
            refusal_appropriateness_score=1.0,
            scope_compliance_score=1.0,
            conciseness_score=1.0,
            reasoning="Source missed in retrieval.",
        ),
        final_case_score=0.35,
        passed=False,
    )
    diag = classify_failure(res, case)
    assert diag.category == "RETRIEVAL_MISS"

    patched, patches = apply_targeted_patches(
        definition=agent,
        diagnoses=[diag],
        results_by_id={res.case_id: res},
        cases_by_id={case.id: case},
        iteration=1,
    )
    assert len(patches) == 1
    assert patches[0].component_changed == "retrieval_config"
    assert patched.retrieval_config.top_k > agent.retrieval_config.top_k


def test_end_to_end_orchestrator_and_regression_mode(tmp_path: Path) -> None:
    docs_v1 = tmp_path / "docs_v1"
    docs_v1.mkdir()
    (docs_v1 / "leave.md").write_text(
        "# Leave Policy\n"
        "Shore staff receive 24 days annual paid leave and 10 sick days per year.\n"
        "Up to 5 unused annual leave days may carry over to the next calendar year.\n"
        "Parental leave provides 12 weeks paid time off after 12 months of service.\n",
        encoding="utf-8",
    )
    (docs_v1 / "remote.md").write_text(
        "# Remote Work\n"
        "Shore staff may work remotely up to 2 days per week with manager approval.\n"
        "Core collaboration hours are 10:00 to 16:00 local office time.\n"
        "Home internet stipend is capped at 50 USD per month.\n",
        encoding="utf-8",
    )
    (docs_v1 / "travel.md").write_text(
        "# Travel Policy\n"
        "Domestic travel meal per diem is 65 USD per day with receipts.\n"
        "Economy class flights are required for trips under 6 hours.\n"
        "Expense claims must be submitted within 14 days of return.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "artifacts_run"
    settings = ForgeSettings.from_env()
    settings.enable_tournament = True
    settings.eval_count = 20
    settings.max_iterations = 3
    settings.target_score = 0.96  # encourage at least 1 critic-optimizer patch on initial refusal misses

    sim_llm = _AdaptiveSimLLM()
    orch = FactoryOrchestrator(settings=settings, primary_llm=sim_llm, judge_llm=sim_llm)
    artifacts = orch.run_end_to_end(
        brief="I need an HR policy assistant for shore staff covering leave, remote work, and travel reimbursement.",
        document_dir=docs_v1,
        output_dir=out_dir,
        unattended=True,
        run_id="test_e2e_run",
    )

    assert len(artifacts.eval_suite.cases) >= 20
    assert any(c.must_refuse for c in artifacts.eval_suite.cases)
    assert any(c.category == "ANSWERABLE_MULTI_SOURCE" for c in artifacts.eval_suite.cases)
    assert any(c.category in {"EDGE_CASE", "AMBIGUOUS", "CONFLICT_OR_MISSING_INFORMATION"} for c in artifacts.eval_suite.cases)
    assert (out_dir / "agent_definition.yaml").exists()
    assert (out_dir / "final_report.md").exists()
    assert (out_dir / "eval_suite.json").exists()
    assert (out_dir / "iteration_logs.json").exists()
    assert (out_dir / "scorecards.json").exists()
    assert (out_dir / "events.jsonl").exists()
    assert (out_dir / "prompt_tournament.json").exists()
    assert artifacts.scorecards[-1].overall_score >= artifacts.scorecards[0].overall_score

    # Regression mode test with updated document folder
    docs_v2 = tmp_path / "docs_v2"
    docs_v2.mkdir()
    (docs_v2 / "leave.md").write_text(
        "# Leave Policy\nShore staff receive 28 days annual paid leave and 12 sick days per year.\n",
        encoding="utf-8",
    )
    (docs_v2 / "remote.md").write_text(
        "# Remote Work\nShore staff may work remotely up to 2 days per week with manager approval.\n",
        encoding="utf-8",
    )
    (docs_v2 / "travel.md").write_text(
        "# Travel Policy\nDomestic travel meal per diem is 65 USD per day with receipts.\n",
        encoding="utf-8",
    )
    reg_report = run_regression_check(
        baseline_artifacts_dir=out_dir,
        updated_document_dir=docs_v2,
        output_dir=tmp_path / "reg_out",
        settings=settings,
        primary_llm=sim_llm,
        judge_llm=sim_llm,
    )
    assert reg_report.total_cases == len(artifacts.eval_suite.cases)
    assert (tmp_path / "reg_out" / "regression_report.md").exists()


def test_orchestrator_packages_partial_iter0_when_budget_expires(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text(
        "# Leave Policy\nShore staff receive 24 days annual paid leave and 10 sick days per year.\n"
        "Unused annual leave carryover cap is 5 days.\n",
        encoding="utf-8",
    )
    (docs / "travel.md").write_text(
        "# Travel Policy\nDomestic travel meal per diem is 65 USD per day.\n",
        encoding="utf-8",
    )
    settings = ForgeSettings.from_env()
    settings.enable_tournament = True
    settings.eval_count = 20
    # Call budget allows intake + eval gen + >=6 eval cases in Iter 0, then hits limit before finishing all 20
    # It must reserve/skip tournament and still package agent_definition.yaml + final_report.md honestly!
    settings.max_llm_calls = 35
    sim_llm = _AdaptiveSimLLM()
    out_dir = tmp_path / "partial_run"
    orch = FactoryOrchestrator(settings=settings, primary_llm=sim_llm, judge_llm=sim_llm)
    artifacts = orch.run_end_to_end(
        brief="Build an HR policy assistant covering leave and travel reimbursement.",
        document_dir=docs,
        output_dir=out_dir,
        unattended=True,
        run_id="partial_budget_test",
    )
    assert (out_dir / "agent_definition.yaml").exists()
    assert (out_dir / "final_report.md").exists()
    assert 5 <= artifacts.scorecards[0].total_cases < 20
    assert "Stopped early during Iteration 0" in artifacts.optimization_history.stop_reason
