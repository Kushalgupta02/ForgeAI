"""ForgeAI FactoryOrchestrator: runs the complete staged pipeline end-to-end."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.config import ForgeSettings
from app.evaluator.eval_generator import EvalGenerator
from app.factory.tournament import run_prompt_tournament
from app.generator.agent_generator import AgentGenerator
from app.ingestion.capability_map import build_document_capability_map
from app.ingestion.parsers import ingest_directory
from app.intake.checkpoint import run_cli_checkpoint
from app.intake.groundability import GroundabilityGuard, apply_groundability_refinements
from app.intake.interviewer import IntakeInterviewer
from app.judge.hybrid_judge import HybridJudge, build_scorecard_from_results
from app.llm.budget import BudgetExhaustedError, BudgetTracker
from app.llm.client import (
    BaseLLMClient,
    LLMAuthenticationError,
    LLMClientRequestError,
    LLMError,
    LLMRateLimitError,
    create_factory_clients,
)
from app.observability.logger import RunObserver, generate_run_id
from app.optimizer.critic import diagnose_scorecard
from app.optimizer.patcher import apply_targeted_patches
from app.reporting.report_generator import build_factory_report, save_report
from app.runner.agent_runner import AgentRunner
from app.tools.selector import select_tools_for_agent
from schemas.agent_definition import AgentDefinition
from schemas.documents import DocumentCapabilityMap, IngestionResult
from schemas.evaluation import CaseEvaluationResult, EvalSuite, IterationScorecard
from schemas.groundability import GroundabilityReport
from schemas.optimization import (
    IterationRecord,
    OptimizationHistory,
    RegressionDelta,
)
from schemas.reporting import FactoryReport, PromptTournamentResult
from schemas.requirements import ClarifyingQuestion, RequirementsSpec
from schemas.tools import ToolSelectionReport


@dataclass
class IntakeContext:
    """Intermediate state before human checkpoint approval."""

    run_id: str
    output_dir: Path
    brief: str
    document_dir: Path
    ingestion: IngestionResult
    capability_map: DocumentCapabilityMap
    questions: list[ClarifyingQuestion]
    requirements: RequirementsSpec
    groundability: GroundabilityReport


@dataclass
class FactoryRunArtifacts:
    """Complete artifacts produced by a ForgeAI Factory run."""

    run_id: str
    output_dir: Path
    ingestion: IngestionResult
    capability_map: DocumentCapabilityMap
    requirements: RequirementsSpec
    groundability: GroundabilityReport
    tool_selection: ToolSelectionReport
    agent_definition: AgentDefinition
    eval_suite: EvalSuite
    scorecards: list[IterationScorecard]
    optimization_history: OptimizationHistory
    tournament_result: Optional[PromptTournamentResult]
    report: FactoryReport
    report_md_path: Path
    agent_yaml_path: Path


def _compute_regression_delta(
    prev_sc: IterationScorecard,
    curr_sc: IterationScorecard,
) -> RegressionDelta:
    prev_pass = {r.case_id: r.passed for r in prev_sc.results}
    curr_pass = {r.case_id: r.passed for r in curr_sc.results}

    newly_fixed = [cid for cid, ok in curr_pass.items() if ok and not prev_pass.get(cid, False)]
    regressed = [cid for cid, ok in curr_pass.items() if not ok and prev_pass.get(cid, False)]
    still_failing = [cid for cid, ok in curr_pass.items() if not ok and not prev_pass.get(cid, False)]
    still_passing = [cid for cid, ok in curr_pass.items() if ok and prev_pass.get(cid, False)]

    return RegressionDelta(
        newly_fixed_ids=newly_fixed,
        still_failing_ids=still_failing,
        regressed_ids=regressed,
        still_passing_ids=still_passing,
        score_before=prev_sc.overall_score,
        score_after=curr_sc.overall_score,
        score_delta=round(curr_sc.overall_score - prev_sc.overall_score, 4),
        pass_rate_before=prev_sc.pass_rate,
        pass_rate_after=curr_sc.pass_rate,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(payload, "model_dump"):
        text = json.dumps(payload.model_dump(mode="json"), indent=2, ensure_ascii=False)
    else:
        text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")


class FactoryOrchestrator:
    """Executes ForgeAI's complete autonomous agent-building & optimization loop."""

    def __init__(
        self,
        settings: Optional[ForgeSettings] = None,
        primary_llm: Optional[BaseLLMClient] = None,
        judge_llm: Optional[BaseLLMClient] = None,
        observer: Optional[RunObserver] = None,
    ) -> None:
        self.settings = settings or ForgeSettings.from_env()
        self.budget = BudgetTracker(
            max_llm_calls=self.settings.max_llm_calls,
            max_tokens=self.settings.max_tokens,
            max_seconds=self.settings.max_seconds,
        )
        if primary_llm is not None and judge_llm is not None:
            self.primary_llm = primary_llm
            self.judge_llm = judge_llm
            self.primary_llm.budget = self.budget
            self.judge_llm.budget = self.budget
        elif primary_llm is not None:
            self.primary_llm = primary_llm
            self.judge_llm = primary_llm
            self.primary_llm.budget = self.budget
        else:
            self.primary_llm, self.judge_llm = create_factory_clients(
                self.settings, budget=self.budget
            )
        self.observer = observer or RunObserver()

        def _record_retry(info: dict[str, object]) -> None:
            self.observer.emit(
                "LLM_RETRY",
                (
                    f"Retry {info.get('attempt')}/{info.get('max_attempts')} for "
                    f"{info.get('provider')}:{info.get('model')} ({info.get('reason')}, "
                    f"wait={info.get('delay_seconds')}s): {info.get('error')}"
                ),
                stage="llm",
                details=dict(info),
            )

        if getattr(self.primary_llm, "on_retry", None) is None:
            self.primary_llm.on_retry = _record_retry
        if getattr(self.judge_llm, "on_retry", None) is None:
            self.judge_llm.on_retry = _record_retry

    def stage_intake_and_groundability(
        self,
        brief: str,
        document_dir: str | Path,
        output_dir: Optional[Path] = None,
        unattended: bool = True,
        provided_answers: Optional[dict[str, str]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        run_id: Optional[str] = None,
        progress_cb: Optional[Callable[[str, str], None]] = None,
    ) -> IntakeContext:
        """Stages 1–4: Ingest docs, build capability map, interview, check groundability."""
        def _notify(stage: str, msg: str) -> None:
            if progress_cb:
                progress_cb(stage, msg)

        rid = run_id or self.observer.run_id or generate_run_id()
        self.observer.run_id = rid
        out_dir = Path(output_dir or (self.settings.artifacts_root / "runs" / rid))
        self.observer.set_output_dir(out_dir)

        doc_path = Path(document_dir)
        self.observer.emit(
            "RUN_STARTED",
            f"Starting ForgeAI factory run for folder '{doc_path.name}'.",
            stage="intake",
            details={"llm": self.settings.primary_llm.redacted_dict()},
        )

        # 1. Ingestion
        _notify("INGESTION", f"Parsing documents in `{doc_path.name}`...")
        ingestion = ingest_directory(doc_path)
        self.observer.emit(
            "INGESTION_COMPLETE",
            f"Parsed {len(ingestion.documents)} document(s) ({ingestion.total_words} words); {len(ingestion.errors)} file error(s).",
            stage="ingestion",
            details={
                "files": [d.filename for d in ingestion.documents],
                "errors": [e.model_dump() for e in ingestion.errors],
                "injection_alerts": ingestion.injection_alerts,
            },
        )
        _write_json(out_dir / "ingestion_summary.json", ingestion)

        # 2. Document Capability Map
        _notify("CAPABILITY_MAP", f"Building Document Capability Map ({len(ingestion.documents)} doc(s))...")
        cap_map = build_document_capability_map(ingestion, llm=self.primary_llm)
        _write_json(out_dir / "document_capability_map.json", cap_map)
        self.observer.emit(
            "CAPABILITY_MAP_BUILT",
            f"Built Document Capability Map covering {cap_map.total_documents} document(s).",
            stage="ingestion",
            details={"topics": cap_map.corpus_topics[:8], "tabular_files": cap_map.tabular_files},
        )

        # 3. Intake Interviewer
        _notify("QUESTIONS", "Generating targeted clarifying questions (0–5)...")
        interviewer = IntakeInterviewer(llm=self.primary_llm)
        questions = interviewer.generate_questions(brief, cap_map, max_questions=5)
        qa_list = interviewer.collect_answers(
            questions=questions,
            unattended=unattended,
            provided_answers=provided_answers,
            input_fn=input_fn,
        )
        _write_json(out_dir / "intake_questions.json", {"questions": [q.model_dump() for q in questions], "answers": [a.model_dump() for a in qa_list]})

        _notify("REQUIREMENTS", "Synthesizing structured RequirementsSpec...")
        requirements = interviewer.synthesize_requirements(brief, cap_map, qa_list)
        self.observer.emit(
            "INTAKE_COMPLETE",
            f"Synthesized structured requirements for '{requirements.agent_name}' with {len(questions)} clarifying question(s).",
            stage="intake",
        )

        # 4. Groundability Guard
        _notify("GROUNDABILITY", "Checking requested capabilities against documents & tools...")
        guard = GroundabilityGuard(llm=self.primary_llm)
        groundability = guard.assess(brief, requirements, cap_map, ingestion.documents)
        refined_reqs = apply_groundability_refinements(requirements, groundability)
        _write_json(out_dir / "groundability_report.json", groundability)
        _write_json(out_dir / "requirements.json", refined_reqs)

        self.observer.emit(
            "GROUNDABILITY_CHECK",
            f"Groundability status: {groundability.overall_status} (score={groundability.overall_groundability_score}). "
            f"Flagged gaps: {len(groundability.flagged_gaps)}.",
            stage="groundability",
            details={"flagged_gaps": groundability.flagged_gaps, "can_proceed": groundability.can_proceed},
        )

        return IntakeContext(
            run_id=rid,
            output_dir=out_dir,
            brief=brief.strip(),
            document_dir=doc_path,
            ingestion=ingestion,
            capability_map=cap_map,
            questions=questions,
            requirements=refined_reqs,
            groundability=groundability,
        )

    def stage_build_optimize_and_package(
        self,
        ctx: IntakeContext,
        approved_requirements: Optional[RequirementsSpec] = None,
        progress_cb: Optional[Callable[[str, str], None]] = None,
    ) -> FactoryRunArtifacts:
        """Stages 5–10: Tools -> Agent Gen -> Evals -> Tournament -> Critic-Optimizer -> Report."""
        def _notify(stage: str, msg: str) -> None:
            if progress_cb:
                progress_cb(stage, msg)

        out_dir = ctx.output_dir
        reqs = approved_requirements or ctx.requirements
        _write_json(out_dir / "requirements.json", reqs)
        self.observer.emit(
            "HUMAN_CHECKPOINT",
            f"Requirements finalized (approved_by_human={reqs.approved_by_human}).",
            stage="requirements",
        )

        if not ctx.groundability.can_proceed:
            raise RuntimeError(
                ctx.groundability.blocking_reason
                or "Groundability Guard blocked generation due to insufficient source evidence."
            )

        # 5. Dynamic Tool Selection
        _notify("Designing Agent", "Selecting justified tools from registry...")
        tool_selection = select_tools_for_agent(
            requirements=reqs,
            capability_map=ctx.capability_map,
            llm=self.primary_llm,
        )
        _write_json(out_dir / "tool_selection.json", tool_selection)
        self.observer.emit(
            "TOOLS_SELECTED",
            f"Selected tools: {tool_selection.selected_tools} | Rejected: {tool_selection.rejected_tools}",
            stage="generator",
        )

        # 6. Agent Definition Generation
        generator = AgentGenerator(settings=self.settings, llm=self.primary_llm)
        agent_def = generator.generate(
            run_id=ctx.run_id,
            document_dir=ctx.document_dir,
            requirements=reqs,
            capability_map=ctx.capability_map,
            groundability=ctx.groundability,
            tool_selection=tool_selection,
        )
        agent_def.save_yaml(out_dir / "agent_definition_initial.yaml")
        self.observer.emit(
            "AGENT_GENERATED",
            f"Generated initial declarative AgentDefinition for '{agent_def.metadata.agent_name}'.",
            stage="generator",
        )

        # 7. Auto-Generate & Validate Evaluation Suite
        _notify("Generating Evals", "Auto-generating & validating >=20 test cases from documents...")
        eval_gen = EvalGenerator(llm=self.primary_llm)
        eval_suite = eval_gen.generate_suite(
            run_id=ctx.run_id,
            documents=ctx.ingestion.documents,
            capability_map=ctx.capability_map,
            groundability=ctx.groundability,
            agent_def=agent_def,
            target_count=self.settings.eval_count,
        )
        _write_json(out_dir / "eval_suite.json", eval_suite)
        self.observer.emit(
            "EVALS_GENERATED",
            f"Generated {len(eval_suite.cases)} validated eval cases (rejected {eval_suite.rejected_candidates_count}).",
            stage="evaluator",
            details={"categories": eval_suite.category_counts},
        )

        judge = HybridJudge(judge_llm=self.judge_llm)

        # 8. Optional Stretch Goal: Empirical Prompt Tournament (budget-reserved & fail-safe)
        tournament_result: Optional[PromptTournamentResult] = None
        if self.settings.enable_tournament:
            rem_secs = self.budget.max_seconds - self.budget.elapsed_seconds
            rem_calls = self.budget.max_llm_calls - self.budget.llm_calls
            min_reserve_secs = min(300.0, self.budget.max_seconds * 0.45)
            if rem_secs < min_reserve_secs or rem_calls < 60:
                msg = (
                    f"Skipped Prompt Tournament to preserve budget ({rem_secs:.0f}s, {rem_calls} calls left) "
                    "for core evaluation and optimization."
                )
                _notify("Prompt Tournament", msg)
                tournament_result = PromptTournamentResult(enabled=False, selection_rationale=msg)
                _write_json(out_dir / "prompt_tournament.json", tournament_result)
                self.observer.emit("EARLY_STOP_TRIGGERED", msg, stage="generator")
            else:
                _notify("Prompt Tournament", "Benchmarking 3 candidate system prompt strategies...")
                try:
                    agent_def, tournament_result = run_prompt_tournament(
                        base_definition=agent_def,
                        documents=ctx.ingestion.documents,
                        document_dir=ctx.document_dir,
                        eval_suite=eval_suite,
                        agent_llm=self.primary_llm,
                        judge=judge,
                        budget=self.budget,
                    )
                except (LLMAuthenticationError, LLMClientRequestError):
                    raise
                except (BudgetExhaustedError, LLMError) as exc:
                    msg = f"Prompt Tournament stopped gracefully ({exc}); retaining baseline prompt."
                    _notify("Prompt Tournament", msg)
                    tournament_result = PromptTournamentResult(
                        enabled=True,
                        winner_variant_id="variant_balanced",
                        selection_rationale=msg,
                    )
                    self.observer.emit("EARLY_STOP_TRIGGERED", msg, stage="generator")
                _write_json(out_dir / "prompt_tournament.json", tournament_result)
                self.observer.emit(
                    "PROMPT_TOURNAMENT_COMPLETE",
                    tournament_result.selection_rationale,
                    stage="generator",
                )

        # 9. Initial Full Evaluation (preserve completed cases if budget expires late in Iter 0)
        _notify("Testing", "Running initial full evaluation suite (Iteration 0)...")
        runner = AgentRunner(
            definition=agent_def,
            documents=ctx.ingestion.documents,
            document_dir=ctx.document_dir,
            llm=self.primary_llm,
        )
        scorecards: list[IterationScorecard] = []
        partial_iter0: list[CaseEvaluationResult] = []
        skip_opt_reason: Optional[str] = None
        try:
            sc0 = judge.evaluate_suite(
                runner=runner,
                suite=eval_suite,
                iteration=0,
                partial_results_out=partial_iter0,
            )
        except (BudgetExhaustedError, LLMRateLimitError) as exc:
            if len(partial_iter0) < min(5, len(eval_suite.cases)):
                raise
            sc0 = build_scorecard_from_results(partial_iter0, iteration=0)
            skip_opt_reason = (
                f"Stopped early during Iteration 0 after completing {len(partial_iter0)}/{len(eval_suite.cases)} "
                f"cases ({exc}); packaged completed results honestly."
            )
            _notify("Testing", skip_opt_reason)
            self.observer.emit("EARLY_STOP_TRIGGERED", skip_opt_reason, stage="evaluation")

        scorecards.append(sc0)
        _write_json(out_dir / "eval_results_iter_0.json", sc0)
        self.observer.emit(
            "EVAL_RUN_COMPLETE",
            f"Iteration 0 complete: score={sc0.overall_score:.3f}, pass_rate={sc0.pass_rate:.1%} ({sc0.passed_cases}/{sc0.total_cases}).",
            stage="evaluation",
        )

        # 10. Critic–Optimizer Loop (Max 3 iterations)
        cases_by_id = {c.id: c for c in eval_suite.cases}
        opt_records: list[IterationRecord] = []
        best_def = agent_def.model_copy(deep=True)
        best_scorecard = sc0
        stop_reason = skip_opt_reason or "Completed optimization budget."
        current_sc = sc0

        if not skip_opt_reason:
            for it in range(1, self.settings.max_iterations + 1):
                ok_budget, budget_msg = self.budget.check_available()
                if not ok_budget:
                    stop_reason = f"Early stop: {budget_msg}"
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                if current_sc.pass_rate >= 1.0 or (
                    current_sc.overall_score >= self.settings.target_score and current_sc.pass_rate >= 0.88
                ):
                    stop_reason = (
                        f"Target quality reached (score={current_sc.overall_score:.3f} >= {self.settings.target_score}, "
                        f"pass_rate={current_sc.pass_rate:.1%})."
                    )
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                _notify("Diagnosing", f"Iteration {it}: Classifying failures and diagnosing root causes...")
                try:
                    diagnoses, counts = diagnose_scorecard(current_sc, cases_by_id, llm=self.primary_llm)
                except (LLMAuthenticationError, LLMClientRequestError):
                    raise
                except (BudgetExhaustedError, LLMRateLimitError) as exc:
                    stop_reason = f"Early stop before Iteration {it} diagnosis: {exc}"
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break
                self.observer.emit(
                    "FAILURES_CLASSIFIED",
                    f"Iteration {it} diagnosed {len(diagnoses)} failure(s): {counts}",
                    stage="critic",
                    details={"counts": counts},
                )

                results_by_id = {r.case_id: r for r in current_sc.results}
                _notify("Optimizing", f"Iteration {it}: Applying targeted patches...")
                patched_def, patches = apply_targeted_patches(
                    definition=agent_def,
                    diagnoses=diagnoses,
                    results_by_id=results_by_id,
                    cases_by_id=cases_by_id,
                    iteration=it,
                )

                if not patches:
                    stop_reason = f"Iteration {it}: No actionable targeted patches available (remaining cases may be EVAL_DEFECT or edge limits)."
                    opt_records.append(
                        IterationRecord(
                            iteration=it,
                            diagnoses=diagnoses,
                            failure_counts=counts,
                            patches_applied=[],
                            score_before=current_sc.overall_score,
                            stopped_reason=stop_reason,
                        )
                    )
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                for p in patches:
                    self.observer.emit(
                        "PATCH_APPLIED",
                        f"[{p.patch_id}] Patched `{p.component_changed}` for {p.failure_categories}: {p.reason}",
                        stage="optimizer",
                        details={"failure_ids": p.failure_ids},
                    )

                patched_def.save_yaml(out_dir / f"agent_definition_iter_{it}.yaml")
                runner.update_definition(patched_def)

                _notify("Testing", f"Iteration {it}: Re-running FULL evaluation suite for regression safety...")
                try:
                    next_sc = judge.evaluate_suite(runner=runner, suite=eval_suite, iteration=it)
                except (BudgetExhaustedError, LLMRateLimitError) as exc:
                    stop_reason = f"Early stop during Iteration {it} evaluation: {exc}"
                    opt_records.append(
                        IterationRecord(
                            iteration=it,
                            diagnoses=diagnoses,
                            failure_counts=counts,
                            patches_applied=patches,
                            score_before=current_sc.overall_score,
                            stopped_reason=stop_reason,
                        )
                    )
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                reg_delta = _compute_regression_delta(current_sc, next_sc)
                scorecards.append(next_sc)
                _write_json(out_dir / f"eval_results_iter_{it}.json", next_sc)
                self.observer.emit(
                    "EVAL_RUN_COMPLETE",
                    f"Iteration {it} complete: score={next_sc.overall_score:.3f} (delta={reg_delta.score_delta:+.3f}), "
                    f"fixed={len(reg_delta.newly_fixed_ids)}, regressed={len(reg_delta.regressed_ids)}.",
                    stage="evaluation",
                    details=reg_delta.model_dump(),
                )

                rec = IterationRecord(
                    iteration=it,
                    diagnoses=diagnoses,
                    failure_counts=counts,
                    patches_applied=patches,
                    score_before=current_sc.overall_score,
                    score_after=next_sc.overall_score,
                    regression_delta=reg_delta,
                )

                # Keep best checkpoint; stop if no meaningful improvement or regression occurred
                if next_sc.overall_score > best_scorecard.overall_score:
                    best_scorecard = next_sc
                    best_def = patched_def.model_copy(deep=True)
                elif next_sc.overall_score < current_sc.overall_score - 0.02:
                    rec.stopped_reason = (
                        f"Patch in iteration {it} caused net score regression ({reg_delta.score_delta:+.3f}); "
                        "rolled back final artifact to previous higher-scoring definition."
                    )
                    opt_records.append(rec)
                    stop_reason = rec.stopped_reason
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                agent_def = patched_def
                current_sc = next_sc

                if abs(reg_delta.score_delta) < self.settings.min_improvement_delta and it < self.settings.max_iterations:
                    rec.stopped_reason = (
                        f"Improvement ({reg_delta.score_delta:+.3f}) below min delta ({self.settings.min_improvement_delta}); stopping early."
                    )
                    opt_records.append(rec)
                    stop_reason = rec.stopped_reason
                    self.observer.emit("EARLY_STOP_TRIGGERED", stop_reason, stage="optimizer")
                    break

                opt_records.append(rec)
            else:
                stop_reason = f"Completed maximum {self.settings.max_iterations} optimization iterations."

        opt_history = OptimizationHistory(
            max_iterations=self.settings.max_iterations,
            iterations_executed=len(opt_records),
            stop_reason=stop_reason,
            initial_score=sc0.overall_score,
            final_score=best_scorecard.overall_score,
            records=opt_records,
        )
        _write_json(out_dir / "iteration_logs.json", opt_history)
        _write_json(
            out_dir / "scorecards.json",
            [
                {
                    "iteration": sc.iteration,
                    "overall_score": sc.overall_score,
                    "pass_rate": sc.pass_rate,
                    "passed_cases": sc.passed_cases,
                    "total_cases": sc.total_cases,
                    "groundedness": sc.groundedness,
                    "correctness": sc.correctness,
                    "refusal_accuracy": sc.refusal_accuracy,
                    "citation_validity": sc.citation_validity,
                    "output_contract_rate": sc.output_contract_rate,
                    "tool_compliance_rate": sc.tool_compliance_rate,
                    "avg_latency_ms": sc.avg_latency_ms,
                }
                for sc in scorecards
            ],
        )

        # Finalize AgentDefinition metadata & persist final YAML
        _notify("Packaging", "Saving final AgentDefinition and generating honest Quality Report...")
        best_def.evaluation_metadata.eval_cases_count = len(eval_suite.cases)
        best_def.evaluation_metadata.iterations_completed = opt_history.iterations_executed
        best_def.evaluation_metadata.initial_score = sc0.overall_score
        best_def.evaluation_metadata.final_score = best_scorecard.overall_score
        best_def.evaluation_metadata.remaining_known_failures = [
            f"{r.case_id}: {r.question[:80]}" for r in best_scorecard.results if not r.passed
        ]
        agent_yaml_path = best_def.save_yaml(out_dir / "agent_definition.yaml")

        budget_stats = self.budget.to_stats()
        report = build_factory_report(
            run_id=ctx.run_id,
            requirements=reqs,
            capability_map=ctx.capability_map,
            groundability=ctx.groundability,
            agent_def=best_def,
            tool_selection=tool_selection,
            eval_suite=eval_suite,
            scorecards=scorecards,
            opt_history=opt_history,
            budget_stats=budget_stats,
            tournament=tournament_result,
        )
        report_md_path, _ = save_report(report, out_dir)
        self.observer.emit(
            "FACTORY_COMPLETE",
            f"ForgeAI run finished. Final score={best_scorecard.overall_score:.3f} ({best_scorecard.passed_cases}/{best_scorecard.total_cases} passed).",
            stage="packaging",
            details={"agent_yaml": str(agent_yaml_path), "report_md": str(report_md_path)},
        )

        return FactoryRunArtifacts(
            run_id=ctx.run_id,
            output_dir=out_dir,
            ingestion=ctx.ingestion,
            capability_map=ctx.capability_map,
            requirements=reqs,
            groundability=ctx.groundability,
            tool_selection=tool_selection,
            agent_definition=best_def,
            eval_suite=eval_suite,
            scorecards=scorecards,
            optimization_history=opt_history,
            tournament_result=tournament_result,
            report=report,
            report_md_path=report_md_path,
            agent_yaml_path=agent_yaml_path,
        )

    def run_end_to_end(
        self,
        brief: str,
        document_dir: str | Path,
        output_dir: Optional[Path] = None,
        unattended: bool = True,
        provided_answers: Optional[dict[str, str]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        run_id: Optional[str] = None,
        progress_cb: Optional[Callable[[str, str], None]] = None,
    ) -> FactoryRunArtifacts:
        """Convenience single-call end-to-end Factory pipeline."""
        ctx = self.stage_intake_and_groundability(
            brief=brief,
            document_dir=document_dir,
            output_dir=output_dir,
            unattended=unattended,
            provided_answers=provided_answers,
            input_fn=input_fn,
            run_id=run_id,
            progress_cb=progress_cb,
        )
        checked_reqs = run_cli_checkpoint(
            requirements=ctx.requirements,
            groundability=ctx.groundability,
            unattended=unattended,
            input_fn=input_fn,
        )
        return self.stage_build_optimize_and_package(
            ctx=ctx,
            approved_requirements=checked_reqs,
            progress_cb=progress_cb,
        )
