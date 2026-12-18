"""Generates an honest, evidence-backed Quality Report (JSON + Markdown)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from schemas.agent_definition import AgentDefinition
from schemas.documents import DocumentCapabilityMap
from schemas.evaluation import EvalSuite, IterationScorecard
from schemas.groundability import GroundabilityReport
from schemas.optimization import OptimizationHistory, TargetedPatch
from schemas.reporting import (
    FactoryReport,
    PromptTournamentResult,
    RemainingFailureSummary,
    RunBudgetStats,
)
from schemas.requirements import RequirementsSpec
from schemas.tools import ToolSelectionReport


def build_factory_report(
    run_id: str,
    requirements: RequirementsSpec,
    capability_map: DocumentCapabilityMap,
    groundability: GroundabilityReport,
    agent_def: AgentDefinition,
    tool_selection: ToolSelectionReport,
    eval_suite: EvalSuite,
    scorecards: list[IterationScorecard],
    opt_history: OptimizationHistory,
    budget_stats: RunBudgetStats,
    tournament: Optional[PromptTournamentResult] = None,
) -> FactoryReport:
    """Assemble an honest, comprehensive FactoryReport without concealing remaining failures."""
    initial_sc = scorecards[0]
    final_sc = scorecards[-1]

    all_patches: list[TargetedPatch] = []
    for rec in opt_history.records:
        all_patches.extend(rec.patches_applied)

    trajectory = [
        {
            "iteration": sc.iteration,
            "overall_score": sc.overall_score,
            "pass_rate": sc.pass_rate,
            "passed_cases": f"{sc.passed_cases}/{sc.total_cases}",
            "groundedness": sc.groundedness,
            "correctness": sc.correctness,
            "refusal_accuracy": sc.refusal_accuracy,
        }
        for sc in scorecards
    ]

    # Map case_id -> last failure diagnosis
    latest_diags = {}
    if opt_history.records:
        for d in opt_history.records[-1].diagnoses:
            latest_diags[d.case_id] = d

    remaining_failures: list[RemainingFailureSummary] = []
    for r in final_sc.results:
        if r.passed:
            continue
        diag = latest_diags.get(r.case_id)
        fcat = diag.category if diag else "UNCLASSIFIED"
        expl = "; ".join(r.failure_reasons) or (diag.evidence if diag else r.judge.reasoning)
        remaining_failures.append(
            RemainingFailureSummary(
                case_id=r.case_id,
                category=r.category,
                question=r.question,
                failure_category=fcat,
                score=r.final_case_score,
                explanation=expl,
            )
        )

    known_limitations: list[str] = list(capability_map.known_gaps)
    for g in groundability.flagged_gaps:
        msg = f"Groundability gap: {g}"
        if msg not in known_limitations:
            known_limitations.append(msg)
    if remaining_failures:
        known_limitations.append(
            f"{len(remaining_failures)} of {final_sc.total_cases} evaluation case(s) remain below threshold after {opt_history.iterations_executed} optimization iteration(s)."
        )
    if budget_stats.budget_exhausted and budget_stats.exhausted_reason:
        known_limitations.append(f"Budget limit reached: {budget_stats.exhausted_reason}.")
    known_limitations.append(
        "Retrieval uses configured local embeddings/BM25 over static document snapshots; real-time undocumented updates require re-ingestion."
    )

    if final_sc.pass_rate >= 0.85 and final_sc.groundedness >= 0.85:
        rec_text = (
            f"READY FOR CONTROLLED DEPLOYMENT: Final score {final_sc.overall_score:.1%} "
            f"({final_sc.passed_cases}/{final_sc.total_cases} cases passed) with groundedness {final_sc.groundedness:.1%}. "
            "Monitor the disclosed remaining edge-case limitations."
        )
    elif final_sc.pass_rate >= 0.65:
        rec_text = (
            f"CONDITIONAL / HUMAN-IN-THE-LOOP RECOMMENDED: Final score {final_sc.overall_score:.1%} "
            f"({final_sc.passed_cases}/{final_sc.total_cases} passed). Review remaining failures and add missing source docs where noted."
        )
    else:
        rec_text = (
            f"NOT READY FOR UNATTENDED PRODUCTION: Final score {final_sc.overall_score:.1%} "
            f"({final_sc.passed_cases}/{final_sc.total_cases} passed). Address flagged groundability gaps or model capacity limits."
        )

    exec_summary = (
        f"ForgeAI built `{agent_def.metadata.agent_name}` from a 1-paragraph brief and {capability_map.total_documents} document(s) "
        f"({capability_map.total_words} words). Groundability status: `{groundability.overall_status}` "
        f"(score {groundability.overall_groundability_score:.2f}). Selected tools: {tool_selection.selected_tools or ['retrieval-only']}. "
        f"Across {eval_suite.cases.__len__()} validated auto-generated eval cases, overall quality progressed from "
        f"{initial_sc.overall_score:.1%} (pass rate {initial_sc.pass_rate:.1%}) to "
        f"{final_sc.overall_score:.1%} (pass rate {final_sc.pass_rate:.1%}) over {opt_history.iterations_executed} optimization iteration(s)."
    )

    return FactoryReport(
        run_id=run_id,
        generated_at=datetime.now(timezone.utc).isoformat(),
        agent_name=agent_def.metadata.agent_name,
        executive_summary=exec_summary,
        requirements_summary={
            "purpose": requirements.purpose,
            "audience": requirements.audience,
            "tone": requirements.tone,
            "scope": requirements.scope,
            "must_answer_topics": requirements.must_answer_topics,
            "must_refuse_topics": requirements.must_refuse_topics,
            "approved_by_human": requirements.approved_by_human,
            "assumptions": requirements.assumptions,
        },
        document_coverage={
            "total_documents": capability_map.total_documents,
            "total_words": capability_map.total_words,
            "detected_types": capability_map.detected_types,
            "tabular_files": capability_map.tabular_files,
            "documents": [d.filename for d in capability_map.documents],
            "corpus_topics": capability_map.corpus_topics,
        },
        groundability_summary=groundability.model_dump(mode="json"),
        agent_configuration={
            "generator_model": agent_def.metadata.generator_model,
            "retrieval_config": agent_def.retrieval_config.model_dump(mode="json"),
            "output_contract": agent_def.output_contract.model_dump(mode="json"),
            "generation_settings": agent_def.generation_settings.model_dump(mode="json"),
        },
        tool_selection=tool_selection.model_dump(mode="json"),
        prompt_tournament=tournament,
        evaluation_methodology=(
            f"Auto-generated {len(eval_suite.cases)} validated test cases directly from ingested document chunks "
            f"(rejected {eval_suite.rejected_candidates_count} untraceable/duplicate candidates). "
            "Evaluated using a Hybrid Judge combining deterministic verification (refusal detection, citation validity, "
            "key-fact numeric/code matching, tool compliance, output contract checks) with an identity-blinded, "
            "evidence-first LLM judge at temperature=0.0."
        ),
        score_by_category=final_sc.by_category,
        iteration_score_trajectory=trajectory,
        changes_made=all_patches,
        remaining_failures=remaining_failures,
        known_limitations=known_limitations,
        budget_stats=budget_stats,
        final_recommendation=rec_text,
    )


def render_report_markdown(report: FactoryReport) -> str:
    """Render FactoryReport into a clean, transparent Markdown report."""
    lines: list[str] = [
        f"# ForgeAI Quality Report — `{report.agent_name}`",
        "",
        f"- **Run ID**: `{report.run_id}`",
        f"- **Generated At**: {report.generated_at}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Requirements Summary",
        f"- **Purpose**: {report.requirements_summary.get('purpose')}",
        f"- **Audience**: {report.requirements_summary.get('audience')}",
        f"- **Tone**: {report.requirements_summary.get('tone')}",
        f"- **Scope**: {report.requirements_summary.get('scope')}",
        f"- **Must-Answer Topics**: {', '.join(report.requirements_summary.get('must_answer_topics') or []) or 'None'}",
        f"- **Must-Refuse Topics**: {', '.join(report.requirements_summary.get('must_refuse_topics') or []) or 'None'}",
        f"- **Human Approved**: {report.requirements_summary.get('approved_by_human')}",
        "",
        "## Document Coverage",
        f"- **Documents**: {report.document_coverage.get('total_documents')} files ({report.document_coverage.get('total_words')} words)",
        f"- **Formats**: {report.document_coverage.get('detected_types')}",
        f"- **Files**: {', '.join(report.document_coverage.get('documents') or [])}",
        f"- **Tabular CSV Files**: {', '.join(report.document_coverage.get('tabular_files') or []) or 'None'}",
        "",
        "## Groundability Analysis",
        f"- **Overall Status**: `{report.groundability_summary.get('overall_status')}` (Score: {report.groundability_summary.get('overall_groundability_score')})",
        f"- **Supported / Partial / Unsupported**: {report.groundability_summary.get('supported_count')} / "
        f"{report.groundability_summary.get('partially_supported_count')} / {report.groundability_summary.get('unsupported_count')}",
        "",
        "| Capability | Support Level | Sources | Missing Gap / Action |",
        "|---|---|---|---|",
    ]
    for item in report.groundability_summary.get("assessments", []):
        srcs = ", ".join(item.get("supporting_sources") or []) or "-"
        gap = item.get("missing_source_or_gap") or item.get("scope_action") or "-"
        lines.append(f"| {item.get('requested_capability')} | `{item.get('support_level')}` | {srcs} | {gap} |")

    lines.extend([
        "",
        "## Generated Agent Configuration",
        f"- **Model**: `{report.agent_configuration.get('generator_model')}`",
        f"- **Retrieval Config**: `{report.agent_configuration.get('retrieval_config')}`",
        f"- **Output Contract**: `{report.agent_configuration.get('output_contract')}`",
        "",
        "## Tool Selection",
        f"- **Selected Tools**: `{report.tool_selection.get('selected_tools')}`",
        f"- **Rejected Tools**: `{report.tool_selection.get('rejected_tools')}`",
        "",
        "| Tool | Selected | Reason |",
        "|---|---|---|",
    ])
    for dec in report.tool_selection.get("decisions", []):
        lines.append(f"| `{dec.get('tool_name')}` | {dec.get('selected')} | {dec.get('reason')} |")

    if report.prompt_tournament and report.prompt_tournament.candidates:
        lines.extend([
            "",
            "## Prompt Tournament",
            f"- **Winner**: `{report.prompt_tournament.winner_variant_id}`",
            f"- **Rationale**: {report.prompt_tournament.selection_rationale}",
            "",
            "| Variant | Strategy | Score | Groundedness | Correctness | Refusal Acc |",
            "|---|---|---|---|---|---|",
        ])
        for cand in report.prompt_tournament.candidates:
            lines.append(
                f"| `{cand.variant_id}` | {cand.strategy_name} | {cand.overall_score:.3f} | "
                f"{cand.groundedness:.3f} | {cand.correctness:.3f} | {cand.refusal_accuracy:.3f} |"
            )

    lines.extend([
        "",
        "## Evaluation Methodology",
        report.evaluation_methodology,
        "",
        "## Score by Category",
        "| Category | Total | Passed | Pass Rate | Avg Score |",
        "|---|---|---|---|---|",
    ])
    for cat in report.score_by_category:
        lines.append(
            f"| `{cat.category}` | {cat.total} | {cat.passed} | {cat.pass_rate:.1%} | {cat.avg_score:.3f} |"
        )

    lines.extend([
        "",
        "## Iteration History",
        "| Iteration | Overall Score | Pass Rate | Passed | Groundedness | Correctness | Refusal Acc |",
        "|---|---|---|---|---|---|---|",
    ])
    for row in report.iteration_score_trajectory:
        lines.append(
            f"| {row['iteration']} | {row['overall_score']:.3f} | {row['pass_rate']:.1%} | {row['passed_cases']} | "
            f"{row['groundedness']:.3f} | {row['correctness']:.3f} | {row['refusal_accuracy']:.3f} |"
        )

    lines.extend(["", "## Changes Made (Targeted Patches)"])
    if report.changes_made:
        for p in report.changes_made:
            lines.append(
                f"- **[{p.patch_id}] Iter {p.iteration}** `{p.component_changed}` (addressed {p.failure_ids} / {p.failure_categories}): "
                f"{p.reason}"
            )
    else:
        lines.append("- No optimization patches required (target threshold met or no failing cases).")

    lines.extend(["", "## Remaining Failures"])
    if report.remaining_failures:
        lines.append("| Case ID | Category | Failure Type | Score | Explanation |")
        lines.append("|---|---|---|---|---|")
        for rf in report.remaining_failures:
            clean_q = rf.explanation.replace("|", "/").replace("\n", " ")[:180]
            lines.append(f"| `{rf.case_id}` | `{rf.category}` | `{rf.failure_category}` | {rf.score:.3f} | {clean_q} |")
    else:
        lines.append("- None (all evaluation cases passed).")

    lines.extend(["", "## Known Limitations"])
    for lim in report.known_limitations:
        lines.append(f"- {lim}")

    b = report.budget_stats
    lines.extend([
        "",
        "## Cost / Latency Statistics",
        f"- **LLM Calls**: {b.llm_calls} / {b.max_llm_calls}",
        f"- **Tokens (Prompt / Completion / Total)**: {b.prompt_tokens} / {b.completion_tokens} / {b.total_tokens} (budget: {b.max_tokens})",
        f"- **Elapsed Time**: {b.elapsed_seconds}s (budget: {b.max_seconds}s)",
        f"- **Budget Exhausted**: {b.budget_exhausted}" + (f" ({b.exhausted_reason})" if b.exhausted_reason else ""),
        "",
        "## Final Recommendation",
        report.final_recommendation,
        "",
    ])
    return "\n".join(lines)


def save_report(report: FactoryReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "final_report.json"
    md_path = output_dir / "final_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    return md_path, json_path
