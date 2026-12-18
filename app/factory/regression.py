"""Regression Mode: re-evaluates an existing eval suite against updated source documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.config import ForgeSettings
from app.ingestion.parsers import ingest_directory
from app.judge.hybrid_judge import HybridJudge
from app.llm.budget import BudgetTracker
from app.llm.client import BaseLLMClient, create_factory_clients
from app.runner.agent_runner import AgentRunner
from schemas.agent_definition import AgentDefinition
from schemas.evaluation import EvalSuite, IterationScorecard
from schemas.reporting import RegressionCaseDiff, RegressionDiffReport


def run_regression_check(
    baseline_artifacts_dir: str | Path,
    updated_document_dir: str | Path,
    output_dir: Optional[str | Path] = None,
    settings: Optional[ForgeSettings] = None,
    primary_llm: Optional[BaseLLMClient] = None,
    judge_llm: Optional[BaseLLMClient] = None,
) -> RegressionDiffReport:
    """Re-run a baseline agent + eval_suite on updated documents to detect behavioral shifts."""
    base_dir = Path(baseline_artifacts_dir)
    upd_dir = Path(updated_document_dir)
    cfg = settings or ForgeSettings.from_env()
    budget = BudgetTracker(
        max_llm_calls=cfg.max_llm_calls,
        max_tokens=cfg.max_tokens,
        max_seconds=cfg.max_seconds,
    )
    if primary_llm is None or judge_llm is None:
        p_llm, j_llm = create_factory_clients(cfg, budget=budget)
        primary_llm = primary_llm or p_llm
        judge_llm = judge_llm or j_llm
    primary_llm.budget = budget
    judge_llm.budget = budget

    agent_def = AgentDefinition.from_yaml(base_dir / "agent_definition.yaml")
    eval_suite = EvalSuite.model_validate_json(
        (base_dir / "eval_suite.json").read_text(encoding="utf-8")
    )

    # Load latest baseline scorecard
    iter_files = sorted(base_dir.glob("eval_results_iter_*.json"))
    if not iter_files:
        raise FileNotFoundError(f"No baseline eval_results_iter_*.json found in {base_dir}")
    old_sc = IterationScorecard.model_validate_json(iter_files[-1].read_text(encoding="utf-8"))

    # Update agent definition copy to point to updated documents and rebuild index
    updated_def = agent_def.model_copy(deep=True)
    updated_ing = ingest_directory(upd_dir)
    updated_def.metadata.document_dir = str(upd_dir)
    updated_def.metadata.source_documents = [d.filename for d in updated_ing.documents]

    runner = AgentRunner(
        definition=updated_def,
        documents=updated_ing.documents,
        document_dir=upd_dir,
        llm=primary_llm,
    )
    judge = HybridJudge(judge_llm=judge_llm)
    new_sc = judge.evaluate_suite(runner=runner, suite=eval_suite, iteration=0)

    old_map = {r.case_id: r for r in old_sc.results}
    new_map = {r.case_id: r for r in new_sc.results}

    still_passing = 0
    new_failures = 0
    fixed_cases = 0
    still_failing = 0
    diffs: list[RegressionCaseDiff] = []
    changed_facts: list[str] = []

    for case in eval_suite.cases:
        o = old_map.get(case.id)
        n = new_map.get(case.id)
        if o is None or n is None:
            continue
        if o.passed and n.passed:
            status = "still_passing"
            still_passing += 1
        elif o.passed and not n.passed:
            status = "new_failure"
            new_failures += 1
            changed_facts.append(
                f"{case.id} regressed ({o.final_case_score:.2f} -> {n.final_case_score:.2f}): {'; '.join(n.failure_reasons)}"
            )
        elif not o.passed and n.passed:
            status = "fixed"
            fixed_cases += 1
            changed_facts.append(
                f"{case.id} fixed ({o.final_case_score:.2f} -> {n.final_case_score:.2f})."
            )
        else:
            status = "still_failing"
            still_failing += 1

        diffs.append(
            RegressionCaseDiff(
                case_id=case.id,
                question=case.question,
                status=status,
                old_score=o.final_case_score,
                new_score=n.final_case_score,
                old_passed=o.passed,
                new_passed=n.passed,
                notes="; ".join(n.failure_reasons) if not n.passed else "Passed against updated documents.",
            )
        )

    report = RegressionDiffReport(
        baseline_run_id=agent_def.metadata.run_id,
        updated_run_id=f"{agent_def.metadata.run_id}_reg_check",
        total_cases=len(diffs),
        still_passing=still_passing,
        new_failures=new_failures,
        fixed_cases=fixed_cases,
        still_failing=still_failing,
        old_overall_score=old_sc.overall_score,
        new_overall_score=new_sc.overall_score,
        changed_facts_summary=changed_facts,
        case_diffs=diffs,
    )

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "regression_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        md_lines = [
            "# ForgeAI Regression Mode Report",
            f"- **Baseline Run**: `{report.baseline_run_id}` (Score: {report.old_overall_score:.3f})",
            f"- **Updated Corpus**: `{upd_dir}` (Score: {report.new_overall_score:.3f})",
            f"- **Still Passing**: {still_passing} | **New Failures (Regressions)**: {new_failures} | "
            f"**Fixed**: {fixed_cases} | **Still Failing**: {still_failing}",
            "",
            "## Behavioral Shifts / Changed Facts",
        ] + [f"- {c}" for c in (changed_facts or ["No pass/fail transitions observed."])]
        (out / "regression_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report
