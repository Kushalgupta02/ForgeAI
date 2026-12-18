"""Run both end-to-end demonstrations (HR Policy + Marine Procurement) and Baseline Comparison."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from rich.console import Console

from app.config import ForgeSettings
from app.factory.orchestrator import FactoryOrchestrator
from app.factory.regression import run_regression_check
from scripts.compare_baseline import run_baseline_comparison


def main() -> int:
    console = Console()
    root = Path(__file__).resolve().parent.parent
    settings = ForgeSettings.from_env()

    demos = [
        (
            "demo_hr",
            root / "demos" / "demo_hr" / "brief.txt",
            root / "demos" / "demo_hr" / "docs",
            root / "artifacts" / "demo_hr",
        ),
        (
            "demo_procurement",
            root / "demos" / "demo_procurement" / "brief.txt",
            root / "demos" / "demo_procurement" / "docs",
            root / "artifacts" / "demo_procurement",
        ),
    ]

    for run_id, brief_file, docs_dir, out_dir in demos:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        brief = brief_file.read_text(encoding="utf-8").strip()
        console.rule(f"Running {run_id}")
        orch = FactoryOrchestrator(settings=settings)
        artifacts = orch.run_end_to_end(
            brief=brief,
            document_dir=docs_dir,
            output_dir=out_dir,
            unattended=True,
            run_id=run_id,
            progress_cb=lambda stage, msg: console.print(f"[{run_id}][{stage}] {msg}"),
        )
        sc = artifacts.scorecards[-1]
        console.print(
            f"[bold green]{run_id} complete:[/bold green] "
            f"score={sc.overall_score:.3f} ({sc.passed_cases}/{sc.total_cases}), "
            f"tools={artifacts.tool_selection.selected_tools}"
        )

    console.rule("Running Factory vs Human Baseline Comparison")
    comp_md = run_baseline_comparison(
        factory_artifacts_dir=root / "artifacts" / "demo_hr",
        human_yaml_path=root / "demos" / "human_baseline" / "hr_manual_agent.yaml",
        document_dir=root / "demos" / "demo_hr" / "docs",
        output_dir=root / "artifacts" / "baseline_comparison",
        settings=settings,
    )
    console.print(f"Baseline comparison saved to {comp_md}")

    # Also demonstrate Regression Mode using a clean v2 HR policy update
    reg_docs = root / "demos" / "demo_hr" / "docs_v2"
    reg_docs.mkdir(parents=True, exist_ok=True)
    for src in (root / "demos" / "demo_hr" / "docs").glob("*"):
        shutil.copy2(src, reg_docs / src.name)
    # Add an updated policy addendum changing meal per diem & carryover cap to observe real regression diff
    (reg_docs / "04_Policy_2027_Addendum.md").write_text(
        "# 2027 Policy Update Addendum\n"
        "Effective immediately, domestic travel meal per diem increases from 65 USD to 80 USD per day, "
        "and unused annual leave carryover increases from 5 days to 8 days.\n",
        encoding="utf-8",
    )
    reg_out = root / "artifacts" / "regression_demo"
    reg_report = run_regression_check(
        baseline_artifacts_dir=root / "artifacts" / "demo_hr",
        updated_document_dir=reg_docs,
        output_dir=reg_out,
        settings=settings,
    )
    console.print(
        f"[bold cyan]Regression Mode complete:[/bold cyan] "
        f"{reg_report.still_passing} still passing, {reg_report.new_failures} new failures, "
        f"{reg_report.fixed_cases} fixed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
