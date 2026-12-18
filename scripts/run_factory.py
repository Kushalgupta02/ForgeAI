"""CLI entrypoint to run ForgeAI unattended or interactively on any brief and document folder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from app.config import ForgeSettings
from app.factory.orchestrator import FactoryOrchestrator
from app.factory.regression import run_regression_check


def main() -> int:
    parser = argparse.ArgumentParser(description="ForgeAI — The Agent That Builds Agents")
    sub = parser.add_subparsers(dest="command", required=True)

    build_p = sub.add_parser("build", help="Run the full ForgeAI agent factory on a brief + docs folder")
    build_p.add_argument("--brief", required=True, help="One-paragraph natural-language brief (or path to .txt file)")
    build_p.add_argument("--docs", required=True, help="Path to folder containing supporting documents")
    build_p.add_argument("--out", default=None, help="Output directory for generated artifacts")
    build_p.add_argument("--run-id", default=None, help="Optional custom run_id")
    build_p.add_argument("--unattended", action="store_true", help="Run fully unattended with default assumptions")
    build_p.add_argument("--no-tournament", action="store_true", help="Disable Prompt Tournament to save model calls")

    reg_p = sub.add_parser("regression", help="Run Regression Mode against an updated document folder")
    reg_p.add_argument("--baseline", required=True, help="Path to baseline artifacts directory")
    reg_p.add_argument("--updated-docs", required=True, help="Path to updated documents folder")
    reg_p.add_argument("--out", default=None, help="Optional output folder for regression report")

    args = parser.parse_args()
    console = Console()
    settings = ForgeSettings.from_env()

    if args.command == "regression":
        report = run_regression_check(
            baseline_artifacts_dir=args.baseline,
            updated_document_dir=args.updated_docs,
            output_dir=args.out,
            settings=settings,
        )
        console.print(
            Panel.fit(
                f"Baseline Score: {report.old_overall_score:.3f} -> Updated Score: {report.new_overall_score:.3f}\n"
                f"Still Passing: {report.still_passing} | Regressions: {report.new_failures} | "
                f"Fixed: {report.fixed_cases} | Still Failing: {report.still_failing}",
                title="ForgeAI Regression Report",
            )
        )
        return 0

    brief_raw = args.brief
    brief_path = Path(brief_raw)
    if brief_path.exists() and brief_path.is_file():
        brief_text = brief_path.read_text(encoding="utf-8").strip()
    else:
        brief_text = brief_raw.strip()

    if args.no_tournament:
        settings.enable_tournament = False

    orch = FactoryOrchestrator(settings=settings)
    console.print(f"[bold cyan]Starting ForgeAI Factory[/bold cyan] | docs={args.docs} | unattended={args.unattended}")

    artifacts = orch.run_end_to_end(
        brief=brief_text,
        document_dir=args.docs,
        output_dir=Path(args.out) if args.out else None,
        unattended=args.unattended,
        run_id=args.run_id,
        progress_cb=lambda stage, msg: console.print(f"[green][{stage}][/green] {msg}"),
    )

    final_sc = artifacts.scorecards[-1]
    console.print(
        Panel.fit(
            f"[bold]Agent:[/bold] {artifacts.agent_definition.metadata.agent_name}\n"
            f"[bold]Groundability:[/bold] {artifacts.groundability.overall_status} "
            f"({artifacts.groundability.overall_groundability_score:.2f})\n"
            f"[bold]Tools Selected:[/bold] {artifacts.tool_selection.selected_tools or ['retrieval-only']}\n"
            f"[bold]Final Score:[/bold] {final_sc.overall_score:.3f} "
            f"({final_sc.passed_cases}/{final_sc.total_cases} passed)\n"
            f"[bold]Iterations:[/bold] {artifacts.optimization_history.iterations_executed}\n"
            f"[bold]Artifacts:[/bold] {artifacts.output_dir}",
            title="ForgeAI Factory Complete",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
