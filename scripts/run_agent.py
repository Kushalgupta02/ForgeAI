"""Generic CLI chat runner that loads any ForgeAI-generated agent_definition.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from app.config import ForgeSettings
from app.runner.agent_runner import AgentRunner


def main() -> int:
    parser = argparse.ArgumentParser(description="Run any ForgeAI-generated agent definition.")
    parser.add_argument("--agent", required=True, help="Path to agent_definition.yaml")
    parser.add_argument("--docs", default=None, help="Optional override path to document folder")
    parser.add_argument("--question", "-q", default=None, help="Single question (non-interactive mode)")
    args = parser.parse_args()

    console = Console()
    settings = ForgeSettings.from_env()
    runner = AgentRunner.load(
        agent_definition=Path(args.agent),
        document_dir=args.docs,
        settings=settings,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]{runner.definition.metadata.agent_name}[/bold cyan]\n"
            f"Purpose: {runner.definition.metadata.purpose}\n"
            f"Docs loaded: {len(runner.documents)} | Tools: {runner.definition.tool_config.selected_tools or ['retrieval-only']}",
            title="ForgeAI Generic Agent Runner",
        )
    )

    if args.question:
        turn = runner.ask(args.question)
        console.print(Panel(turn.answer, title="Answer"))
        console.print(f"[dim]Sources retrieved: {turn.retrieval.source_filenames} | Tools used: {turn.used_tools} | {turn.latency_ms}ms[/dim]")
        return 0

    console.print("Type your question (or 'exit' to quit):")
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        turn = runner.ask(q)
        console.print(Panel(turn.answer, title=runner.definition.metadata.agent_name))
        console.print(
            f"[dim]Retrieved: {turn.retrieval.source_filenames} | Tools: {turn.used_tools} | {turn.latency_ms}ms[/dim]"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
