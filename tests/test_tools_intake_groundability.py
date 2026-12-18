"""Unit tests for ToolRegistry, dynamic ToolSelector, IntakeInterviewer, and GroundabilityGuard."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.capability_map import build_document_capability_map
from app.ingestion.parsers import ingest_directory
from app.intake.checkpoint import run_cli_checkpoint
from app.intake.groundability import GroundabilityGuard, apply_groundability_refinements
from app.intake.interviewer import IntakeInterviewer
from app.tools.registry import ToolRegistry
from app.tools.selector import select_tools_for_agent
from schemas.tools import ToolCallRequest


def test_calculator_safe_ast_and_sandbox() -> None:
    reg = ToolRegistry()
    ok = reg.execute(
        ToolCallRequest(tool_name="calculator", arguments={"expression": "round((450 * 3) * 1.1, 2)"}),
        allowed_tools=["calculator"],
    )
    assert ok.success is True
    assert ok.output["result"] == 1485

    unsafe = reg.execute(
        ToolCallRequest(tool_name="calculator", arguments={"expression": "__import__('os').system('echo hi')"}),
        allowed_tools=["calculator"],
    )
    assert unsafe.success is False
    assert "Unsupported" in (unsafe.error or "")


def test_csv_lookup_and_unauthorized_tool_block(tmp_path: Path) -> None:
    (tmp_path / "spares.csv").write_text(
        "part_id,part_name,unit_price_usd,lead_time_days\n"
        "IMP-402-SS,Main Cooling Impeller,450,14\n"
        "GSK-109-NI,Cylinder Gasket,120,7\n"
        "VAL-210-BR,Bronze Relief Valve,280,10\n",
        encoding="utf-8",
    )
    reg = ToolRegistry()
    res = reg.execute(
        ToolCallRequest(
            tool_name="csv_lookup",
            arguments={"search_text": "impeller", "aggregate_op": "sum", "aggregate_column": "unit_price_usd"},
        ),
        allowed_tools=["csv_lookup"],
        document_dir=tmp_path,
    )
    assert res.success is True
    assert res.output["row_count"] == 1
    assert res.output["rows"][0]["part_id"] == "IMP-402-SS"
    assert res.output["aggregate_result"] == 450.0

    # Disallowed tool call must fail cleanly
    blocked = reg.execute(
        ToolCallRequest(tool_name="weather_api", arguments={"location": "Singapore"}),
        allowed_tools=["csv_lookup"],
        document_dir=tmp_path,
    )
    assert blocked.success is False
    assert "not authorized" in (blocked.error or "")

    # Path traversal blocked (only looks inside document_dir by filename)
    traversal = reg.execute(
        ToolCallRequest(tool_name="csv_lookup", arguments={"filename": "../../secret.csv"}),
        allowed_tools=["csv_lookup"],
        document_dir=tmp_path,
    )
    assert traversal.success is False


def test_current_date_tool() -> None:
    reg = ToolRegistry()
    res = reg.execute(
        ToolCallRequest(tool_name="current_date", arguments={"add_days": 5}),
        allowed_tools=["current_date"],
    )
    assert res.success is True
    assert len(res.output["today_iso"]) == 10
    assert res.output["shifted_date_iso"] is not None


def test_tool_selection_separates_hr_vs_marine_procurement(tmp_path: Path) -> None:
    hr_dir = tmp_path / "hr"
    hr_dir.mkdir()
    (hr_dir / "leave.md").write_text(
        "# Leave Policy\nShore staff receive 24 days paid annual leave and 10 sick days per year.\n",
        encoding="utf-8",
    )
    hr_ing = ingest_directory(hr_dir)
    hr_cap = build_document_capability_map(hr_ing)
    interviewer = IntakeInterviewer()
    hr_reqs = interviewer.synthesize_requirements(
        brief="I need an assistant that answers HR policy questions for shore staff.",
        capability_map=hr_cap,
        qa_list=[],
    )
    hr_tools = select_tools_for_agent(hr_reqs, hr_cap)
    assert "weather_api" in hr_tools.rejected_tools
    assert "csv_lookup" in hr_tools.rejected_tools
    assert "calculator" in hr_tools.rejected_tools

    proc_dir = tmp_path / "proc"
    proc_dir.mkdir()
    (proc_dir / "catalogue.csv").write_text(
        "part_id,part_name,unit_price_usd,lead_time_days\nIMP-402-SS,Cooling Impeller,450,14\n",
        encoding="utf-8",
    )
    (proc_dir / "supplier.md").write_text(
        "# Supplier Terms\nOrders over 1000 USD require director sign-off. Express freight adds 15% surcharge.\n",
        encoding="utf-8",
    )
    proc_ing = ingest_directory(proc_dir)
    proc_cap = build_document_capability_map(proc_ing)
    proc_reqs = interviewer.synthesize_requirements(
        brief="I need a marine ship-spare procurement assistant to look up part prices in the catalogue and calculate order quotes.",
        capability_map=proc_cap,
        qa_list=[],
    )
    proc_tools = select_tools_for_agent(proc_reqs, proc_cap)
    assert "csv_lookup" in proc_tools.selected_tools
    assert "calculator" in proc_tools.selected_tools
    assert "weather_api" in proc_tools.rejected_tools

    # Explicit weather request should select weather_api while rejecting csv_lookup
    weather_reqs = interviewer.synthesize_requirements(
        brief="I need a port operations cyber assistant that checks current weather forecasts at Rotterdam port.",
        capability_map=hr_cap,
        qa_list=[],
    )
    weather_tools = select_tools_for_agent(weather_reqs, hr_cap)
    assert "weather_api" in weather_tools.selected_tools
    assert "csv_lookup" in weather_tools.rejected_tools


def test_groundability_guard_flags_unsupported_requests_and_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(
        "# Leave Policy\nShore staff receive 24 days annual paid leave.\n",
        encoding="utf-8",
    )
    ing = ingest_directory(tmp_path)
    cap = build_document_capability_map(ing)
    interviewer = IntakeInterviewer()
    brief = (
        "I need an HR policy assistant for annual leave questions "
        "and live satellite AIS vessel tracking plus 2028 executive stock options."
    )
    qs = interviewer.generate_questions(brief, cap)
    assert 0 <= len(qs) <= 5
    qa = interviewer.collect_answers(qs, unattended=True)
    reqs = interviewer.synthesize_requirements(brief, cap, qa)

    guard = GroundabilityGuard()
    report = guard.assess(brief, reqs, cap, ing.documents)
    assert report.unsupported_count >= 1
    assert report.overall_status in {"PARTIALLY_GROUNDED", "INSUFFICIENT_GROUNDING"}
    assert len(report.flagged_gaps) >= 1

    refined = apply_groundability_refinements(reqs, report)
    assert len(refined.must_refuse_topics) >= len(reqs.must_refuse_topics)

    # Interactive checkpoint edit test
    answers_iter = iter(["e", "Marine HR Managers", "Direct", "salary benchmarking", "Adjusted by HR lead"])
    checked = run_cli_checkpoint(refined, report, unattended=False, input_fn=lambda _: next(answers_iter))
    assert checked.approved_by_human is True
    assert checked.audience == "Marine HR Managers"
    assert "salary benchmarking" in checked.must_refuse_topics
