"""Unit tests for AgentGenerator and generic AgentRunner."""

from __future__ import annotations

from pathlib import Path

from app.config import ForgeSettings, ModelEndpointConfig
from app.generator.agent_generator import AgentGenerator
from app.ingestion.capability_map import build_document_capability_map
from app.ingestion.parsers import ingest_directory
from app.intake.groundability import GroundabilityGuard
from app.intake.interviewer import IntakeInterviewer
from app.llm.client import BaseLLMClient
from app.llm.models import LLMMessage, LLMResponse, TokenUsage
from app.runner.agent_runner import AgentRunner
from app.tools.selector import select_tools_for_agent


class _ScriptedRunnerLLM(BaseLLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(ModelEndpointConfig(provider="ollama", model="scripted"))
        self.responses = list(responses)
        self.seen_prompts: list[str] = []

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.seen_prompts.append(messages[-1].content)
        out = self.responses.pop(0) if self.responses else '{"action": "ready_to_answer"}'
        return LLMResponse(
            content=out,
            model="scripted",
            provider="ollama",
            usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
        )


def test_agent_generator_and_generic_runner_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "catalogue.csv").write_text(
        "part_id,part_name,unit_price_usd,lead_time_days\n"
        "IMP-402-SS,Main Cooling Impeller,450,14\n"
        "GSK-109-NI,Cylinder Head Gasket,120,7\n",
        encoding="utf-8",
    )
    (tmp_path / "terms.md").write_text(
        "# Freight Rules\nExpress air freight adds a 15% surcharge to part subtotal.\n",
        encoding="utf-8",
    )

    ing = ingest_directory(tmp_path)
    cap = build_document_capability_map(ing)
    interviewer = IntakeInterviewer()
    brief = "I need a marine ship-spare procurement assistant to look up part prices and calculate order quotes."
    reqs = interviewer.synthesize_requirements(brief, cap, [])
    ground = GroundabilityGuard().assess(brief, reqs, cap, ing.documents)
    tools = select_tools_for_agent(reqs, cap)

    settings = ForgeSettings.from_env()
    gen = AgentGenerator(settings=settings)
    definition = gen.generate(
        run_id="run_step4_test",
        document_dir=tmp_path,
        requirements=reqs,
        capability_map=cap,
        groundability=ground,
        tool_selection=tools,
    )

    yaml_path = definition.save_yaml(tmp_path / "out" / "agent_definition.yaml")
    assert yaml_path.exists()
    assert "csv_lookup" in definition.tool_config.selected_tools
    assert "calculator" in definition.tool_config.selected_tools
    assert "weather_api" in definition.tool_config.rejected_tools
    assert "### GROUNDING RULES" in definition.system_prompt
    assert "### TOOL POLICY" in definition.system_prompt

    # Script tool planner: step 1 csv_lookup, step 2 calculator, step 3 ready_to_answer, step 4 final answer
    scripted = _ScriptedRunnerLLM(
        responses=[
            '{"action": "call_tool", "tool_name": "csv_lookup", "arguments": {"filter_column": "part_id", "filter_value": "IMP-402-SS"}}',
            '{"action": "call_tool", "tool_name": "calculator", "arguments": {"expression": "450 * 2 * 1.15"}}',
            '{"action": "ready_to_answer", "reason": "Have price and calculated total"}',
            "## Answer\nTwo IMP-402-SS impellers with 15% express freight cost 1035 USD.\n\n## Sources\n- [catalogue.csv | Rows 1-2]\n- [terms.md | Freight Rules]",
        ]
    )

    runner = AgentRunner.load(yaml_path, llm=scripted)
    result = runner.ask("What is the total cost for 2 units of IMP-402-SS with express freight?")
    assert "1035" in result.answer
    assert result.used_tools == ["csv_lookup", "calculator"]
    assert "catalogue.csv" in result.retrieval.source_filenames
    assert any("1035" in str(t.output) for t in result.tool_calls)

    # Confirm index rebuild triggers cleanly when retrieval_config updates
    old_top_k = runner.definition.retrieval_config.top_k
    updated_def = runner.definition.model_copy(deep=True)
    updated_def.retrieval_config.top_k = old_top_k + 2
    runner.update_definition(updated_def)
    assert runner.retriever.config.top_k == old_top_k + 2
