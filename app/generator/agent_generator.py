"""Agent Generator: compiles requirements, capability map, groundability, and tools into AgentDefinition."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import ForgeSettings
from app.generator.prompt_builder import (
    build_base_prompt_sections,
    enrich_prompt_sections_with_llm,
)
from app.llm.client import BaseLLMClient
from app.tools.registry import ToolRegistry
from schemas.agent_definition import (
    AgentDefinition,
    AgentMetadata,
    EvaluationMetadata,
    GenerationSettings,
    OutputContract,
    RefusalPolicy,
    RetrievalConfig,
    ScopePolicy,
    ToolConfig,
)
from schemas.documents import DocumentCapabilityMap
from schemas.groundability import GroundabilityReport
from schemas.requirements import RequirementsSpec
from schemas.tools import ToolSelectionReport


def _recommend_retrieval_config(
    capability_map: DocumentCapabilityMap,
    settings: ForgeSettings,
) -> RetrievalConfig:
    has_tabular = bool(capability_map.tabular_files)
    total_docs = max(1, capability_map.total_documents)
    avg_words = capability_map.total_words / total_docs

    # Tabular / identifier-heavy corpora benefit from higher BM25 weight and slightly tighter chunks
    if has_tabular:
        chunk_size = 550
        chunk_overlap = 90
        hybrid_alpha = 0.42
        top_k = 6
    elif avg_words > 1800:
        chunk_size = 750
        chunk_overlap = 140
        hybrid_alpha = 0.55
        top_k = 5
    else:
        chunk_size = 620
        chunk_overlap = 110
        hybrid_alpha = 0.52
        top_k = 5

    return RetrievalConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        hybrid_alpha=hybrid_alpha,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        rerank=True,
        min_score_threshold=0.08,
        max_context_chars=12000,
    )


def _recommend_output_contract(requirements: RequirementsSpec) -> OutputContract:
    exp_l = requirements.output_expectations.lower()
    fmt = "json" if "strict json" in exp_l or "json only" in exp_l else "structured_markdown"
    return OutputContract(
        format=fmt,
        require_citations=True,
        citation_style="[filename | section]",
        distinguish_evidence_sources=True,
        max_response_words=320,
        required_sections=["Answer", "Sources"],
        strict_uncertainty_statement=True,
    )


class AgentGenerator:
    """Produces a portable declarative AgentDefinition from analyzed inputs."""

    def __init__(
        self,
        settings: ForgeSettings,
        llm: Optional[BaseLLMClient] = None,
        registry: Optional[ToolRegistry] = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.registry = registry or ToolRegistry()

    def generate(
        self,
        run_id: str,
        document_dir: Path,
        requirements: RequirementsSpec,
        capability_map: DocumentCapabilityMap,
        groundability: GroundabilityReport,
        tool_selection: ToolSelectionReport,
    ) -> AgentDefinition:
        retrieval_cfg = _recommend_retrieval_config(capability_map, self.settings)
        output_contract = _recommend_output_contract(requirements)

        base_sections = build_base_prompt_sections(
            requirements=requirements,
            capability_map=capability_map,
            groundability=groundability,
            tool_selection=tool_selection,
            output_contract=output_contract,
            registry=self.registry,
        )
        prompt_sections = enrich_prompt_sections_with_llm(
            base_sections=base_sections,
            requirements=requirements,
            capability_map=capability_map,
            groundability=groundability,
            tool_selection=tool_selection,
            llm=self.llm,
        )

        tool_hints = []
        if "csv_lookup" in tool_selection.selected_tools:
            tool_hints.append("Use `csv_lookup` before answering pricing, stock, SKU, or row-count questions from CSV files.")
        if "calculator" in tool_selection.selected_tools:
            tool_hints.append("Use `calculator` for all multi-item totals, discounts, surcharges, or lead-time arithmetic.")
        if "current_date" in tool_selection.selected_tools:
            tool_hints.append("Use `current_date` when checking today's date or deadline offsets.")
        if "weather_api" in tool_selection.selected_tools:
            tool_hints.append("Use `weather_api` for live weather conditions at named ports or cities.")

        definition = AgentDefinition(
            metadata=AgentMetadata(
                agent_name=requirements.agent_name,
                version="1.0.0",
                run_id=run_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                purpose=requirements.purpose,
                audience=requirements.audience,
                tone=requirements.tone,
                source_documents=[d.filename for d in capability_map.documents],
                document_dir=str(document_dir),
                generator_model=f"{self.settings.primary_llm.provider}:{self.settings.primary_llm.model}",
            ),
            prompt_sections=prompt_sections,
            scope=ScopePolicy(
                summary=requirements.scope,
                in_scope_topics=requirements.in_scope_topics,
                out_of_scope_topics=requirements.out_of_scope_topics,
                unsupported_flagged_gaps=groundability.flagged_gaps,
            ),
            refusal_policy=RefusalPolicy(
                must_refuse_topics=requirements.must_refuse_topics,
            ),
            retrieval_config=retrieval_cfg,
            tool_config=ToolConfig(
                selected_tools=tool_selection.selected_tools,
                rejected_tools=tool_selection.rejected_tools,
                selection_reason=tool_selection.selection_reason,
                tool_usage_instructions=" ".join(tool_hints),
                max_tool_calls_per_turn=4 if tool_selection.selected_tools else 0,
            ),
            output_contract=output_contract,
            generation_settings=GenerationSettings(
                provider=self.settings.primary_llm.provider,
                model=self.settings.primary_llm.model,
                temperature=0.1,
                max_tokens=450,
            ),
            evaluation_metadata=EvaluationMetadata(),
        )
        definition.sync_system_prompt()
        return definition
