"""Explainable dynamic tool selector combining capability gates and LLM verification."""

from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import BaseModel, Field

from app.llm.client import BaseLLMClient, FATAL_LLM_ERRORS
from app.llm.models import LLMMessage
from app.tools.registry import ToolRegistry
from schemas.documents import DocumentCapabilityMap
from schemas.requirements import RequirementsSpec
from schemas.tools import ToolDecision, ToolSelectionReport

_WEATHER_KEYWORDS_RE = re.compile(
    r"\b(weather|forecast|temperature|rainfall|precipitation|wind\s+speed|storm|meteorolog|climate\s+forecast)\b",
    re.IGNORECASE,
)
_CALC_KEYWORDS_RE = re.compile(
    r"\b(calculat|total\s+cost|quote|pricing|price|cost|budget|sum|margin|discount|tax|subtotal|lead[\-\s]?time|quantity|arithmet|compute)\b",
    re.IGNORECASE,
)
_DATE_KEYWORDS_RE = re.compile(
    r"\b(today|current\s+date|as\s+of\s+today|deadline|expir|valid\s+until|effective\s+date|days\s+remaining|how\s+many\s+days\s+until)\b",
    re.IGNORECASE,
)


class _LLMToolDecision(BaseModel):
    tool_name: str
    selected: bool
    reason: str
    matched_requirements: list[str] = Field(default_factory=list)


class _LLMToolSelectionOutput(BaseModel):
    decisions: list[_LLMToolDecision]


def select_tools_for_agent(
    requirements: RequirementsSpec,
    capability_map: DocumentCapabilityMap,
    registry: Optional[ToolRegistry] = None,
    llm: Optional[BaseLLMClient] = None,
) -> ToolSelectionReport:
    """Select ONLY the registry tools strictly justified by requirements and documents."""
    reg = registry or ToolRegistry()
    metadata_list = reg.list_metadata()
    has_csv = bool(capability_map.tabular_files)

    combined_req_text = "\n".join(
        [
            requirements.brief,
            requirements.purpose,
            requirements.scope,
            " ".join(requirements.must_answer_topics),
            " ".join(requirements.in_scope_topics),
            " ".join(requirements.tool_needs),
            " ".join(requirements.expected_behavior),
        ]
    )

    llm_map: dict[str, _LLMToolDecision] = {}
    if llm is not None:
        try:
            catalog_json = json.dumps(
                [m.model_dump(mode="json") for m in metadata_list],
                indent=2,
            )
            prompt = (
                "Select ONLY tools from the registry that are genuinely necessary for this agent.\n"
                "STRICT RULES:\n"
                "1. Do NOT attach unnecessary tools (e.g., an HR policy assistant or static spare-parts agent must NEVER receive weather_api unless the brief explicitly asks for live weather/forecasts).\n"
                "2. csv_lookup can ONLY be selected if tabular CSV files exist in the corpus.\n"
                "3. calculator should be selected only when calculations, totals, prices, quantities, or lead-time math are part of expected queries.\n"
                "4. current_date should be selected only when knowing today's exact calendar date is needed for eligibility/deadlines/validity.\n\n"
                f"REQUIREMENTS:\n{json.dumps(requirements.model_dump(mode='json'), indent=2)}\n\n"
                f"CORPUS TABULAR CSV FILES: {capability_map.tabular_files}\n"
                f"CORPUS TOPICS: {capability_map.corpus_topics}\n\n"
                f"TOOL REGISTRY:\n{catalog_json}"
            )
            parsed, _ = llm.complete_structured(
                messages=[
                    LLMMessage(
                        role="system",
                        content="You are a strict AI tool-architecture reviewer. Reject any tool not clearly justified by requirements and available documents.",
                    ),
                    LLMMessage(role="user", content=prompt),
                ],
                response_model=_LLMToolSelectionOutput,
                temperature=0.0,
                max_tokens=1100,
            )
            llm_map = {d.tool_name: d for d in parsed.decisions}
        except FATAL_LLM_ERRORS:
            raise
        except Exception:
            llm_map = {}

    decisions: list[ToolDecision] = []
    selected_tools: list[str] = []
    rejected_tools: list[str] = []
    selection_reason: dict[str, str] = {}

    for meta in metadata_list:
        name = meta.name
        llm_dec = llm_map.get(name)

        if name == "csv_lookup":
            if not has_csv:
                selected = False
                reason = "Rejected: document corpus contains no CSV files."
                matched = []
            else:
                selected = True if (llm_dec is None or llm_dec.selected or "csv" in combined_req_text.lower() or "catalog" in combined_req_text.lower() or "part" in combined_req_text.lower()) else False
                reason = (
                    llm_dec.reason
                    if llm_dec and llm_dec.reason
                    else f"Selected: tabular CSV files present ({', '.join(capability_map.tabular_files)}) requiring structured row/filter/aggregate lookups."
                )
                matched = llm_dec.matched_requirements if llm_dec else capability_map.tabular_files

        elif name == "weather_api":
            explicit_weather = bool(_WEATHER_KEYWORDS_RE.search(combined_req_text))
            oos_weather = any("weather" in t.lower() or "forecast" in t.lower() for t in requirements.out_of_scope_topics)
            if not explicit_weather or oos_weather:
                selected = False
                reason = "Rejected: requirements do not request live weather or meteorological forecasts."
                matched = []
            else:
                selected = True
                reason = (
                    llm_dec.reason
                    if (llm_dec and llm_dec.selected and llm_dec.reason)
                    else "Selected: brief/requirements explicitly request live weather conditions or forecasts."
                )
                matched = llm_dec.matched_requirements if (llm_dec and llm_dec.matched_requirements) else ["live weather"]

        elif name == "calculator":
            calc_signal = bool(_CALC_KEYWORDS_RE.search(combined_req_text)) or (
                has_csv and any(
                    any(k in col.lower() for k in ("price", "cost", "qty", "stock", "lead", "amount", "rate", "weight"))
                    for d in capability_map.documents if d.is_tabular
                    for col in d.csv_columns
                )
            )
            if llm_dec is not None:
                selected = llm_dec.selected and calc_signal if not llm_dec.selected else (llm_dec.selected or calc_signal)
                # Guard against attaching calculator to pure qualitative policy agents
                if not calc_signal and "calculat" not in " ".join(requirements.tool_needs).lower():
                    selected = False
                    reason = "Rejected: requirements and documents do not indicate numerical/quote arithmetic workflows."
                else:
                    reason = llm_dec.reason or "Selected: quantitative/pricing/lead-time arithmetic required."
                matched = llm_dec.matched_requirements
            else:
                selected = calc_signal
                reason = (
                    "Selected: brief or tabular pricing/lead-time fields require deterministic arithmetic."
                    if selected
                    else "Rejected: no numerical calculation requirement detected in brief or structured tables."
                )
                matched = ["quantitative calculations"] if selected else []

        elif name == "current_date":
            date_signal = bool(_DATE_KEYWORDS_RE.search(combined_req_text))
            if llm_dec is not None:
                selected = llm_dec.selected and date_signal
                reason = (
                    llm_dec.reason
                    if selected
                    else "Rejected: requirements do not require live calendar date lookups relative to today."
                )
                matched = llm_dec.matched_requirements if selected else []
            else:
                selected = date_signal
                reason = (
                    "Selected: requirements include time-sensitive deadline/effective-date checks relative to today."
                    if selected
                    else "Rejected: static policy/catalogue rules do not depend on today's live date."
                )
                matched = ["date sensitivity"] if selected else []

        else:
            selected = llm_dec.selected if llm_dec else False
            reason = llm_dec.reason if llm_dec else "Rejected: no explicit justification."
            matched = llm_dec.matched_requirements if llm_dec else []

        decisions.append(
            ToolDecision(
                tool_name=name,
                selected=selected,
                reason=reason,
                matched_requirements=matched,
            )
        )
        selection_reason[name] = reason
        if selected:
            selected_tools.append(name)
        else:
            rejected_tools.append(name)

    return ToolSelectionReport(
        selected_tools=selected_tools,
        rejected_tools=rejected_tools,
        selection_reason=selection_reason,
        decisions=decisions,
    )
