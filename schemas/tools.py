"""Controlled tool registry and execution schemas."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class ToolMetadata(BaseModel):
    """Declarative specification for a registered runtime tool."""

    name: str
    purpose: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    when_to_use: str
    restrictions: list[str] = Field(default_factory=list)
    requires_network: bool = False
    requires_tabular_docs: bool = False


class ToolDecision(BaseModel):
    """Explainable decision record for selecting or rejecting a tool."""

    tool_name: str
    selected: bool
    reason: str
    matched_requirements: list[str] = Field(default_factory=list)


class ToolSelectionReport(BaseModel):
    """Complete tool selection rationale emitted by the Agent Generator."""

    selected_tools: list[str] = Field(default_factory=list)
    rejected_tools: list[str] = Field(default_factory=list)
    selection_reason: dict[str, str] = Field(default_factory=dict)
    decisions: list[ToolDecision] = Field(default_factory=list)


class ToolCallRequest(BaseModel):
    """Parsed tool invocation requested by the agent."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Structured result from executing a tool."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output: Any = None
    error: Optional[str] = None
    latency_ms: float = 0.0
