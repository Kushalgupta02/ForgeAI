"""Controlled runtime tools: csv_lookup, calculator, current_date, weather_api."""

from __future__ import annotations

import ast
import operator
import time
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd

from schemas.tools import ToolCallRequest, ToolCallResult, ToolMetadata


class ForgeTool(ABC):
    """Base class for strictly scoped ForgeAI tools."""

    metadata: ToolMetadata

    @abstractmethod
    def run(self, arguments: dict[str, Any], document_dir: Optional[Path] = None) -> Any:
        """Execute tool deterministically and return JSON-serializable output."""


class CsvLookupTool(ForgeTool):
    metadata = ToolMetadata(
        name="csv_lookup",
        purpose="Query, filter, search, and aggregate rows from CSV files in the authorized document folder.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Optional CSV filename inside document_dir"},
                "search_text": {"type": "string", "description": "Case-insensitive substring matched across row values"},
                "filter_column": {"type": "string", "description": "Exact column name to filter"},
                "filter_value": {"type": "string", "description": "Case-insensitive substring to match in filter_column"},
                "aggregate_op": {"type": "string", "enum": ["count", "sum", "avg", "min", "max"]},
                "aggregate_column": {"type": "string", "description": "Numeric column for sum/avg/min/max"},
                "limit": {"type": "integer", "default": 10},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "matched_files": {"type": "array"},
                "columns": {"type": "array"},
                "row_count": {"type": "integer"},
                "rows": {"type": "array"},
                "aggregate_result": {"type": ["number", "null"]},
            },
        },
        when_to_use="Use when answering questions about tabular records, part catalogues, prices, stock levels, SKUs, or counts/averages from CSV files.",
        restrictions=[
            "Read-only access restricted strictly to CSV files inside the authorized document directory.",
            "Cannot modify files or query external databases.",
        ],
        requires_network=False,
        requires_tabular_docs=True,
    )

    def run(self, arguments: dict[str, Any], document_dir: Optional[Path] = None) -> Any:
        if document_dir is None or not document_dir.exists():
            raise ValueError("Document directory is unavailable for csv_lookup.")

        csv_files = sorted(document_dir.rglob("*.csv"))
        if not csv_files:
            raise ValueError("No CSV files exist in the authorized document directory.")

        target_name = str(arguments.get("filename") or "").strip()
        if target_name:
            safe_name = Path(target_name).name
            matched = [p for p in csv_files if p.name.lower() == safe_name.lower()]
            if not matched:
                raise ValueError(
                    f"CSV file '{safe_name}' not found. Available: {[p.name for p in csv_files]}"
                )
            selected_files = matched
        else:
            selected_files = csv_files

        frames: list[tuple[str, pd.DataFrame]] = []
        for fpath in selected_files:
            df = pd.read_csv(fpath)
            frames.append((fpath.name, df))

        combined_rows: list[dict[str, Any]] = []
        all_columns: list[str] = []
        filter_col = str(arguments.get("filter_column") or arguments.get("column") or "").strip()
        filter_val = str(arguments.get("filter_value") or arguments.get("value") or "").strip().lower()
        search_text = str(
            arguments.get("search_text")
            or arguments.get("query")
            or arguments.get("search")
            or arguments.get("keyword")
            or arguments.get("part_id")
            or ""
        ).strip().lower()
        limit = max(1, min(int(arguments.get("limit") or 10), 25))

        agg_op = str(arguments.get("aggregate_op") or arguments.get("operation") or arguments.get("op") or "").strip().lower()
        agg_col = str(arguments.get("aggregate_column") or arguments.get("target_column") or "").strip()
        agg_values: list[float] = []

        for fname, df in frames:
            for col in df.columns:
                if str(col) not in all_columns:
                    all_columns.append(str(col))

            sub = df.copy()
            if filter_col and filter_val:
                col_match = next((c for c in sub.columns if str(c).lower() == filter_col.lower()), None)
                if col_match is not None:
                    sub = sub[sub[col_match].astype(str).str.lower().str.contains(filter_val, regex=False, na=False)]
                else:
                    sub = sub.iloc[0:0]

            if search_text and len(sub) > 0:
                tokens = [t for t in search_text.split() if t]
                row_text = sub.astype(str).agg(" ".join, axis=1).str.lower()
                mask = pd.Series(True, index=sub.index)
                for tok in tokens:
                    mask = mask & row_text.str.contains(tok, regex=False, na=False)
                sub = sub[mask]

            if agg_op and agg_op != "count" and agg_col and len(sub) > 0:
                agg_match = next((c for c in sub.columns if str(c).lower() == agg_col.lower()), None)
                if agg_match is not None:
                    nums = pd.to_numeric(sub[agg_match], errors="coerce").dropna().tolist()
                    agg_values.extend(float(v) for v in nums)

            for _, row in sub.iterrows():
                rec = {"_source_file": fname}
                for c in sub.columns:
                    val = row[c]
                    rec[str(c)] = None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
                combined_rows.append(rec)

        agg_result: Optional[float] = None
        if agg_op == "count":
            agg_result = float(len(combined_rows))
        elif agg_op in {"sum", "avg", "min", "max"} and agg_values:
            if agg_op == "sum":
                agg_result = round(sum(agg_values), 4)
            elif agg_op == "avg":
                agg_result = round(sum(agg_values) / len(agg_values), 4)
            elif agg_op == "min":
                agg_result = round(min(agg_values), 4)
            elif agg_op == "max":
                agg_result = round(max(agg_values), 4)

        return {
            "matched_files": [f for f, _ in frames],
            "columns": all_columns,
            "row_count": len(combined_rows),
            "rows": combined_rows[:limit],
            "truncated": len(combined_rows) > limit,
            "aggregate_op": agg_op or None,
            "aggregate_column": agg_col or None,
            "aggregate_result": agg_result,
        }


class CalculatorTool(ForgeTool):
    metadata = ToolMetadata(
        name="calculator",
        purpose="Evaluate deterministic arithmetic expressions safely (totals, margins, discounts, unit conversions, lead-time sums).",
        input_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression using +, -, *, /, //, %, **, parentheses, round(), min(), max(), abs()",
                }
            },
            "required": ["expression"],
        },
        output_schema={
            "type": "object",
            "properties": {"expression": {"type": "string"}, "result": {"type": "number"}},
        },
        when_to_use="Use for any numerical calculation (totals, taxes, discounts, shipping lead-time sums, percentages, multi-item quotes) instead of mental arithmetic.",
        restrictions=[
            "Supports strictly safe numeric AST expressions; no variables, imports, strings, or arbitrary code execution."
        ],
        requires_network=False,
        requires_tabular_docs=False,
    )

    _BIN_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    _UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    _SAFE_FUNCS = {
        "round": round,
        "min": min,
        "max": max,
        "abs": abs,
    }

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in self._BIN_OPS:
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent exceeds safe limit (100).")
            return float(self._BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY_OPS:
            return float(self._UNARY_OPS[type(node.op)](self._eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self._SAFE_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in calculator functions.")
            args = [self._eval_node(arg) for arg in node.args]
            if node.func.id == "round" and len(args) == 2:
                return float(round(args[0], int(args[1])))
            return float(self._SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported expression construct: {ast.dump(node)}")

    def run(self, arguments: dict[str, Any], document_dir: Optional[Path] = None) -> Any:
        expr = str(
            arguments.get("expression")
            or arguments.get("expr")
            or arguments.get("formula")
            or ""
        ).strip()
        if not expr:
            raise ValueError("Calculator expression cannot be empty.")
        if len(expr) > 200:
            raise ValueError("Calculator expression too long.")
        tree = ast.parse(expr, mode="eval")
        val = self._eval_node(tree)
        rounded = int(val) if val.is_integer() else round(val, 6)
        return {"expression": expr, "result": rounded}


class CurrentDateTool(ForgeTool):
    metadata = ToolMetadata(
        name="current_date",
        purpose="Get the current UTC/local date and optionally calculate target dates or date differences.",
        input_schema={
            "type": "object",
            "properties": {
                "add_days": {"type": "integer", "description": "Optional number of days to add to today"},
                "target_date": {"type": "string", "description": "Optional YYYY-MM-DD date to compare against today"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "today_iso": {"type": "string"},
                "weekday": {"type": "string"},
                "utc_timestamp": {"type": "string"},
                "shifted_date_iso": {"type": ["string", "null"]},
                "days_until_target": {"type": ["integer", "null"]},
            },
        },
        when_to_use="Use only when user queries require knowing today's current date, checking whether an effective date has passed, or calculating a deadline relative to today.",
        restrictions=["Deterministic system clock read only; does not alter system time."],
        requires_network=False,
        requires_tabular_docs=False,
    )

    def run(self, arguments: dict[str, Any], document_dir: Optional[Path] = None) -> Any:
        now = datetime.now(timezone.utc)
        today = now.date()
        shifted: Optional[str] = None
        if arguments.get("add_days") is not None:
            shifted = (today + timedelta(days=int(arguments["add_days"]))).isoformat()

        days_until: Optional[int] = None
        target_str = str(arguments.get("target_date") or "").strip()
        if target_str:
            parsed = date.fromisoformat(target_str)
            days_until = (parsed - today).days

        return {
            "today_iso": today.isoformat(),
            "weekday": today.strftime("%A"),
            "utc_timestamp": now.isoformat(),
            "shifted_date_iso": shifted,
            "days_until_target": days_until,
        }


class WeatherApiTool(ForgeTool):
    metadata = ToolMetadata(
        name="weather_api",
        purpose="Query live current weather and wind conditions for a named location or latitude/longitude via keyless Open-Meteo HTTP API.",
        input_schema={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or port name, e.g. 'Singapore' or 'Rotterdam'"},
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "temperature_c": {"type": "number"},
                "wind_speed_kmh": {"type": "number"},
                "precipitation_mm": {"type": "number"},
                "observed_at": {"type": "string"},
            },
        },
        when_to_use="Use ONLY when the agent's requirements explicitly include live weather forecasts or meteorological conditions.",
        restrictions=[
            "Requires outbound internet access to open-meteo.com.",
            "Must NOT be attached to non-weather agents such as HR policy or static parts procurement.",
        ],
        requires_network=True,
        requires_tabular_docs=False,
    )

    def run(self, arguments: dict[str, Any], document_dir: Optional[Path] = None) -> Any:
        lat = arguments.get("latitude")
        lon = arguments.get("longitude")
        loc_name = str(arguments.get("location") or "").strip()

        with httpx.Client(timeout=12.0) as client:
            if lat is None or lon is None:
                if not loc_name:
                    raise ValueError("Provide either 'location' or ('latitude', 'longitude').")
                geo_resp = client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": loc_name, "count": 1, "language": "en", "format": "json"},
                )
                geo_resp.raise_for_status()
                results = geo_resp.json().get("results") or []
                if not results:
                    raise ValueError(f"Could not geocode location '{loc_name}'.")
                hit = results[0]
                lat = hit["latitude"]
                lon = hit["longitude"]
                loc_name = f"{hit.get('name', loc_name)}, {hit.get('country', '')}".strip(", ")

            fc_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,wind_speed_10m,precipitation,weather_code",
                },
            )
            fc_resp.raise_for_status()
            fc = fc_resp.json()

        current = fc.get("current") or {}
        return {
            "location": loc_name or f"{lat},{lon}",
            "latitude": lat,
            "longitude": lon,
            "temperature_c": current.get("temperature_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "precipitation_mm": current.get("precipitation"),
            "observed_at": current.get("time"),
        }


class ToolRegistry:
    """Central controlled registry of ForgeAI tools with allowlist execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ForgeTool] = {
            "csv_lookup": CsvLookupTool(),
            "calculator": CalculatorTool(),
            "current_date": CurrentDateTool(),
            "weather_api": WeatherApiTool(),
        }

    def list_metadata(self) -> list[ToolMetadata]:
        return [tool.metadata for tool in self._tools.values()]

    def get_metadata(self, name: str) -> Optional[ToolMetadata]:
        tool = self._tools.get(name)
        return tool.metadata if tool else None

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(
        self,
        request: ToolCallRequest,
        allowed_tools: list[str],
        document_dir: Optional[Path] = None,
    ) -> ToolCallResult:
        start = time.monotonic()
        if request.tool_name not in allowed_tools:
            return ToolCallResult(
                tool_name=request.tool_name,
                arguments=request.arguments,
                success=False,
                error=f"Tool '{request.tool_name}' is not authorized for this agent. Allowed tools: {allowed_tools}",
                latency_ms=round((time.monotonic() - start) * 1000.0, 2),
            )
        tool = self._tools.get(request.tool_name)
        if tool is None:
            return ToolCallResult(
                tool_name=request.tool_name,
                arguments=request.arguments,
                success=False,
                error=f"Unknown tool '{request.tool_name}'.",
                latency_ms=round((time.monotonic() - start) * 1000.0, 2),
            )
        try:
            output = tool.run(request.arguments, document_dir=document_dir)
            return ToolCallResult(
                tool_name=request.tool_name,
                arguments=request.arguments,
                success=True,
                output=output,
                latency_ms=round((time.monotonic() - start) * 1000.0, 2),
            )
        except Exception as exc:
            return ToolCallResult(
                tool_name=request.tool_name,
                arguments=request.arguments,
                success=False,
                error=str(exc),
                latency_ms=round((time.monotonic() - start) * 1000.0, 2),
            )
