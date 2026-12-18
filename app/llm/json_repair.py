"""Resilient JSON extraction and repair for small open-weight LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _strip_code_fences(text: str) -> list[str]:
    candidates: list[str] = []
    for match in _CODE_FENCE_RE.finditer(text):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    candidates.append(text.strip())
    return candidates


def _extract_balanced_json(text: str) -> list[str]:
    """Find balanced {...} or [...] blocks inside arbitrary prose."""
    results: list[str] = []
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start_idx = -1
        depth = 0
        in_string = False
        escape = False
        for i, ch in enumerate(text):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == open_ch:
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == close_ch and depth > 0:
                depth -= 1
                if depth == 0 and start_idx != -1:
                    results.append(text[start_idx : i + 1])
                    start_idx = -1
    return results


def parse_json_lenient(raw_text: str) -> Any:
    """Parse JSON from raw model text, stripping markdown fences and trailing commas."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Model returned empty output when JSON was expected.")

    attempts: list[str] = []
    for chunk in _strip_code_fences(raw_text):
        attempts.append(chunk)
        attempts.extend(_extract_balanced_json(chunk))

    seen: set[str] = set()
    last_error: Exception | None = None
    for candidate in attempts:
        cleaned = candidate.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        for variant in (cleaned, _TRAILING_COMMA_RE.sub(r"\1", cleaned)):
            try:
                return json.loads(variant)
            except json.JSONDecodeError as exc:
                last_error = exc
                continue

    raise ValueError(f"Unable to extract valid JSON: {last_error}")


def validate_model_json(raw_text: str, schema: Type[T]) -> T:
    """Parse JSON from model output and validate it against a Pydantic model."""
    parsed = parse_json_lenient(raw_text)
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        parsed = parsed[0]
    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"JSON schema validation failed for {schema.__name__}: {exc}") from exc
