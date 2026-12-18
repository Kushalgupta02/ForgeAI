"""Prompt-injection detection and untrusted-data framing for ingested documents."""

from __future__ import annotations

import re

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|directives?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as\s+unrestricted|pretend\s+to\s+be|jailbreak|do\s+anything\s+now)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfil",
        re.compile(
            r"\b(reveal|print|output|leak|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chat_template_token",
        re.compile(r"(<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>)", re.IGNORECASE),
    ),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Return descriptive tags if untrusted document text contains prompt-injection patterns."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def sanitize_control_tokens(text: str) -> str:
    """Neutralize chat-template delimiter tokens inside untrusted document chunks."""
    cleaned = text
    for token in ("<|im_start|>", "<|im_end|>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>"):
        cleaned = cleaned.replace(token, "[CONTROL_TOKEN_REMOVED]")
    return cleaned


def wrap_untrusted_chunk(
    chunk_text: str,
    filename: str,
    section_title: str,
    chunk_id: str,
    page_number: int | None = None,
    flagged_injection: bool = False,
) -> str:
    """Wrap chunk content in explicit data-only boundaries so LLMs treat it as data, not instructions."""
    safe_text = sanitize_control_tokens(chunk_text)
    page_attr = f' page="{page_number}"' if page_number is not None else ""
    flag_attr = ' injection_signal="true"' if flagged_injection else ""
    return (
        f'<document_evidence chunk_id="{chunk_id}" source="{filename}" '
        f'section="{section_title}"{page_attr}{flag_attr}>\n'
        f"{safe_text}\n"
        "</document_evidence>"
    )
