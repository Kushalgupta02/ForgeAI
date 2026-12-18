"""Structured JSONL and human-readable run event logging without leaking secrets."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{10,}", re.IGNORECASE),
    re.compile(r"(sk-[A-Za-z0-9_\-]{10,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(AQ\.[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(gsk_[A-Za-z0-9_\-]{10,})"),
    re.compile(r"(fm_[0-9A-Za-z_\-]{16,})"),
    re.compile(r"(x-api-key[\"']?\s*[:=]\s*[\"']?)[^\"'\s,}]+", re.IGNORECASE),
]
_URL_KEY_PATTERN = re.compile(r"([?&](?:api_)?key=)[^&\s\"']+", re.IGNORECASE)


def scrub_secrets(text: str) -> str:
    """Mask secret-like tokens before writing to logs or artifacts."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    cleaned = _URL_KEY_PATTERN.sub(r"\g<1>[REDACTED]", cleaned)
    return cleaned


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_secrets(obj)
    if isinstance(obj, dict):
        return {
            str(k): ("[REDACTED]" if any(s in str(k).lower() for s in ("api_key", "token", "secret", "password")) else _scrub_obj(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_scrub_obj(item) for item in obj]
    return obj


def generate_run_id(prefix: str = "forge") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_hex = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{short_hex}"


class RunEvent(BaseModel):
    """Single observable lifecycle event during a ForgeAI factory run."""

    timestamp: str
    run_id: str
    event_type: str
    stage: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class RunObserver:
    """Tracks structured events and persists JSONL + readable logs per factory run."""

    def __init__(self, run_id: Optional[str] = None, output_dir: Optional[Path] = None) -> None:
        self.run_id = run_id or generate_run_id()
        self.output_dir = Path(output_dir) if output_dir else None
        self.events: list[RunEvent] = []
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.events_path = self.output_dir / "events.jsonl"
            self.log_path = self.output_dir / "run.log"
        else:
            self.events_path = None
            self.log_path = None

    def set_output_dir(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.log_path = self.output_dir / "run.log"
        for event in self.events:
            self._persist_event(event)

    def emit(
        self,
        event_type: str,
        message: str,
        stage: str = "factory",
        details: Optional[dict[str, Any]] = None,
    ) -> RunEvent:
        now = datetime.now(timezone.utc).isoformat()
        safe_msg = scrub_secrets(message)
        safe_details = _scrub_obj(details or {})
        event = RunEvent(
            timestamp=now,
            run_id=self.run_id,
            event_type=event_type,
            stage=stage,
            message=safe_msg,
            details=safe_details,
        )
        self.events.append(event)
        self._persist_event(event)
        return event

    def _persist_event(self, event: RunEvent) -> None:
        if self.events_path:
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n")
        if self.log_path:
            line = f"[{event.timestamp}] [{event.run_id}] [{event.event_type}] {event.message}"
            if event.details:
                line += f" | {json.dumps(event.details, ensure_ascii=False)}"
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
