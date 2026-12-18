"""Budget tracker enforcing call, token, and wall-clock limits."""

from __future__ import annotations

import time
from typing import Optional

from app.llm.models import TokenUsage
from schemas.reporting import RunBudgetStats


class BudgetExhaustedError(RuntimeError):
    """Raised or checked when run budget limits are exceeded."""


class BudgetTracker:
    """Tracks cumulative model calls, tokens, and elapsed seconds for one factory run."""

    def __init__(
        self,
        max_llm_calls: int = 220,
        max_tokens: int = 350_000,
        max_seconds: int = 900,
    ) -> None:
        self.max_llm_calls = max_llm_calls
        self.max_tokens = max_tokens
        self.max_seconds = max_seconds
        self.start_time = time.monotonic()
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.exhausted_reason: Optional[str] = None

    @property
    def elapsed_seconds(self) -> float:
        return round(time.monotonic() - self.start_time, 2)

    def check_available(self) -> tuple[bool, Optional[str]]:
        if self.llm_calls >= self.max_llm_calls:
            self.exhausted_reason = f"LLM call limit reached ({self.llm_calls}/{self.max_llm_calls})"
            return False, self.exhausted_reason
        if self.total_tokens >= self.max_tokens:
            self.exhausted_reason = f"Token budget reached ({self.total_tokens}/{self.max_tokens})"
            return False, self.exhausted_reason
        if self.elapsed_seconds >= self.max_seconds:
            self.exhausted_reason = f"Time budget reached ({self.elapsed_seconds}s/{self.max_seconds}s)"
            return False, self.exhausted_reason
        return True, None

    def record_call(self, usage: TokenUsage) -> None:
        self.llm_calls += 1
        self.prompt_tokens += max(0, usage.prompt_tokens)
        self.completion_tokens += max(0, usage.completion_tokens)
        added = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
        self.total_tokens += max(0, added)
        self.check_available()

    def to_stats(self) -> RunBudgetStats:
        ok, reason = self.check_available()
        return RunBudgetStats(
            llm_calls=self.llm_calls,
            max_llm_calls=self.max_llm_calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            max_tokens=self.max_tokens,
            elapsed_seconds=self.elapsed_seconds,
            max_seconds=self.max_seconds,
            budget_exhausted=not ok,
            exhausted_reason=reason,
        )
