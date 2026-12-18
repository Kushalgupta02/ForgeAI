"""Central environment-backed configuration for ForgeAI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(override=False)

ProviderType = Literal["ollama", "openai_compatible", "gemini", "anthropic"]
EmbeddingProviderType = Literal["tfidf_svd", "ollama", "openai_compatible"]


def _env(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    # Fall back to Streamlit Community Cloud secrets if running inside Streamlit
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if isinstance(secret_val, (list, tuple)):
                return ",".join(str(x).strip() for x in secret_val if str(x).strip())
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def parse_api_keys(*raw_values: Optional[str]) -> list[str]:
    """Split comma/newline/semicolon-separated API keys cleanly while preserving order."""
    seen: set[str] = set()
    keys: list[str] = []
    for raw in raw_values:
        if not raw:
            continue
        normalized = str(raw).replace(";", ",").replace("\n", ",")
        for part in normalized.split(","):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def _env_int(key: str, default: int) -> int:
    raw = _env(key, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = _env(key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key, "").lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _default_base_url_for(provider: ProviderType) -> str:
    return {
        "ollama": "http://localhost:11434",
        "openai_compatible": "https://api.openai.com/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta",
        "anthropic": "https://api.anthropic.com/v1",
    }[provider]


def _default_model_for(provider: ProviderType, base_url: str = "") -> str:
    if provider == "ollama":
        return "qwen2.5:3b"
    if provider == "openai_compatible":
        if "groq.com" in base_url.lower():
            return "openai/gpt-oss-20b"
        if "freemodel.in" in base_url.lower():
            return "grok-4.7"
        return "gpt-4o-mini"
    if provider == "gemini":
        return "gemini-3.5-flash-lite"
    if provider == "anthropic":
        return "claude-3-5-haiku-latest"
    return "qwen2.5:3b"


class ModelEndpointConfig(BaseModel):
    """Provider-agnostic endpoint configuration for generation or judging."""

    provider: ProviderType = "ollama"
    model: str = "qwen2.5:3b"
    base_url: str = "http://localhost:11434"
    api_key: Optional[str] = Field(default=None, repr=False)
    api_keys: list[str] = Field(default_factory=list, repr=False)
    timeout_seconds: int = 90
    max_retries: int = 5
    retry_base_delay: float = 1.5
    retry_max_delay: float = 30.0
    min_call_interval_seconds: float = 0.0

    def resolved_api_keys(self) -> list[str]:
        """Return ordered unique API keys configured on this endpoint."""
        return parse_api_keys(*self.api_keys, self.api_key)

    def redacted_dict(self) -> dict[str, object]:
        keys = self.resolved_api_keys()
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_configured": bool(keys),
            "api_keys_count": len(keys),
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "min_call_interval_seconds": self.min_call_interval_seconds,
        }


class ForgeSettings(BaseModel):
    """Runtime settings loaded from environment variables without hardcoded secrets."""

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    artifacts_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "artifacts"
    )

    primary_llm: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)
    judge_llm: ModelEndpointConfig = Field(default_factory=ModelEndpointConfig)

    embedding_provider: EmbeddingProviderType = "tfidf_svd"
    embedding_model: str = "nomic-embed-text"

    max_iterations: int = 3
    target_score: float = 0.88
    min_improvement_delta: float = 0.015
    max_llm_calls: int = 400
    max_tokens: int = 600_000
    max_seconds: int = 1800
    eval_count: int = 20
    enable_tournament: bool = True

    @classmethod
    def from_env(cls) -> "ForgeSettings":
        provider_raw = _env("FORGEAI_PROVIDER", "ollama") or "ollama"
        provider: ProviderType = provider_raw if provider_raw in {
            "ollama", "openai_compatible", "gemini", "anthropic"
        } else "ollama"

        default_base_url = _default_base_url_for(provider)
        primary_base = _env("FORGEAI_BASE_URL", default_base_url) or default_base_url
        default_model = _default_model_for(provider, primary_base)
        primary_model = _env("FORGEAI_MODEL", default_model) or default_model
        primary_keys = parse_api_keys(
            _env("FORGEAI_API_KEY", ""),
            _env("FORGEAI_API_KEYS", ""),
            _env("FORGEAI_API_KEY_2", ""),
        )
        primary_key = primary_keys[0] if primary_keys else None
        timeout_sec = _env_int("FORGEAI_REQUEST_TIMEOUT", 90)
        max_retries = max(0, _env_int("FORGEAI_MAX_RETRIES", 5))
        retry_base_delay = max(0.0, _env_float("FORGEAI_RETRY_BASE_DELAY", 1.5))
        retry_max_delay = max(1.0, _env_float("FORGEAI_RETRY_MAX_DELAY", 30.0))
        min_call_interval = max(0.0, _env_float("FORGEAI_MIN_CALL_INTERVAL_SECONDS", 0.0))

        primary = ModelEndpointConfig(
            provider=provider,
            model=primary_model,
            base_url=primary_base,
            api_key=primary_key,
            api_keys=primary_keys,
            timeout_seconds=timeout_sec,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            retry_max_delay=retry_max_delay,
            min_call_interval_seconds=min_call_interval,
        )

        judge_provider_raw = _env("FORGEAI_JUDGE_PROVIDER", "") or provider
        judge_provider: ProviderType = judge_provider_raw if judge_provider_raw in {
            "ollama", "openai_compatible", "gemini", "anthropic"
        } else provider
        default_judge_base = (
            primary_base
            if judge_provider == provider
            else _default_base_url_for(judge_provider)
        )
        judge_keys = parse_api_keys(
            _env("FORGEAI_JUDGE_API_KEY", ""),
            _env("FORGEAI_JUDGE_API_KEYS", ""),
        ) or list(primary_keys)
        judge = ModelEndpointConfig(
            provider=judge_provider,
            model=_env("FORGEAI_JUDGE_MODEL", "") or primary_model,
            base_url=_env("FORGEAI_JUDGE_BASE_URL", "") or default_judge_base,
            api_key=judge_keys[0] if judge_keys else None,
            api_keys=judge_keys,
            timeout_seconds=timeout_sec,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            retry_max_delay=retry_max_delay,
            min_call_interval_seconds=min_call_interval,
        )

        emb_raw = _env("FORGEAI_EMBEDDING_PROVIDER", "tfidf_svd") or "tfidf_svd"
        emb_provider: EmbeddingProviderType = emb_raw if emb_raw in {
            "tfidf_svd", "ollama", "openai_compatible"
        } else "tfidf_svd"

        return cls(
            primary_llm=primary,
            judge_llm=judge,
            embedding_provider=emb_provider,
            embedding_model=_env("FORGEAI_EMBEDDING_MODEL", "nomic-embed-text") or "nomic-embed-text",
            max_iterations=min(max(_env_int("FORGEAI_MAX_ITERATIONS", 3), 1), 3),
            target_score=_env_float("FORGEAI_TARGET_SCORE", 0.88),
            min_improvement_delta=_env_float("FORGEAI_MIN_IMPROVEMENT_DELTA", 0.015),
            max_llm_calls=_env_int("FORGEAI_MAX_LLM_CALLS", 400),
            max_tokens=_env_int("FORGEAI_MAX_TOKENS", 600_000),
            max_seconds=_env_int("FORGEAI_MAX_SECONDS", 1800),
            eval_count=max(_env_int("FORGEAI_EVAL_COUNT", 20), 20),
            enable_tournament=_env_bool("FORGEAI_ENABLE_TOURNAMENT", True),
        )

    def with_runtime_override(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> "ForgeSettings":
        """Return a copy with in-memory session overrides without mutating process env."""
        updated = self.model_copy(deep=True)
        old_provider = updated.primary_llm.provider
        old_base = updated.primary_llm.base_url
        provider_changed = False
        if provider and provider in {"ollama", "openai_compatible", "gemini", "anthropic"}:
            provider_changed = provider != updated.primary_llm.provider
            updated.primary_llm.provider = provider  # type: ignore[assignment]
            updated.judge_llm.provider = provider  # type: ignore[assignment]
        if base_url and base_url.strip():
            updated.primary_llm.base_url = base_url.strip()
            updated.judge_llm.base_url = base_url.strip()
        elif provider_changed:
            new_default_base = _default_base_url_for(updated.primary_llm.provider)
            updated.primary_llm.base_url = new_default_base
            updated.judge_llm.base_url = new_default_base

        if model and model.strip():
            updated.primary_llm.model = model.strip()
            updated.judge_llm.model = model.strip()
        elif provider_changed or (updated.primary_llm.base_url != old_base):
            # When switching provider/endpoint without an explicit model, switch away from old-provider defaults cleanly
            prev_default = _default_model_for(old_provider, old_base)
            new_default_model = _default_model_for(updated.primary_llm.provider, updated.primary_llm.base_url)
            if updated.primary_llm.model in {
                prev_default,
                "qwen2.5:3b",
                "llama-3.1-8b-instant",
                "openai/gpt-oss-20b",
                "grok-4.7",
                "gemini-2.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
            }:
                updated.primary_llm.model = new_default_model
            if updated.judge_llm.model in {
                prev_default,
                "qwen2.5:3b",
                "llama-3.1-8b-instant",
                "openai/gpt-oss-20b",
                "grok-4.7",
                "gemini-2.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
            }:
                updated.judge_llm.model = new_default_model

        parsed_override_keys = parse_api_keys(api_key)
        if parsed_override_keys:
            updated.primary_llm.api_key = parsed_override_keys[0]
            updated.primary_llm.api_keys = list(parsed_override_keys)
            updated.judge_llm.api_key = parsed_override_keys[0]
            updated.judge_llm.api_keys = list(parsed_override_keys)
        return updated


@lru_cache(maxsize=1)
def get_settings() -> ForgeSettings:
    """Return cached ForgeSettings loaded from current environment."""
    return ForgeSettings.from_env()
