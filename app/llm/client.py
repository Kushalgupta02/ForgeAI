"""Provider-agnostic LLM client implementations with structured-output validation."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

from app.config import ForgeSettings, ModelEndpointConfig
from app.llm.budget import BudgetExhaustedError, BudgetTracker
from app.llm.json_repair import validate_model_json
from app.llm.models import LLMMessage, LLMResponse, TokenUsage
from app.observability.logger import scrub_secrets

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)

_PACE_LOCK = threading.Lock()
_LAST_CALL_BY_ENDPOINT: dict[tuple[str, str, int], float] = {}
_ENDPOINT_TOKEN_STATE: dict[tuple[str, str, int], tuple[int, float]] = {}  # (remaining_tokens, reset_at_monotonic)
_ACTIVE_KEY_INDEX: dict[tuple[str, str], int] = {}
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)?", re.IGNORECASE)
_ZERO_LIMIT_RE = re.compile(r"\blimit\s*[:=]\s*0\b", re.IGNORECASE)
_BODY_RETRY_RE = re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?\s*(?:ms|h|m|s)?)", re.IGNORECASE)

_RETRYABLE_NETWORK_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.WriteTimeout,
    httpx.RemoteProtocolError,
    ConnectionError,
    TimeoutError,
)


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


class LLMAuthenticationError(LLMError):
    """Raised immediately on missing/invalid API credentials or authorization failure."""


class LLMRateLimitError(LLMError):
    """Raised when provider rate limits (HTTP 429) persist after retries or quota exhaustion."""


class LLMQuotaExhaustedError(LLMRateLimitError):
    """Raised immediately when daily/window provider quota is exhausted and Retry-After exceeds safe waits."""


class LLMClientRequestError(LLMError):
    """Raised immediately on non-retryable 4xx request/model/endpoint errors."""


FATAL_LLM_ERRORS = (
    BudgetExhaustedError,
    LLMAuthenticationError,
    LLMClientRequestError,
    LLMQuotaExhaustedError,
)


def _sanitize_error_text(
    text: str,
    api_key: Optional[str] = None,
    api_keys: Optional[list[str]] = None,
    max_len: int = 280,
) -> str:
    """Strip any secrets or raw credentials and normalize error text for logs/UI."""
    cleaned = text or ""
    for secret in [*(api_keys or []), api_key]:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = scrub_secrets(cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _extract_http_error_detail(
    response: httpx.Response,
    api_key: Optional[str] = None,
    api_keys: Optional[list[str]] = None,
) -> str:
    """Extract a concise, secret-scrubbed error detail from an HTTP error response."""
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err_obj = payload.get("error")
            if isinstance(err_obj, dict):
                detail = str(err_obj.get("message") or err_obj.get("code") or "")
            elif isinstance(err_obj, str):
                detail = err_obj
            if not detail:
                detail = str(payload.get("detail") or payload.get("message") or "")
    except Exception:
        pass
    if not detail:
        try:
            detail = response.text or ""
        except Exception:
            detail = ""
    return _sanitize_error_text(detail, api_key=api_key, api_keys=api_keys)


def _extract_body_rate_limit_hints(response: httpx.Response) -> tuple[bool, Optional[float]]:
    """Inspect full unclipped 429 JSON/text for zero-limit flags or body retry delays (e.g. Gemini)."""
    raw_texts: list[str] = []
    retry_delay: Optional[float] = None
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err_obj = payload.get("error")
            if isinstance(err_obj, dict):
                if err_obj.get("message"):
                    raw_texts.append(str(err_obj["message"]))
                details = err_obj.get("details")
                if isinstance(details, list):
                    for item in details:
                        if isinstance(item, dict):
                            if item.get("retryDelay") and retry_delay is None:
                                retry_delay = parse_reset_duration(item.get("retryDelay"))
                            raw_texts.append(json.dumps(item, ensure_ascii=False))
    except Exception:
        pass
    try:
        if response.text:
            raw_texts.append(response.text)
    except Exception:
        pass
    joined = "\n".join(raw_texts)
    zero_limit = bool(_ZERO_LIMIT_RE.search(joined))
    if retry_delay is None:
        m = _BODY_RETRY_RE.search(joined)
        if m:
            retry_delay = parse_reset_duration(m.group(1))
    return zero_limit, retry_delay


def parse_reset_duration(raw: Any) -> Optional[float]:
    """Parse provider duration strings like '54.93s', '1m12.5s', '500ms', '15h36m0s' into seconds."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        val = float(s)
        return max(0.0, val) if math.isfinite(val) else None
    except ValueError:
        pass
    total = 0.0
    matched = False
    for num_s, unit in _DURATION_PART_RE.findall(s):
        if not num_s:
            continue
        matched = True
        num = float(num_s)
        u = (unit or "s").lower()
        if u == "ms":
            total += num / 1000.0
        elif u == "h":
            total += num * 3600.0
        elif u == "m":
            total += num * 60.0
        else:
            total += num
    return max(0.0, total) if matched and math.isfinite(total) else None


def _header_get(headers: Mapping[str, Any] | None, target_name: str) -> Any:
    if not headers:
        return None
    tgt = target_name.lower()
    for k, v in headers.items():
        if str(k).lower() == tgt:
            return v
    return None


def parse_retry_after(
    headers: Mapping[str, Any] | None,
    *,
    now: Optional[datetime] = None,
) -> Optional[float]:
    """Parse HTTP Retry-After header (numeric seconds or HTTP-date) into non-negative seconds."""
    raw_val = _header_get(headers, "retry-after")
    if raw_val is None:
        return None
    raw_str = str(raw_val).strip()
    if not raw_str:
        return None
    try:
        secs = float(raw_str)
        if math.isfinite(secs):
            return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = now or datetime.now(timezone.utc)
        return max(0.0, (dt - ref).total_seconds())
    except Exception:
        return None


def compute_backoff_delay(
    attempt: int,
    base_delay: float = 1.5,
    max_delay: float = 30.0,
    retry_after: Optional[float] = None,
    retry_after_cap: float = 60.0,
) -> float:
    """Compute retry wait duration: honor Retry-After when given, else exponential backoff + jitter."""
    if retry_after is not None:
        clamped = min(max(0.0, float(retry_after)), retry_after_cap)
        jitter = random.uniform(0.05, 0.25)
        return round(clamped + jitter, 3)
    exp = min(max_delay, max(0.1, float(base_delay)) * (2 ** max(0, attempt)))
    jitter_bound = min(0.5 * exp, 2.0)
    return round(exp + random.uniform(0.0, jitter_bound), 3)


def _classify_exception(
    exc: Exception,
    config: ModelEndpointConfig,
    api_keys: Optional[list[str]] = None,
) -> tuple[bool, str, Optional[float], LLMError]:
    """Determine whether an LLM failure is transient/retryable and build a clean error."""
    keys = api_keys if api_keys is not None else config.resolved_api_keys()
    if isinstance(exc, LLMAuthenticationError):
        return False, "auth_error", None, exc
    if isinstance(exc, LLMClientRequestError):
        return False, "client_error", None, exc

    target = f"{config.provider}:{config.model}"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        detail = _extract_http_error_detail(exc.response, api_key=config.api_key, api_keys=keys)
        retry_after = parse_retry_after(exc.response.headers)
        if status == 429:
            zero_limit, body_retry_delay = _extract_body_rate_limit_hints(exc.response)
            if zero_limit:
                msg = (
                    f"Provider quota limit is 0 (HTTP 429) for {target}; verify model availability or project quota. "
                    f"{detail}"
                ).strip()
                return False, "http_429_zero_quota_limit", None, LLMQuotaExhaustedError(msg)
            rem_req = _header_get(exc.response.headers, "x-ratelimit-remaining-requests")
            reset_req = parse_reset_duration(_header_get(exc.response.headers, "x-ratelimit-reset-requests"))
            if rem_req is not None and str(rem_req).strip() == "0" and reset_req is not None and reset_req > 120.0:
                msg = (
                    f"Provider request quota exhausted (HTTP 429, remaining_requests=0, resets in {reset_req:.0f}s) "
                    f"for {target}. {detail}".strip()
                )
                return False, "http_429_request_quota_exhausted", reset_req, LLMQuotaExhaustedError(msg)
            if retry_after is None:
                tok_reset = parse_reset_duration(_header_get(exc.response.headers, "x-ratelimit-reset-tokens"))
                if tok_reset is not None and tok_reset <= 90.0:
                    retry_after = tok_reset
                elif body_retry_delay is not None:
                    retry_after = body_retry_delay
            if retry_after is not None and retry_after > 90.0:
                msg = (
                    f"Provider rate limit (HTTP 429) for {target} requested Retry-After={retry_after:.0f}s, "
                    f"which exceeds safe wait limits. {detail}".strip()
                )
                return False, "http_429_quota_window_too_long", retry_after, LLMQuotaExhaustedError(msg)
            msg = f"Provider rate limit (HTTP 429) for {target}: {detail or 'Too Many Requests'}."
            return True, "http_429", retry_after, LLMRateLimitError(msg)
        if status in (401, 403):
            msg = (
                f"Authentication failed (HTTP {status}) for {target}. "
                f"Verify FORGEAI_API_KEY and account permissions. {detail}".strip()
            )
            return False, f"http_{status}", None, LLMAuthenticationError(msg)
        if status == 408:
            msg = f"Provider request timeout (HTTP 408) for {target}: {detail or 'Request Timeout'}."
            return True, "http_408", retry_after, LLMError(msg)
        if 400 <= status < 500:
            hint = " Verify FORGEAI_MODEL and FORGEAI_BASE_URL." if status == 404 else ""
            msg = f"Provider rejected request (HTTP {status}) for {target}.{hint} {detail}".strip()
            return False, f"http_{status}", None, LLMClientRequestError(msg)
        if 500 <= status < 600:
            msg = f"Provider server error (HTTP {status}) for {target}: {detail or 'Temporary upstream failure'}."
            return True, f"http_{status}", retry_after, LLMError(msg)

    if isinstance(exc, httpx.ReadTimeout):
        msg = f"Read timeout after {config.timeout_seconds}s waiting for {target}."
        return True, "read_timeout", None, LLMError(msg)

    if isinstance(exc, _RETRYABLE_NETWORK_ERRORS):
        clean = _sanitize_error_text(str(exc), api_key=config.api_key, api_keys=keys)
        msg = f"Network/transport error for {target} ({type(exc).__name__}): {clean}"
        return True, type(exc).__name__, None, LLMError(msg)

    if isinstance(exc, LLMError):
        clean = _sanitize_error_text(str(exc), api_key=config.api_key, api_keys=keys)
        return True, "provider_empty_or_transient_error", None, LLMError(clean)

    clean = _sanitize_error_text(str(exc), api_key=config.api_key, api_keys=keys)
    return False, type(exc).__name__, None, LLMError(f"LLM call failed ({target}): {clean}")


def _compact_schema(schema_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip verbose Pydantic schema metadata (`title`, redundant fields) to save small-model context."""
    cleaned: dict[str, Any] = {}
    for k, v in schema_dict.items():
        if k in {"title", "additionalProperties"}:
            continue
        if isinstance(v, dict):
            cleaned[k] = _compact_schema(v)
        elif isinstance(v, list):
            cleaned[k] = [_compact_schema(it) if isinstance(it, dict) else it for it in v]
        else:
            cleaned[k] = v
    return cleaned


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


class BaseLLMClient(ABC):
    """Abstract provider-independent LLM interface."""

    def __init__(
        self,
        config: ModelEndpointConfig,
        budget: Optional[BudgetTracker] = None,
        on_retry: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.budget = budget
        self.on_retry = on_retry

    @abstractmethod
    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute a single provider chat request."""

    def _endpoint_key(self) -> tuple[str, str]:
        return (str(self.config.provider), str(self.config.base_url).rstrip("/"))

    def _current_api_key_with_index(self) -> tuple[Optional[str], int]:
        keys = self.config.resolved_api_keys()
        if not keys:
            return None, 0
        ep = self._endpoint_key()
        with _PACE_LOCK:
            idx = _ACTIVE_KEY_INDEX.get(ep, 0) % len(keys)
        return keys[idx], idx

    def _current_api_key(self) -> Optional[str]:
        key, _ = self._current_api_key_with_index()
        return key

    def _advance_api_key(self, failed_idx: int) -> Optional[int]:
        keys = self.config.resolved_api_keys()
        if len(keys) <= 1:
            return None
        ep = self._endpoint_key()
        with _PACE_LOCK:
            cur = _ACTIVE_KEY_INDEX.get(ep, 0) % len(keys)
            if cur == failed_idx:
                cur = (failed_idx + 1) % len(keys)
                _ACTIVE_KEY_INDEX[ep] = cur
            return cur

    def _record_rate_limit_headers(self, headers: Mapping[str, Any] | None) -> None:
        """Record standard OpenAI/Groq token-bucket headers so subsequent calls pace proactively."""
        rem_raw = _header_get(headers, "x-ratelimit-remaining-tokens")
        reset_raw = _header_get(headers, "x-ratelimit-reset-tokens")
        if rem_raw is None or reset_raw is None:
            return
        try:
            rem_tokens = int(float(str(rem_raw).strip()))
        except ValueError:
            return
        reset_secs = parse_reset_duration(reset_raw)
        if reset_secs is None:
            return
        _, idx = self._current_api_key_with_index()
        key = (*self._endpoint_key(), idx)
        with _PACE_LOCK:
            _ENDPOINT_TOKEN_STATE[key] = (rem_tokens, time.monotonic() + min(reset_secs, 65.0))

    def _pace_if_needed(self, messages: Optional[list[LLMMessage]] = None, max_tokens: int = 1200) -> None:
        """Enforce optional call spacing and header-guided TPM pacing per endpoint+key."""
        interval = float(getattr(self.config, "min_call_interval_seconds", 0.0) or 0.0)
        _, idx = self._current_api_key_with_index()
        key = (*self._endpoint_key(), idx)
        est_tokens = 0
        if messages:
            est_tokens = sum(_estimate_tokens(m.content) for m in messages) + min(max_tokens, 650) + 120

        wait_needed = 0.0
        with _PACE_LOCK:
            now = time.monotonic()
            tok_state = _ENDPOINT_TOKEN_STATE.get(key)
            if tok_state is not None:
                rem_tokens, reset_at = tok_state
                if reset_at > now and est_tokens > 0 and rem_tokens < est_tokens:
                    wait_needed = max(wait_needed, min(reset_at - now + 0.25, 62.0))
                    # Reset window will have elapsed after sleeping `wait_needed`
                    _ENDPOINT_TOKEN_STATE.pop(key, None)
                elif reset_at <= now:
                    _ENDPOINT_TOKEN_STATE.pop(key, None)

            if interval > 0.0:
                last = _LAST_CALL_BY_ENDPOINT.get(key)
                if last is not None and (now - last) < interval:
                    wait_needed = max(wait_needed, interval - (now - last))
                _LAST_CALL_BY_ENDPOINT[key] = now + wait_needed

        if wait_needed > 0.0:
            if self.budget is not None:
                remaining = max(0.0, self.budget.max_seconds - self.budget.elapsed_seconds)
                if wait_needed >= remaining:
                    raise BudgetExhaustedError(
                        f"Time budget insufficient for rate-limit pacing wait ({wait_needed:.1f}s >= {remaining:.1f}s left)"
                    )
            logger.info(
                "ForgeAI pacing wait %.2fs for %s:%s before next call",
                wait_needed,
                self.config.provider,
                self.config.model,
            )
            time.sleep(wait_needed)

    def _notify_retry(
        self,
        attempt: int,
        max_attempts: int,
        reason: str,
        delay: float,
        err: LLMError,
    ) -> None:
        safe_msg = _sanitize_error_text(
            str(err),
            api_key=self.config.api_key,
            api_keys=self.config.resolved_api_keys(),
        )
        logger.warning(
            "ForgeAI LLM retry %s/%s for %s:%s (%s), sleeping %.2fs: %s",
            attempt + 1,
            max_attempts,
            self.config.provider,
            self.config.model,
            reason,
            delay,
            safe_msg,
        )
        if self.on_retry is not None:
            try:
                self.on_retry(
                    {
                        "provider": self.config.provider,
                        "model": self.config.model,
                        "attempt": attempt + 1,
                        "max_attempts": max_attempts,
                        "reason": reason,
                        "delay_seconds": round(delay, 2),
                        "error": safe_msg,
                    }
                )
            except Exception:
                pass

    def chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
        retries: Optional[int] = None,
    ) -> LLMResponse:
        """Call chat completion with pacing, budget guards, multi-key failover, and 429/5xx retries."""
        max_retries = (
            max(0, int(getattr(self.config, "max_retries", 4)))
            if retries is None
            else max(0, int(retries))
        )
        all_keys = self.config.resolved_api_keys()
        read_timeout_retries = 0
        backoff_attempts = 0
        attempted_keys: set[int] = set()
        last_wrapped_err: Optional[LLMError] = None
        max_loop_iters = max_retries + 1 + max(0, len(all_keys) - 1)

        for _step in range(max_loop_iters):
            if self.budget is not None:
                ok, reason = self.budget.check_available()
                if not ok:
                    raise BudgetExhaustedError(reason or "Budget exhausted")

            self._pace_if_needed(messages=messages, max_tokens=max_tokens)
            _, current_key_idx = self._current_api_key_with_index()
            if all_keys:
                attempted_keys.add(current_key_idx)

            try:
                response = self._raw_chat(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                if response.usage.total_tokens == 0:
                    pt = sum(_estimate_tokens(m.content) for m in messages)
                    ct = _estimate_tokens(response.content)
                    response.usage = TokenUsage(
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        total_tokens=pt + ct,
                        estimated=True,
                    )
                if self.budget is not None:
                    self.budget.record_call(response.usage)
                return response
            except BudgetExhaustedError:
                raise
            except Exception as exc:
                retryable, reason, retry_after, wrapped_err = _classify_exception(
                    exc, self.config, api_keys=all_keys
                )
                if (
                    len(all_keys) > 1
                    and len(attempted_keys) < len(all_keys)
                    and isinstance(wrapped_err, (LLMRateLimitError, LLMAuthenticationError))
                ):
                    new_idx = self._advance_api_key(current_key_idx)
                    if new_idx is not None:
                        self._notify_retry(
                            backoff_attempts,
                            max_retries + 1,
                            f"{reason}_failover_key_{new_idx + 1}",
                            0.0,
                            wrapped_err,
                        )
                        continue

                if isinstance(exc, httpx.ReadTimeout):
                    if read_timeout_retries >= 1:
                        retryable = False
                    else:
                        read_timeout_retries += 1
                elif reason == "provider_empty_or_transient_error" and backoff_attempts >= 1:
                    retryable = False

                last_wrapped_err = wrapped_err
                if not retryable:
                    raise wrapped_err from exc
                if backoff_attempts >= max_retries:
                    break

                delay = compute_backoff_delay(
                    attempt=backoff_attempts,
                    base_delay=float(getattr(self.config, "retry_base_delay", 1.5)),
                    max_delay=float(getattr(self.config, "retry_max_delay", 30.0)),
                    retry_after=retry_after,
                )
                if self.budget is not None:
                    remaining = max(0.0, self.budget.max_seconds - self.budget.elapsed_seconds)
                    if remaining <= 0.5:
                        raise BudgetExhaustedError(
                            f"Time budget reached before retry sleep ({self.budget.elapsed_seconds}s/{self.budget.max_seconds}s)"
                        ) from exc
                    if delay >= remaining:
                        raise type(wrapped_err)(
                            f"{wrapped_err} Required backoff ({delay:.1f}s) exceeds remaining time budget ({remaining:.1f}s)."
                        ) from exc

                self._notify_retry(backoff_attempts, max_retries + 1, reason, delay, wrapped_err)
                backoff_attempts += 1
                time.sleep(delay)

        assert last_wrapped_err is not None
        final_msg = f"{last_wrapped_err} (exhausted after {max_retries + 1} attempt(s))"
        raise type(last_wrapped_err)(final_msg) from last_wrapped_err

    def complete_structured(
        self,
        messages: list[LLMMessage],
        response_model: Type[T],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        repair_retries: int = 1,
    ) -> tuple[T, LLMResponse]:
        """Generate JSON matching response_model with automatic syntax/schema repair retries."""
        schema_json = json.dumps(
            _compact_schema(response_model.model_json_schema()),
            ensure_ascii=False,
        )
        instruction = (
            "Respond ONLY with a valid JSON object matching this JSON Schema. "
            "Do not wrap in prose or markdown explanations.\n"
            f"JSON Schema: {schema_json}"
        )

        augmented = list(messages)
        if augmented and augmented[0].role == "system":
            augmented[0] = LLMMessage(
                role="system",
                content=f"{augmented[0].content}\n\n{instruction}",
            )
        else:
            augmented.insert(0, LLMMessage(role="system", content=instruction))

        last_err: Exception | None = None
        last_resp: LLMResponse | None = None
        current_messages = augmented

        for attempt in range(repair_retries + 1):
            resp = self.chat(
                messages=current_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            last_resp = resp
            try:
                parsed = validate_model_json(resp.content, response_model)
                return parsed, resp
            except Exception as exc:
                last_err = exc
                if attempt < repair_retries:
                    current_messages = augmented + [
                        LLMMessage(role="assistant", content=resp.content[:800]),
                        LLMMessage(
                            role="user",
                            content=(
                                f"Your JSON output failed validation with error:\n{str(exc)[:500]}\n"
                                "Return ONLY a corrected valid JSON object conforming strictly to the schema."
                            ),
                        ),
                    ]

        raise LLMError(
            f"Failed structured output for {response_model.__name__} after {repair_retries + 1} attempts: "
            f"{last_err} | last_output={last_resp.content[:300] if last_resp else ''}"
        )


class OllamaLLMClient(BaseLLMClient):
    """Local/remote Ollama HTTP client."""

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self.config.base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 8192,
                "repeat_penalty": 1.12,
            },
        }
        if json_mode:
            payload["format"] = "json"

        start = time.monotonic()
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.monotonic() - start) * 1000.0

        content = (data.get("message") or {}).get("content", "")
        pt = int(data.get("prompt_eval_count") or 0)
        ct = int(data.get("eval_count") or 0)
        usage = TokenUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            estimated=(pt == 0 and ct == 0),
        )
        return LLMResponse(
            content=content,
            model=self.config.model,
            provider="ollama",
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            raw_stop_reason=data.get("done_reason"),
        )


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Works with OpenAI, Groq, OpenRouter, Together, Fireworks, vLLM, LM Studio."""

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = self._current_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        start = time.monotonic()
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 400 and json_mode:
                # Some OpenAI-compatible servers reject response_format; retry without it
                payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=payload)
            self._record_rate_limit_headers(resp.headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.monotonic() - start) * 1000.0

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("OpenAI-compatible endpoint returned empty choices.")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        usage_raw = data.get("usage") or {}
        pt = int(usage_raw.get("prompt_tokens") or 0)
        ct = int(usage_raw.get("completion_tokens") or 0)
        tt = int(usage_raw.get("total_tokens") or (pt + ct))
        usage = TokenUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            estimated=(tt == 0),
        )
        return LLMResponse(
            content=content,
            model=self.config.model,
            provider="openai_compatible",
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            raw_stop_reason=choices[0].get("finish_reason"),
        )


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini REST API adapter."""

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        api_key = self._current_api_key()
        if not api_key:
            raise LLMAuthenticationError("FORGEAI_API_KEY is required when FORGEAI_PROVIDER=gemini.")
        base = self.config.base_url.rstrip("/")
        url = f"{base}/models/{self.config.model}:generateContent"
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        start = time.monotonic()
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, params={"key": api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.monotonic() - start) * 1000.0

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini endpoint returned no candidates.")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        non_thought = [p.get("text", "") for p in parts if not p.get("thought")]
        content = "".join(non_thought if any(t.strip() for t in non_thought) else [p.get("text", "") for p in parts])
        meta = data.get("usageMetadata") or {}
        pt = int(meta.get("promptTokenCount") or 0)
        ct = int(meta.get("candidatesTokenCount") or 0)
        tt = int(meta.get("totalTokenCount") or (pt + ct))
        usage = TokenUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            estimated=(tt == 0),
        )
        return LLMResponse(
            content=content,
            model=self.config.model,
            provider="gemini",
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            raw_stop_reason=candidates[0].get("finishReason"),
        )


class AnthropicLLMClient(BaseLLMClient):
    """Anthropic Messages REST API adapter."""

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        api_key = self._current_api_key()
        if not api_key:
            raise LLMAuthenticationError("FORGEAI_API_KEY is required when FORGEAI_PROVIDER=anthropic.")
        url = f"{self.config.base_url.rstrip('/')}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        system_prompt = "\n\n".join(m.content for m in messages if m.role == "system")
        convo = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": convo,
        }
        if system_prompt:
            payload["system"] = system_prompt

        start = time.monotonic()
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.monotonic() - start) * 1000.0

        blocks = data.get("content") or []
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage_raw = data.get("usage") or {}
        pt = int(usage_raw.get("input_tokens") or 0)
        ct = int(usage_raw.get("output_tokens") or 0)
        usage = TokenUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            estimated=(pt == 0 and ct == 0),
        )
        return LLMResponse(
            content=content,
            model=self.config.model,
            provider="anthropic",
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
            raw_stop_reason=data.get("stop_reason"),
        )


def create_llm_client(
    endpoint: ModelEndpointConfig,
    budget: Optional[BudgetTracker] = None,
    on_retry: Optional[Callable[[dict[str, Any]], None]] = None,
) -> BaseLLMClient:
    """Instantiate the configured LLM client."""
    mapping: dict[str, type[BaseLLMClient]] = {
        "ollama": OllamaLLMClient,
        "openai_compatible": OpenAICompatibleLLMClient,
        "gemini": GeminiLLMClient,
        "anthropic": AnthropicLLMClient,
    }
    cls = mapping.get(endpoint.provider)
    if cls is None:
        raise ValueError(f"Unsupported LLM provider: {endpoint.provider}")
    return cls(config=endpoint, budget=budget, on_retry=on_retry)


def create_factory_clients(
    settings: ForgeSettings,
    budget: Optional[BudgetTracker] = None,
    on_retry: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[BaseLLMClient, BaseLLMClient]:
    """Create (primary_client, judge_client) sharing a factory run budget."""
    return (
        create_llm_client(settings.primary_llm, budget=budget, on_retry=on_retry),
        create_llm_client(settings.judge_llm, budget=budget, on_retry=on_retry),
    )
