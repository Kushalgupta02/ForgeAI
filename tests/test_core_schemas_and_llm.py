"""Unit tests for schemas, config, JSON repair, budget tracking, and observability."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import logging
from pathlib import Path
import httpx
from pydantic import BaseModel
import pytest

from app.config import ForgeSettings, ModelEndpointConfig
from app.llm.budget import BudgetExhaustedError, BudgetTracker
from app.llm.client import (
    BaseLLMClient,
    LLMAuthenticationError,
    LLMClientRequestError,
    LLMRateLimitError,
    parse_reset_duration,
    parse_retry_after,
)
from app.llm.json_repair import parse_json_lenient, validate_model_json
from app.llm.models import LLMMessage, LLMResponse, TokenUsage
from app.observability.logger import RunObserver, scrub_secrets
from schemas.agent_definition import (
    AgentDefinition,
    AgentMetadata,
    PromptSections,
    RefusalPolicy,
    ScopePolicy,
)


class _SampleModel(BaseModel):
    name: str
    count: int


class _FakeLLM(BaseLLMClient):
    def __init__(self, responses: list[str], budget: BudgetTracker | None = None) -> None:
        super().__init__(ModelEndpointConfig(provider="ollama", model="fake"), budget=budget)
        self._responses = list(responses)
        self.calls = 0

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        text = self._responses.pop(0)
        return LLMResponse(
            content=text,
            model="fake",
            provider="ollama",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )


def test_json_repair_handles_fences_and_trailing_commas() -> None:
    raw = """Here is the output you requested:
```json
{
  "name": "forge",
  "count": 3,
}
```
Hope that helps!"""
    parsed = parse_json_lenient(raw)
    assert parsed == {"name": "forge", "count": 3}

    model = validate_model_json(raw, _SampleModel)
    assert model.name == "forge"
    assert model.count == 3


def test_structured_output_repair_retry() -> None:
    budget = BudgetTracker(max_llm_calls=5, max_tokens=5000, max_seconds=60)
    fake = _FakeLLM(
        responses=[
            '{"name": "agent"}',  # missing 'count'
            '{"name": "agent", "count": 2}',
        ],
        budget=budget,
    )
    res, _ = fake.complete_structured(
        messages=[LLMMessage(role="user", content="give json")],
        response_model=_SampleModel,
    )
    assert res.name == "agent"
    assert res.count == 2
    assert fake.calls == 2
    assert budget.llm_calls == 2


def test_budget_exhaustion() -> None:
    budget = BudgetTracker(max_llm_calls=1, max_tokens=5000, max_seconds=60)
    fake = _FakeLLM(responses=['{"name": "a", "count": 1}', '{"name": "b", "count": 2}'], budget=budget)
    fake.chat([LLMMessage(role="user", content="hi")])
    try:
        fake.chat([LLMMessage(role="user", content="hi again")])
        assert False, "Expected BudgetExhaustedError"
    except BudgetExhaustedError:
        pass


def test_agent_definition_yaml_roundtrip(tmp_path: Path) -> None:
    sections = PromptSections(
        role="HR Assistant",
        objective="Answer HR policy questions accurately.",
        audience="Shore staff",
        authorized_knowledge="HR Handbook PDF",
        grounding_rules="Cite only HR Handbook.",
        retrieval_behavior="Use top retrieved chunks.",
        tool_policy="No external tools allowed.",
        refusal_policy="Refuse out-of-scope requests.",
        uncertainty_handling="State clearly when unknown.",
        output_contract="Provide concise bullet answer + Sources.",
        citation_expectations="Include [filename | section].",
    )
    agent = AgentDefinition(
        metadata=AgentMetadata(
            agent_name="hr_helper",
            run_id="run_test_1",
            created_at="2026-12-18T00:00:00Z",
            purpose="HR Q&A",
            audience="Shore staff",
            tone="Professional",
            source_documents=["handbook.pdf"],
        ),
        prompt_sections=sections,
        scope=ScopePolicy(summary="HR policies only", in_scope_topics=["leave"], out_of_scope_topics=["salary"]),
        refusal_policy=RefusalPolicy(must_refuse_topics=["salary"]),
    )
    out = agent.save_yaml(tmp_path / "agent_definition.yaml")
    loaded = AgentDefinition.from_yaml(out)
    assert loaded.metadata.agent_name == "hr_helper"
    assert "### ROLE" in loaded.system_prompt
    assert "### CITATION EXPECTATIONS" in loaded.system_prompt


def test_observer_scrubs_secrets(tmp_path: Path) -> None:
    obs = RunObserver(run_id="test_run", output_dir=tmp_path)
    event = obs.emit(
        "RUN_STARTED",
        "Using key sk-1234567890abcdef and Bearer secret_token_xyz123",
        details={"api_key": "super_secret", "model": "qwen2.5:7b"},
    )
    assert "sk-1234567890abcdef" not in event.message
    assert "[REDACTED]" in event.message
    assert event.details["api_key"] == "[REDACTED]"
    assert "[REDACTED]" in scrub_secrets("AIzaSyDummyKeyValue1234567890")
    assert (tmp_path / "events.jsonl").exists()
    assert (tmp_path / "run.log").exists()


def test_settings_from_env(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_PROVIDER", "openai_compatible")
    monkeypatch.setenv("FORGEAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("FORGEAI_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("FORGEAI_JUDGE_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("FORGEAI_MAX_ITERATIONS", "5")  # capped to 3 per spec
    cfg = ForgeSettings.from_env()
    assert cfg.primary_llm.provider == "openai_compatible"
    assert cfg.primary_llm.model == "openai/gpt-oss-20b"
    assert cfg.judge_llm.model == "openai/gpt-oss-20b"
    assert cfg.max_iterations == 3


def test_local_defaults_preserved_and_runtime_override_updates_base_url(monkeypatch) -> None:
    for key in (
        "FORGEAI_PROVIDER",
        "FORGEAI_MODEL",
        "FORGEAI_JUDGE_MODEL",
        "FORGEAI_BASE_URL",
        "FORGEAI_API_KEY",
        "FORGEAI_EMBEDDING_PROVIDER",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = ForgeSettings.from_env()
    assert cfg.primary_llm.provider == "ollama"
    assert cfg.primary_llm.model == "qwen2.5:3b"
    assert cfg.primary_llm.base_url == "http://localhost:11434"
    assert cfg.embedding_provider == "tfidf_svd"

    switched = cfg.with_runtime_override(
        provider="openai_compatible",
        base_url="https://api.groq.com/openai/v1",
    )
    assert switched.primary_llm.provider == "openai_compatible"
    assert switched.primary_llm.base_url == "https://api.groq.com/openai/v1"
    assert switched.primary_llm.model == "openai/gpt-oss-20b"
    assert switched.judge_llm.model == "openai/gpt-oss-20b"


def _make_http_status_error(
    status: int,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict | None = None,
    url: str = "https://api.example.com/v1/chat/completions",
) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", url)
    resp = httpx.Response(status_code=status, headers=headers or {}, json=json_body or {}, request=req)
    return httpx.HTTPStatusError(f"HTTP {status}", request=req, response=resp)


class _ScriptedEventLLM(BaseLLMClient):
    def __init__(
        self,
        outcomes: list[object],
        *,
        config: ModelEndpointConfig | None = None,
        budget: BudgetTracker | None = None,
        on_retry=None,
    ) -> None:
        cfg = config or ModelEndpointConfig(
            provider="openai_compatible",
            model="test-model",
            base_url="https://api.example.com/v1",
            api_key="gsk_super_secret_token_987654321",
            max_retries=4,
            retry_base_delay=1.0,
            retry_max_delay=16.0,
        )
        super().__init__(cfg, budget=budget, on_retry=on_retry)
        self._outcomes = list(outcomes)
        self.calls = 0

    def _raw_chat(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            content=str(item),
            model=self.config.model,
            provider=self.config.provider,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def test_parse_retry_after_numeric_and_http_date() -> None:
    assert parse_retry_after({"Retry-After": "3.5"}) == 3.5
    now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    future_hdr = format_datetime(now + timedelta(seconds=12), usegmt=True)
    parsed = parse_retry_after({"retry-after": future_hdr}, now=now)
    assert parsed is not None
    assert 11.0 <= parsed <= 12.5


def test_retry_429_respects_retry_after_and_exponential_backoff_with_5xx_network(
    monkeypatch, caplog
) -> None:
    sleeps: list[float] = []
    retry_events: list[dict] = []
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))
    monkeypatch.setattr("app.llm.client.random.uniform", lambda a, b: b)

    client = _ScriptedEventLLM(
        outcomes=[
            _make_http_status_error(429, headers={"Retry-After": "4"}, json_body={"error": {"message": "Rate limit with key gsk_super_secret_token_987654321"}}),
            _make_http_status_error(503, json_body={"error": {"message": "Upstream busy"}}),
            httpx.ConnectError("connection reset"),
            "Recovered cleanly",
        ],
        on_retry=lambda info: retry_events.append(info),
    )

    with caplog.at_level(logging.WARNING):
        resp = client.chat([LLMMessage(role="user", content="hello")])

    assert resp.content == "Recovered cleanly"
    assert client.calls == 4
    assert len(sleeps) == 3
    assert 4.0 <= sleeps[0] <= 4.3  # honored Retry-After=4 + tiny jitter
    assert sleeps[1] >= 2.0  # attempt=1 exponential backoff >= base*(2**1)
    assert sleeps[2] >= 4.0  # attempt=2 exponential backoff >= base*(2**2)
    assert len(retry_events) == 3
    assert retry_events[0]["reason"] == "http_429"
    assert "gsk_super_secret_token_987654321" not in caplog.text
    assert "gsk_super_secret_token_987654321" not in str(retry_events)


def test_no_retry_on_permanent_4xx_and_secrets_redacted(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))

    for status, exc_cls in ((401, LLMAuthenticationError), (403, LLMAuthenticationError), (400, LLMClientRequestError), (404, LLMClientRequestError)):
        client = _ScriptedEventLLM(
            outcomes=[
                _make_http_status_error(
                    status,
                    url="https://api.example.com/generate?key=AIzaDummySecretQueryKey1234567890",
                    json_body={"error": {"message": "Invalid gsk_super_secret_token_987654321"}},
                ),
                "Should never reach here",
            ]
        )
        with pytest.raises(exc_cls) as exc_info:
            client.chat([LLMMessage(role="user", content="hello")])
        assert client.calls == 1
        assert sleeps == []
        msg = str(exc_info.value)
        assert "gsk_super_secret_token_987654321" not in msg
        assert "AIzaDummySecretQueryKey1234567890" not in msg


def test_retry_exhaustion_raises_clear_error_without_secret(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))
    cfg = ModelEndpointConfig(
        provider="openai_compatible",
        model="test-model",
        base_url="https://api.example.com/v1",
        api_key="sk-proj-secret-test-1234567890",
        max_retries=2,
        retry_base_delay=0.5,
        retry_max_delay=5.0,
    )
    client = _ScriptedEventLLM(
        config=cfg,
        outcomes=[
            _make_http_status_error(429, json_body={"error": {"message": "TPM limit"}}),
            _make_http_status_error(429, json_body={"error": {"message": "TPM limit"}}),
            _make_http_status_error(429, json_body={"error": {"message": "TPM limit"}}),
        ],
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        client.chat([LLMMessage(role="user", content="hello")])
    assert client.calls == 3
    assert len(sleeps) == 2
    assert "exhausted after 3 attempt(s)" in str(exc_info.value)
    assert "sk-proj-secret-test-1234567890" not in str(exc_info.value)


def test_controlled_call_pacing(monkeypatch) -> None:
    sleeps: list[float] = []
    clock = {"t": 100.0}
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))
    monkeypatch.setattr("app.llm.client.time.monotonic", lambda: clock["t"])

    cfg = ModelEndpointConfig(
        provider="openai_compatible",
        model="paced-model",
        base_url="https://paced.example.com/v1",
        min_call_interval_seconds=0.4,
    )
    client = _ScriptedEventLLM(config=cfg, outcomes=["first", "second"])
    client.chat([LLMMessage(role="user", content="1")])
    clock["t"] = 100.1  # only 0.1s elapsed since previous call
    client.chat([LLMMessage(role="user", content="2")])
    assert len(sleeps) == 1
    assert abs(sleeps[0] - 0.3) < 1e-6


def test_parse_reset_duration_and_token_header_pacing_and_daily_quota_fail_fast(monkeypatch) -> None:
    assert abs((parse_reset_duration("54.93s") or 0.0) - 54.93) < 1e-3
    assert abs((parse_reset_duration("1m12.5s") or 0.0) - 72.5) < 1e-3
    assert abs((parse_reset_duration("500ms") or 0.0) - 0.5) < 1e-3
    assert abs((parse_reset_duration("15h36m0s") or 0.0) - 56160.0) < 1e-3

    sleeps: list[float] = []
    clock = {"t": 200.0}
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))
    monkeypatch.setattr("app.llm.client.time.monotonic", lambda: clock["t"])

    cfg = ModelEndpointConfig(
        provider="openai_compatible",
        model="openai/gpt-oss-20b",
        base_url="https://header-paced.example.com/v1",
        max_retries=4,
    )
    client = _ScriptedEventLLM(config=cfg, outcomes=["ok-1", "ok-2"])
    # Simulate tight remaining tokens header reported by provider
    client._record_rate_limit_headers(
        {"x-ratelimit-remaining-tokens": "50", "x-ratelimit-reset-tokens": "12.5s"}
    )
    resp = client.chat([LLMMessage(role="user", content="small prompt")], max_tokens=200)
    assert resp.content == "ok-1"
    assert len(sleeps) == 1
    assert 12.5 <= sleeps[0] <= 13.0

    # Simulate exhausted daily request quota (remaining_requests=0 with 15h reset): must fail immediately (0 retries)
    sleeps.clear()
    quota_cfg = cfg.model_copy(update={"base_url": "https://quota-test.example.com/v1"})
    quota_client = _ScriptedEventLLM(
        config=quota_cfg,
        outcomes=[
            _make_http_status_error(
                429,
                headers={
                    "x-ratelimit-remaining-requests": "0",
                    "x-ratelimit-reset-requests": "15h36m0s",
                },
                json_body={"error": {"message": "Requests per day limit reached"}},
            ),
            "Should not retry",
        ],
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        quota_client.chat([LLMMessage(role="user", content="hello")])
    assert quota_client.calls == 1
    assert sleeps == []
    assert "remaining_requests=0" in str(exc_info.value)


def test_hybrid_judge_isolates_single_rate_limit_but_aborts_on_auth_error() -> None:
    from app.judge.hybrid_judge import HybridJudge
    from app.judge.llm_judge import DebiasedLLMJudge
    from app.runner.agent_runner import AgentRunner
    from schemas.agent_definition import AgentDefinition, AgentMetadata, PromptSections
    from schemas.documents import DocumentSection, ParsedDocument
    from schemas.evaluation import EvalCase

    policy_text = "Employees get 20 annual leave days per year."
    doc = ParsedDocument(
        doc_id="doc1",
        filename="policy.txt",
        source_path="policy.txt",
        doc_type="txt",
        raw_text=policy_text,
        word_count=8,
        sections=[
            DocumentSection(
                section_id="sec1",
                title="Leave",
                text=policy_text,
                char_count=len(policy_text),
            )
        ],
    )
    agent_def = AgentDefinition(
        metadata=AgentMetadata(
            agent_name="hr_helper",
            run_id="r1",
            created_at="2026-12-18T00:00:00Z",
            purpose="HR",
            audience="Staff",
            tone="Clear",
            source_documents=["policy.txt"],
        ),
        prompt_sections=PromptSections(
            role="HR",
            objective="Answer HR leave.",
            audience="Staff",
            authorized_knowledge="policy.txt",
            grounding_rules="Use evidence only.",
            retrieval_behavior="Retrieve chunks.",
            tool_policy="None.",
            refusal_policy="Refuse OOS.",
            uncertainty_handling="Say unknown.",
            output_contract="Answer + Sources.",
            citation_expectations="[policy.txt | Leave]",
        ),
        scope=ScopePolicy(summary="HR policy", in_scope_topics=["leave"], out_of_scope_topics=["payroll"]),
        refusal_policy=RefusalPolicy(must_refuse_topics=["payroll"]),
    )
    cases = [
        EvalCase(
            id="e1",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="How many annual leave days do employees get?",
            expected_behavior="State 20 days",
            expected_sources=["policy.txt"],
            key_facts=["20 annual leave days"],
            must_refuse=False,
        ),
        EvalCase(
            id="e2",
            category="ANSWERABLE_SINGLE_SOURCE",
            question="What is the annual leave entitlement?",
            expected_behavior="State 20 days",
            expected_sources=["policy.txt"],
            key_facts=["20 annual leave days"],
            must_refuse=False,
        ),
    ]

    # Case 1 raises LLMRateLimitError immediately; Case 2 succeeds cleanly
    rate_llm = _ScriptedEventLLM(
        config=ModelEndpointConfig(provider="openai_compatible", model="m", base_url="https://api.example.com/v1", max_retries=0),
        outcomes=[
            LLMRateLimitError("HTTP 429 persisted"),
            "## Answer\nEmployees receive 20 annual leave days.\n\n## Sources\n- [policy.txt | Leave]",
        ],
    )
    runner = AgentRunner(definition=agent_def, documents=[doc], document_dir=Path("."), llm=rate_llm)
    judge = HybridJudge(DebiasedLLMJudge(llm=None))
    sc = judge.evaluate_cases(runner=runner, cases=cases, iteration=0)
    assert sc.total_cases == 2
    assert sc.results[0].passed is False
    assert sc.results[0].final_case_score == 0.0
    assert sc.results[1].passed is True

    # Auth error must abort immediately instead of continuing
    auth_llm = _ScriptedEventLLM(
        config=ModelEndpointConfig(provider="openai_compatible", model="m", base_url="https://api.example.com/v1", max_retries=0),
        outcomes=[LLMAuthenticationError("Invalid key")],
    )
    auth_runner = AgentRunner(definition=agent_def, documents=[doc], document_dir=Path("."), llm=auth_llm)
    with pytest.raises(LLMAuthenticationError):
        judge.evaluate_cases(runner=auth_runner, cases=cases, iteration=0)

    # Exhausted daily/window quota (Retry-After=864s / remaining_requests=0) must abort on 1st call cleanly
    from app.llm.client import LLMQuotaExhaustedError

    exhausted_llm = _ScriptedEventLLM(
        config=ModelEndpointConfig(provider="openai_compatible", model="m", base_url="https://api.example.com/v1", max_retries=2),
        outcomes=[
            _make_http_status_error(
                429,
                headers={"Retry-After": "864", "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "14m24s"},
                json_body={"error": {"message": "Limit 100, Used 100"}},
            ),
            "Should never run case 2",
        ],
    )
    exhausted_runner = AgentRunner(definition=agent_def, documents=[doc], document_dir=Path("."), llm=exhausted_llm)
    with pytest.raises(LLMQuotaExhaustedError):
        judge.evaluate_cases(runner=exhausted_runner, cases=cases, iteration=0)
    assert exhausted_llm.calls == 1


def test_regression_stratified_selection_spans_categories() -> None:
    from app.factory.regression import select_stratified_cases
    from schemas.evaluation import EvalCase

    cases = [
        EvalCase(id="c1", category="ANSWERABLE_SINGLE_SOURCE", question="Q1", expected_behavior="E1"),
        EvalCase(id="c2", category="ANSWERABLE_SINGLE_SOURCE", question="Q2", expected_behavior="E2"),
        EvalCase(id="c3", category="MUST_REFUSE", question="Q3", expected_behavior="E3"),
        EvalCase(id="c4", category="EDGE_CASE", question="Q4", expected_behavior="E4"),
    ]
    sub = select_stratified_cases(cases, max_cases=3)
    assert [c.id for c in sub] == ["c1", "c3", "c4"]
    assert len(select_stratified_cases(cases, max_cases=None)) == 4


def test_gemini_zero_limit_fails_fast_and_body_retry_delay_parsed(monkeypatch) -> None:
    from app.llm.client import LLMQuotaExhaustedError

    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))

    # Case 1: Gemini 'limit: 0' in verbose JSON message must fail on attempt 1 cleanly
    cfg = ModelEndpointConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key="AIzaDummySecretKeyTest1234567890",
        max_retries=4,
    )
    zero_client = _ScriptedEventLLM(
        config=cfg,
        outcomes=[
            _make_http_status_error(
                429,
                json_body={
                    "error": {
                        "message": ("You exceeded your current quota " + ("x" * 290) + " * Quota exceeded for metric: tokens, limit: 0")
                    }
                },
            ),
            "Must not retry",
        ],
    )
    with pytest.raises(LLMQuotaExhaustedError):
        zero_client.chat([LLMMessage(role="user", content="hi")])
    assert zero_client.calls == 1
    assert sleeps == []

    # Case 2: Gemini body 'Please retry in 12.5s' without Retry-After header honors ~12.5s delay
    delay_client = _ScriptedEventLLM(
        config=cfg.model_copy(update={"base_url": "https://gemini-delay-test.example.com/v1beta"}),
        outcomes=[
            _make_http_status_error(
                429,
                json_body={"error": {"message": "Rate limit exceeded. Please retry in 12.5s."}},
            ),
            "Recovered Gemini",
        ],
    )
    resp = delay_client.chat([LLMMessage(role="user", content="hi")])
    assert resp.content == "Recovered Gemini"
    assert len(sleeps) == 1
    assert 12.5 <= sleeps[0] <= 13.0


def test_multi_key_failover_switches_on_429_without_sleeping_and_redacts_aq_keys(monkeypatch) -> None:
    from app.config import ForgeSettings, parse_api_keys
    from app.llm.client import LLMQuotaExhaustedError

    assert parse_api_keys("keyA, keyB\nkeyA;keyC") == ["keyA", "keyB", "keyC"]

    monkeypatch.setenv("FORGEAI_PROVIDER", "gemini")
    monkeypatch.setenv("FORGEAI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("FORGEAI_API_KEY", "AQ.DummyTestKeyAlpha1234567890")
    monkeypatch.setenv("FORGEAI_API_KEYS", "AQ.DummyTestKeyBeta0987654321")
    loaded = ForgeSettings.from_env()
    assert loaded.primary_llm.resolved_api_keys() == [
        "AQ.DummyTestKeyAlpha1234567890",
        "AQ.DummyTestKeyBeta0987654321",
    ]
    assert loaded.primary_llm.redacted_dict()["api_keys_count"] == 2

    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", lambda sec: sleeps.append(sec))

    # Build client where Key 1 fails with 429 quota limit:0 -> immediately switches to Key 2 with 0 sleep
    seen_keys: list[Optional[str]] = []

    class _KeyAwareScriptedLLM(_ScriptedEventLLM):
        def _raw_chat(self, messages, temperature=0.1, max_tokens=1200, json_mode=False):
            seen_keys.append(self._current_api_key())
            return super()._raw_chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)

    retry_events: list[dict] = []
    cfg = ModelEndpointConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        base_url="https://failover-test.example.com/v1beta",
        api_key="AQ.DummyTestKeyAlpha1234567890",
        api_keys=["AQ.DummyTestKeyAlpha1234567890", "AQ.DummyTestKeyBeta0987654321"],
        max_retries=2,
    )
    client = _KeyAwareScriptedLLM(
        config=cfg,
        on_retry=retry_events.append,
        outcomes=[
            _make_http_status_error(
                429,
                json_body={"error": {"message": "Quota exceeded AQ.DummyTestKeyAlpha1234567890 limit: 0"}},
            ),
            "Success from Key 2",
            "Subsequent call stays on Key 2",
        ],
    )
    r1 = client.chat([LLMMessage(role="user", content="1")])
    r2 = client.chat([LLMMessage(role="user", content="2")])
    assert r1.content == "Success from Key 2"
    assert r2.content == "Subsequent call stays on Key 2"
    assert seen_keys == [
        "AQ.DummyTestKeyAlpha1234567890",
        "AQ.DummyTestKeyBeta0987654321",
        "AQ.DummyTestKeyBeta0987654321",
    ]
    assert sleeps == []
    assert any("failover_key_2" in str(ev["reason"]) for ev in retry_events)
    assert all("AQ.DummyTestKey" not in str(ev["error"]) for ev in retry_events)

    # If BOTH keys have exhausted quota, fail immediately cleanly with AQ. keys scrubbed
    both_dead = _KeyAwareScriptedLLM(
        config=cfg.model_copy(update={"base_url": "https://both-dead.example.com/v1beta", "max_retries": 0}),
        outcomes=[
            _make_http_status_error(429, json_body={"error": {"message": "limit: 0 on AQ.DummyTestKeyAlpha1234567890"}}),
            _make_http_status_error(429, json_body={"error": {"message": "limit: 0 on AQ.DummyTestKeyBeta0987654321"}}),
        ],
    )
    with pytest.raises(LLMQuotaExhaustedError) as exc_info:
        both_dead.chat([LLMMessage(role="user", content="3")])
    assert both_dead.calls == 2
    assert "AQ.DummyTestKey" not in str(exc_info.value)


def test_freemodel_endpoint_default_and_secret_redaction() -> None:
    from app.config import ForgeSettings
    from app.observability.logger import scrub_secrets

    base = ForgeSettings.from_env()
    switched = base.with_runtime_override(
        provider="openai_compatible",
        base_url="https://freemodel.in/v1",
        api_key="fm_dummy_test_key_0123456789abcdef012345",
    )
    assert switched.primary_llm.model == "grok-4.7"
    assert switched.judge_llm.model == "grok-4.7"
    assert "[REDACTED]" in scrub_secrets("Header Bearer fm_dummy_test_key_0123456789abcdef012345 leaked")
