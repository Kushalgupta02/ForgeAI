"""Headless Streamlit UI integration tests using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from streamlit.testing.v1 import AppTest


def _import_app_module():
    spec = importlib.util.spec_from_file_location("forge_ui_app", Path(__file__).resolve().parent.parent / "app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_artifact_bundle_loader_handles_committed_demos() -> None:
    ui_mod = _import_app_module()
    root = Path(__file__).resolve().parent.parent
    for demo_name in ("demo_hr", "demo_procurement"):
        demo_dir = root / "artifacts" / demo_name
        bundle = ui_mod._load_artifact_bundle(demo_dir)
        assert bundle.get("agent_def") is not None
        assert bundle.get("groundability") is not None
        assert bundle.get("tool_selection") is not None
        assert bundle.get("eval_suite") is not None
        assert len(bundle.get("scorecards") or []) >= 1
        assert bundle.get("report") is not None


def test_streamlit_ui_renders_all_modes_without_exceptions() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Build an AI Agent" in h.value for h in at.header)

    # Switch sidebar radio to Demo & Artifact Explorer (default loads first demo)
    at.sidebar.radio[0].set_value("Demo & Artifact Explorer").run()
    assert not at.exception
    assert any("Demo & Saved Artifact Explorer" in h.value for h in at.header)
    assert len(at.metric) >= 7  # 7 KPI cards rendered for selected demo

    # Select demo_procurement as well if multiple runs exist
    if len(at.selectbox) >= 1 and len(at.selectbox[0].options) >= 2:
        at.selectbox[0].set_value(at.selectbox[0].options[1]).run()
        assert not at.exception
        assert len(at.metric) >= 7

    # Switch sidebar radio to Regression Mode and verify default doc path updates per baseline
    at.sidebar.radio[0].set_value("Regression Mode").run()
    assert not at.exception
    assert any("Regression Mode" in h.value for h in at.header)
    hr_path_vals = [ti.value for ti in at.text_input if "Updated Documents" in ti.label]
    assert hr_path_vals and "demo_hr" in hr_path_vals[0]

    proc_opts = [o for o in at.selectbox[0].options if "demo_procurement" in str(o)]
    if proc_opts:
        at.selectbox[0].set_value(proc_opts[0]).run()
        assert not at.exception
        proc_path_vals = [ti.value for ti in at.text_input if "Updated Documents" in ti.label]
        assert proc_path_vals and "demo_procurement" in proc_path_vals[0]


def test_runtime_override_does_not_mutate_env() -> None:
    from app.config import ForgeSettings

    base = ForgeSettings.from_env()
    overridden = base.with_runtime_override(
        provider="openai_compatible",
        model="openai/gpt-oss-20b",
        base_url="https://api.groq.com/openai/v1",
        api_key="dummy-session-key",
    )
    assert overridden.primary_llm.provider == "openai_compatible"
    assert overridden.primary_llm.model == "openai/gpt-oss-20b"
    assert overridden.judge_llm.model == "openai/gpt-oss-20b"
    assert overridden.judge_llm.api_key == "dummy-session-key"
    assert base.primary_llm.api_key != "dummy-session-key"


def test_active_model_config_displays_gpt_oss_in_ui(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_PROVIDER", "openai_compatible")
    monkeypatch.setenv("FORGEAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("FORGEAI_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("FORGEAI_JUDGE_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("FORGEAI_EMBEDDING_PROVIDER", "tfidf_svd")

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    captions = [c.value for c in at.sidebar.caption]
    assert any("openai_compatible" in c for c in captions)
    assert any("Model:" in c and "openai/gpt-oss-20b" in c for c in captions)
    assert any("Judge:" in c and "openai/gpt-oss-20b" in c for c in captions)
