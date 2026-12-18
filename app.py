"""ForgeAI Web UI — From Brief to Battle-Tested Agent."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from app.config import ForgeSettings
from app.factory.orchestrator import FactoryOrchestrator, IntakeContext
from app.factory.regression import run_regression_check
from app.llm.client import LLMQuotaExhaustedError
from app.observability.logger import generate_run_id
from app.reporting.report_generator import render_report_markdown
from app.runner.agent_runner import AgentRunner
from schemas.agent_definition import AgentDefinition
from schemas.documents import DocumentCapabilityMap
from schemas.evaluation import EvalSuite, IterationScorecard
from schemas.groundability import GroundabilityReport
from schemas.optimization import OptimizationHistory
from schemas.reporting import FactoryReport, PromptTournamentResult
from schemas.requirements import RequirementsSpec
from schemas.tools import ToolSelectionReport

st.set_page_config(
    page_title="ForgeAI — From Brief to Battle-Tested Agent",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
.forge-badge {
    display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; background: #E2E8F0; color: #0F172A;
}
.forge-ok { background: #DCFCE7; color: #166534; }
.forge-warn { background: #FEF3C7; color: #92400E; }
.forge-err { background: #FEE2E2; color: #991B1B; }
</style>
""",
    unsafe_allow_html=True,
)


def _load_json_if_exists(path: Path) -> Optional[Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_artifact_bundle(artifact_dir: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = {"dir": artifact_dir}
    if (artifact_dir / "agent_definition.yaml").exists():
        bundle["agent_def"] = AgentDefinition.from_yaml(artifact_dir / "agent_definition.yaml")
    if (artifact_dir / "requirements.json").exists():
        bundle["requirements"] = RequirementsSpec.model_validate_json(
            (artifact_dir / "requirements.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "document_capability_map.json").exists():
        bundle["capability_map"] = DocumentCapabilityMap.model_validate_json(
            (artifact_dir / "document_capability_map.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "groundability_report.json").exists():
        bundle["groundability"] = GroundabilityReport.model_validate_json(
            (artifact_dir / "groundability_report.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "tool_selection.json").exists():
        bundle["tool_selection"] = ToolSelectionReport.model_validate_json(
            (artifact_dir / "tool_selection.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "eval_suite.json").exists():
        bundle["eval_suite"] = EvalSuite.model_validate_json(
            (artifact_dir / "eval_suite.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "iteration_logs.json").exists():
        bundle["opt_history"] = OptimizationHistory.model_validate_json(
            (artifact_dir / "iteration_logs.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "prompt_tournament.json").exists():
        bundle["tournament"] = PromptTournamentResult.model_validate_json(
            (artifact_dir / "prompt_tournament.json").read_text(encoding="utf-8")
        )
    if (artifact_dir / "final_report.json").exists():
        bundle["report"] = FactoryReport.model_validate_json(
            (artifact_dir / "final_report.json").read_text(encoding="utf-8")
        )

    scorecards: list[IterationScorecard] = []
    for p in sorted(artifact_dir.glob("eval_results_iter_*.json")):
        scorecards.append(IterationScorecard.model_validate_json(p.read_text(encoding="utf-8")))
    bundle["scorecards"] = scorecards
    bundle["report_md"] = (
        (artifact_dir / "final_report.md").read_text(encoding="utf-8")
        if (artifact_dir / "final_report.md").exists()
        else ""
    )
    bundle["events"] = (
        [json.loads(line) for line in (artifact_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if (artifact_dir / "events.jsonl").exists()
        else []
    )
    return bundle


def _render_results_dashboard(bundle: dict[str, Any], settings: ForgeSettings) -> None:
    agent_def: Optional[AgentDefinition] = bundle.get("agent_def")
    scorecards: list[IterationScorecard] = bundle.get("scorecards") or []
    report: Optional[FactoryReport] = bundle.get("report")
    groundability: Optional[GroundabilityReport] = bundle.get("groundability")
    tool_sel: Optional[ToolSelectionReport] = bundle.get("tool_selection")
    opt_hist: Optional[OptimizationHistory] = bundle.get("opt_history")
    cap_map: Optional[DocumentCapabilityMap] = bundle.get("capability_map")
    eval_suite: Optional[EvalSuite] = bundle.get("eval_suite")
    tournament: Optional[PromptTournamentResult] = bundle.get("tournament")

    if not agent_def or not scorecards:
        st.warning("Selected directory does not contain complete ForgeAI artifacts yet.")
        return

    final_sc = scorecards[-1]
    initial_sc = scorecards[0]
    delta_score = final_sc.overall_score - initial_sc.overall_score

    st.subheader(f"Results Dashboard — `{agent_def.metadata.agent_name}`")
    r1 = st.columns(4)
    r1[0].metric("Final Score", f"{final_sc.overall_score:.1%}", f"{delta_score:+.1%}" if len(scorecards) > 1 else None)
    r1[1].metric("Groundedness", f"{final_sc.groundedness:.1%}")
    r1[2].metric("Correctness", f"{final_sc.correctness:.1%}")
    r1[3].metric("Refusal Accuracy", f"{final_sc.refusal_accuracy:.1%}")

    r2 = st.columns(3)
    r2[0].metric("Tests Passed", f"{final_sc.passed_cases}/{final_sc.total_cases}")
    r2[1].metric("Iterations", str(opt_hist.iterations_executed if opt_hist else 0))
    r2[2].metric("Avg Latency", f"{final_sc.avg_latency_ms:.0f} ms")

    tabs = st.tabs([
        "Quality Report",
        "Evaluation Lab",
        "Optimization Timeline",
        "Groundability Matrix",
        "Tool Decisions",
        "Agent Blueprint",
        "Artifacts & Logs",
        "Agent Playground",
    ])

    with tabs[0]:
        report_md_text = bundle.get("report_md") or (render_report_markdown(report) if report else "")
        if report_md_text:
            st.download_button(
                "Download Quality Report (final_report.md)",
                data=report_md_text,
                file_name=f"{agent_def.metadata.agent_name}_report.md",
                mime="text/markdown",
            )
            st.markdown(report_md_text)

    with tabs[1]:
        st.markdown("#### Evaluation Summary by Category")
        cat_rows = [c.model_dump() for c in final_sc.by_category]
        if cat_rows:
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

        if eval_suite:
            st.caption(
                f"Auto-generated `{len(eval_suite.cases)}` validated cases from source documents "
                f"(rejected `{eval_suite.rejected_candidates_count}` untraceable/duplicate candidates)."
            )

        if tournament and tournament.candidates:
            st.markdown("#### Prompt Tournament")
            st.info(tournament.selection_rationale)
            st.dataframe(
                pd.DataFrame([c.model_dump(exclude={"prompt_sections_override"}) for c in tournament.candidates]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### Per-Case Judge Verdicts & Diagnostics")
        for res in final_sc.results:
            badge = "PASS" if res.passed else "FAIL"
            with st.expander(f"[{badge}] {res.case_id} ({res.category}) — Score {res.final_case_score:.2f}: {res.question}"):
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.markdown("**Agent Answer:**")
                    st.write(res.agent_answer)
                    st.markdown("**Judge Reasoning:**")
                    st.write(res.judge.reasoning)
                    if res.failure_reasons:
                        st.error("Failure Reasons: " + " | ".join(res.failure_reasons))
                with c2:
                    st.json({
                        "groundedness": res.judge.groundedness_score,
                        "correctness": res.judge.correctness_score,
                        "refusal_acc": res.judge.refusal_appropriateness_score,
                        "citation_validity": res.deterministic.citation_validity_score,
                        "key_fact_lexical": res.deterministic.key_fact_lexical_coverage,
                        "retrieved_sources": res.retrieved_sources,
                        "tools_called": res.tools_called,
                        "unsupported_claims": res.judge.unsupported_claims,
                    })

    with tabs[2]:
        st.markdown("#### Score Trajectory Across Iterations")
        traj_df = pd.DataFrame([
            {
                "Iteration": sc.iteration,
                "Overall Score": sc.overall_score,
                "Pass Rate": sc.pass_rate,
                "Groundedness": sc.groundedness,
                "Correctness": sc.correctness,
                "Refusal Acc": sc.refusal_accuracy,
            }
            for sc in scorecards
        ])
        st.dataframe(traj_df, use_container_width=True, hide_index=True)

        if opt_hist:
            st.info(f"Stop Reason: {opt_hist.stop_reason}")
            for rec in opt_hist.records:
                st.markdown(f"**Iteration {rec.iteration}** — Failure Counts: `{rec.failure_counts}`")
                for p in rec.patches_applied:
                    with st.expander(f"Patch {p.patch_id}: `{p.component_changed}` ({p.failure_categories})"):
                        st.write(f"**Diagnosis:** {p.diagnosis}")
                        st.write(f"**Reason:** {p.reason}")
                        st.write(f"**Addressed Failures:** {p.failure_ids}")
                        col_b, col_a = st.columns(2)
                        col_b.text_area("Before", str(p.before_value), height=120, disabled=True, key=f"b_{p.patch_id}")
                        col_a.text_area("After", str(p.after_value), height=120, disabled=True, key=f"a_{p.patch_id}")
                if rec.regression_delta:
                    rd = rec.regression_delta
                    st.caption(
                        f"Regression Audit: Score {rd.score_before:.3f} -> {rd.score_after:.3f} ({rd.score_delta:+.3f}) | "
                        f"Fixed: {len(rd.newly_fixed_ids)} | Regressed: {len(rd.regressed_ids)} | Still Failing: {len(rd.still_failing_ids)}"
                    )

    with tabs[3]:
        if cap_map:
            st.markdown("#### Knowledge Coverage (Document Capability Map)")
            st.write(cap_map.corpus_summary)
            st.dataframe(
                pd.DataFrame([
                    {
                        "Document": d.filename,
                        "Type": d.doc_type,
                        "Words": d.word_count,
                        "Topics": ", ".join(d.major_topics[:5]),
                        "Tabular": d.is_tabular,
                    }
                    for d in cap_map.documents
                ]),
                use_container_width=True,
                hide_index=True,
            )
        if groundability:
            st.markdown(f"#### Groundability Matrix (`{groundability.overall_status}` — {groundability.overall_groundability_score:.2f})")
            st.dataframe(
                pd.DataFrame([a.model_dump() for a in groundability.assessments]),
                use_container_width=True,
                hide_index=True,
            )

    with tabs[4]:
        if tool_sel:
            st.markdown("#### Tool Selection Rationale")
            st.write(f"**Selected Tools:** `{tool_sel.selected_tools}`")
            st.write(f"**Rejected Tools:** `{tool_sel.rejected_tools}`")
            st.dataframe(
                pd.DataFrame([d.model_dump() for d in tool_sel.decisions]),
                use_container_width=True,
                hide_index=True,
            )

    with tabs[5]:
        st.markdown("#### Declarative Agent Blueprint (`agent_definition.yaml`)")
        yaml_str = agent_def.to_yaml()
        st.download_button(
            "Download agent_definition.yaml",
            data=yaml_str,
            file_name=f"{agent_def.metadata.agent_name}.yaml",
            mime="text/yaml",
        )
        st.code(yaml_str, language="yaml")

    with tabs[6]:
        st.markdown("#### Run Observability & Persisted Files")
        art_dir: Path = bundle["dir"]
        files = sorted(p.name for p in art_dir.iterdir() if p.is_file())
        st.write(f"Artifact directory: `{art_dir}`")
        st.write("Committed / generated files:", files)
        if bundle.get("events"):
            st.dataframe(pd.DataFrame(bundle["events"]), use_container_width=True, hide_index=True)

    with tabs[7]:
        st.markdown("#### Agent Playground (Generic Runner)")
        st.caption(
            f"Loaded via `AgentRunner.load()` | Docs: `{agent_def.metadata.document_dir}` | "
            f"Authorized Tools: `{agent_def.tool_config.selected_tools or ['retrieval-only']}`"
        )
        doc_override = st.text_input(
            "Document Directory",
            value=agent_def.metadata.document_dir,
            key=f"doc_dir_{agent_def.metadata.run_id}",
        )
        chat_key = f"chat_hist_{agent_def.metadata.run_id}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        for msg in st.session_state[chat_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    with st.expander("Retrieval & Tool Diagnostics"):
                        st.json(msg["meta"])

        user_q = st.chat_input("Ask the generated agent a question...")
        if user_q:
            st.session_state[chat_key].append({"role": "user", "content": user_q})
            try:
                resolved_docs = Path(doc_override)
                if not resolved_docs.exists() and (settings.project_root / doc_override).exists():
                    resolved_docs = settings.project_root / doc_override
                with st.spinner("Retrieving evidence and generating grounded response..."):
                    runner = AgentRunner.load(
                        agent_definition=agent_def,
                        document_dir=resolved_docs,
                        settings=settings,
                    )
                    turn = runner.ask(user_q)
                meta = {
                    "retrieved_sources": turn.retrieval.source_filenames,
                    "chunk_ids": turn.retrieval.chunk_ids,
                    "top_hits": [
                        {
                            "source": h.chunk.filename,
                            "section": h.chunk.section_title,
                            "rerank_score": h.rerank_score,
                            "bm25": h.bm25_score,
                            "dense": h.dense_score,
                        }
                        for h in turn.retrieval.hits
                    ],
                    "tools_called": [
                        {"tool": t.tool_name, "args": t.arguments, "success": t.success, "output": t.output}
                        for t in turn.tool_calls
                    ],
                    "latency_ms": turn.latency_ms,
                }
                st.session_state[chat_key].append({"role": "assistant", "content": turn.answer, "meta": meta})
                st.rerun()
            except Exception as exc:
                st.error(
                    f"Unable to run live inference with `{settings.primary_llm.provider}:{settings.primary_llm.model}`: {exc}. "
                    "Verify your configured provider endpoint/API key in the sidebar or environment."
                )


def _resolve_doc_dir(raw_path: str | Path, project_root: Path) -> Path:
    p = Path(raw_path)
    if p.exists() or p.is_absolute():
        return p
    candidate = project_root / p
    return candidate if candidate.exists() else p


def _default_regression_docs_dir(base_dir: Path, settings: ForgeSettings) -> Path:
    """Derive a matching updated-docs folder for the chosen baseline run."""
    doc_dir_path = settings.project_root / "demos" / "demo_hr" / "docs"
    yaml_path = base_dir / "agent_definition.yaml"
    if yaml_path.exists():
        try:
            agent_def = AgentDefinition.from_yaml(yaml_path)
            raw_doc_dir = agent_def.metadata.document_dir
            if raw_doc_dir:
                resolved = _resolve_doc_dir(raw_doc_dir, settings.project_root)
                v2_candidate = resolved.parent / f"{resolved.name}_v2"
                doc_dir_path = v2_candidate if v2_candidate.is_dir() else resolved
        except Exception:
            pass
    return doc_dir_path


def main() -> None:
    base_settings = ForgeSettings.from_env()
    is_cloud_env = bool(
        os.environ.get("PORT")
        or os.environ.get("RENDER")
        or os.environ.get("SPACE_ID")
        or os.environ.get("STREAMLIT_SHARING_MODE")
        or os.environ.get("STREAMLIT_RUNTIME_ENV")
        or os.environ.get("HOME") == "/home/adminuser"
    )

    with st.sidebar:
        st.title("⚒️ ForgeAI")
        st.caption("From Brief to Battle-Tested Agent")
        nav = st.radio(
            "Workspace Mode",
            ["New Factory Run", "Demo & Artifact Explorer", "Regression Mode"],
        )
        st.divider()

        with st.expander("Model Runtime Override (Session Only)", expanded=False):
            ov_provider = st.selectbox(
                "Provider",
                ["(Use Server Default)", "openai_compatible", "gemini", "anthropic", "ollama"],
                index=0,
            )
            ov_model = st.text_input("Model Name", value="", placeholder="e.g. openai/gpt-oss-20b or qwen2.5:3b")
            ov_base = st.text_input("Base URL (optional)", value="", placeholder="e.g. https://api.groq.com/openai/v1")
            ov_key = st.text_input(
                "API Key(s) (session-only, comma-separated for failover)",
                value="",
                type="password",
            )

        settings = base_settings.with_runtime_override(
            provider=None if ov_provider == "(Use Server Default)" else ov_provider,
            model=ov_model or None,
            base_url=ov_base or None,
            api_key=ov_key or None,
        )

        st.markdown("**Active Model Config**")
        st.caption(f"Provider: `{settings.primary_llm.provider}`")
        st.caption(f"Model: `{settings.primary_llm.model}`")
        st.caption(f"Judge: `{settings.judge_llm.model}`")
        if hasattr(settings.primary_llm, "resolved_api_keys"):
            configured_keys = settings.primary_llm.resolved_api_keys()
        else:
            configured_keys = [
                part.strip()
                for part in str(settings.primary_llm.api_key or "").replace(";", ",").replace("\n", ",").split(",")
                if part.strip()
            ]
        if len(configured_keys) > 1:
            key_status = f"Configured ({len(configured_keys)} keys failover)"
        elif configured_keys:
            key_status = "Configured"
        elif settings.primary_llm.provider == "ollama":
            key_status = "Local Ollama"
        else:
            key_status = "Missing API Key"
        st.caption(f"Credentials: `{key_status}`")
        st.caption(f"Max Iterations: `{settings.max_iterations}` | Target: `{settings.target_score:.0%}`")
        if is_cloud_env and settings.primary_llm.provider == "ollama":
            st.warning(
                "Cloud deployment detected with Ollama default. Set `FORGEAI_PROVIDER` + `FORGEAI_API_KEY` in platform secrets, "
                "or enter a session key above to run live factories. Demo Explorer works immediately with committed artifacts."
            )

    if nav == "Demo & Artifact Explorer":
        st.header("Demo & Saved Artifact Explorer")
        art_root = settings.artifacts_root
        candidates: list[Path] = []
        if art_root.exists():
            for p in sorted(art_root.iterdir()):
                if p.is_dir() and (p / "agent_definition.yaml").exists():
                    candidates.append(p)
            runs_dir = art_root / "runs"
            if runs_dir.exists():
                for p in sorted(runs_dir.iterdir()):
                    if p.is_dir() and (p / "agent_definition.yaml").exists():
                        candidates.append(p)

        if not candidates:
            st.info("No saved factory runs found in `artifacts/` yet. Start a New Factory Run or run `scripts/run_demos.py`.")
            return

        selected = st.selectbox(
            "Select Factory Run",
            options=candidates,
            format_func=lambda p: f"{p.parent.name}/{p.name}" if p.parent.name == "runs" else p.name,
        )
        bundle = _load_artifact_bundle(selected)
        _render_results_dashboard(bundle, settings)
        return

    if nav == "Regression Mode":
        st.header("Regression Mode — Document Revision Impact Audit")
        st.write("Compare an existing baseline agent + eval suite against updated source documents.")
        art_root = settings.artifacts_root
        baselines: list[Path] = []
        if art_root.exists():
            baselines = [p for p in sorted(art_root.iterdir()) if p.is_dir() and (p / "eval_suite.json").exists()]
            runs_dir = art_root / "runs"
            if runs_dir.exists():
                baselines.extend(
                    p for p in sorted(runs_dir.iterdir()) if p.is_dir() and (p / "eval_suite.json").exists()
                )
        if not baselines:
            st.info("Run at least one Factory Run first so a baseline `eval_suite.json` exists.")
            return

        base_dir = st.selectbox(
            "Baseline Run",
            options=baselines,
            format_func=lambda p: f"{p.parent.name}/{p.name}" if p.parent.name == "runs" else p.name,
        )
        default_upd = _default_regression_docs_dir(base_dir, settings)
        upd_dir = st.text_input(
            "Updated Documents Folder Path",
            value=str(default_upd),
            key=f"reg_upd_dir_{base_dir.parent.name}_{base_dir.name}",
        )

        suite_cases_count = 0
        try:
            suite_cases_count = len(
                EvalSuite.model_validate_json((base_dir / "eval_suite.json").read_text(encoding="utf-8")).cases
            )
        except Exception:
            pass

        scope_options = [
            f"Quick Stratified Audit (6 cases, ~12–18 calls — free-tier safe)",
            f"Full Eval Suite (All {suite_cases_count or '20+'} cases — ~40–65 calls)",
        ]
        default_scope_idx = 0 if is_cloud_env else 1
        selected_scope = st.selectbox(
            "Evaluation Scope",
            options=scope_options,
            index=default_scope_idx,
            key="reg_eval_scope",
        )
        max_cases = 6 if selected_scope.startswith("Quick") else None

        if st.button("Run Regression Audit", type="primary"):
            try:
                resolved_upd = _resolve_doc_dir(upd_dir.strip(), settings.project_root)
                with st.spinner("Evaluating baseline eval suite against updated documents..."):
                    reg = run_regression_check(
                        baseline_artifacts_dir=base_dir,
                        updated_document_dir=resolved_upd,
                        settings=settings,
                        max_cases=max_cases,
                    )
                if reg.is_partial_subset:
                    st.info(
                        f"Quick Stratified Audit: evaluated {reg.total_cases}/{reg.suite_total_cases} cases "
                        f"(`{reg.baseline_document_dir}` vs `{reg.updated_document_dir}`)."
                    )
                else:
                    st.success(
                        f"Full Regression Suite complete: evaluated all {reg.total_cases} cases "
                        f"(`{reg.baseline_document_dir}` vs `{reg.updated_document_dir}`)."
                    )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Old vs New Score", f"{reg.new_overall_score:.3f}", f"{reg.new_overall_score - reg.old_overall_score:+.3f}")
                c2.metric("Still Passing", reg.still_passing)
                c3.metric("New Failures", reg.new_failures)
                c4.metric("Fixed Cases", reg.fixed_cases)
                if reg.changed_facts_summary:
                    st.markdown("**Behavioral Shifts / Changed Facts:**")
                    for item in reg.changed_facts_summary:
                        st.markdown(f"- {item}")
                st.dataframe(pd.DataFrame([d.model_dump() for d in reg.case_diffs]), use_container_width=True, hide_index=True)
            except LLMQuotaExhaustedError as exc:
                st.error(
                    f"Regression paused — daily/window provider quota exhausted: {exc}\n\n"
                    "Tip: Groq enforces free-tier RPD limits per organization (creating new keys in the same Groq account "
                    "shares the same 100 RPD quota). Wait for the refill timer, switch to a different Groq account/provider "
                    "(e.g. Gemini or local Ollama), or use **Quick Stratified Audit (6 cases)**."
                )
            except Exception as exc:
                st.error(f"Regression run failed: {exc}")
        return

    # === NEW FACTORY RUN (6-Step Cohesive Product Flow) ===
    st.header("Build an AI Agent from a Brief + Knowledge")

    if "factory_step" not in st.session_state:
        st.session_state["factory_step"] = 1

    step = st.session_state["factory_step"]
    step_labels = [
        "1. Brief & Docs",
        "2. Doc Intel",
        "3. Clarify",
        "4. Checkpoint",
        "5. Factory",
        "6. Results",
    ]
    cols = st.columns(6)
    for idx, label in enumerate(step_labels, start=1):
        if idx < step:
            cols[idx - 1].success(label)
        elif idx == step:
            cols[idx - 1].info(label)
        else:
            cols[idx - 1].caption(label)

    st.divider()

    # STEP 1: Brief + Document Upload / Folder Path
    if step == 1:
        brief = st.text_area(
            "One-Paragraph Agent Brief",
            placeholder="Example: I need an assistant that answers HR policy questions for shore staff...",
            height=130,
        )
        col_u, col_p = st.columns(2)
        with col_u:
            uploaded_files = st.file_uploader(
                "Upload Supporting Documents (PDF, TXT, MD, CSV, DOCX)",
                accept_multiple_files=True,
                type=["pdf", "txt", "md", "markdown", "csv", "docx"],
            )
        with col_p:
            folder_path = st.text_input(
                "Or Specify Local Document Folder Path",
                value="",
                placeholder="/path/to/unseen_docs_folder",
            )

        unattended_fast = st.checkbox(
            "Unattended Mode (auto-accept clarifying defaults & skip human pause)",
            value=False,
        )

        if st.button("Inspect Brief & Documents →", type="primary"):
            if not brief.strip():
                st.error("Please enter an agent brief.")
                return
            run_id = generate_run_id("ui")
            if uploaded_files:
                upload_dir = settings.artifacts_root / "runs" / run_id / "uploaded_docs"
                upload_dir.mkdir(parents=True, exist_ok=True)
                for uf in uploaded_files:
                    (upload_dir / Path(uf.name).name).write_bytes(uf.getvalue())
                target_docs = upload_dir
            elif folder_path.strip() and Path(folder_path.strip()).is_dir():
                target_docs = Path(folder_path.strip())
            else:
                st.error("Upload at least one file or provide a valid local document folder path.")
                return

            intake_status = st.status("Inspecting brief & documents...", expanded=True)
            orch = FactoryOrchestrator(settings=settings)
            prev_retry_cb = orch.primary_llm.on_retry

            def _ui_intake_progress(stage_name: str, message: str) -> None:
                intake_status.write(f"**{stage_name}:** {message}")

            def _ui_intake_retry(info: dict[str, object]) -> None:
                intake_status.warning(
                    f"Provider retry {info.get('attempt')}/{info.get('max_attempts')} "
                    f"({info.get('reason')}, waiting {info.get('delay_seconds')}s): {info.get('error')}"
                )
                if prev_retry_cb:
                    prev_retry_cb(info)

            orch.primary_llm.on_retry = _ui_intake_retry
            try:
                ctx = orch.stage_intake_and_groundability(
                    brief=brief.strip(),
                    document_dir=target_docs,
                    output_dir=settings.artifacts_root / "runs" / run_id,
                    unattended=True,
                    run_id=run_id,
                    progress_cb=_ui_intake_progress,
                )
                intake_status.update(label="Document inspection & groundability complete!", state="complete")
                st.session_state["intake_ctx"] = ctx
                st.session_state["orch"] = orch
                if unattended_fast and ctx.groundability.can_proceed:
                    st.session_state["approved_reqs"] = ctx.requirements
                    st.session_state["factory_step"] = 5
                else:
                    st.session_state["factory_step"] = 2
                st.rerun()
            except Exception as exc:
                intake_status.update(label="Intake & document analysis failed", state="error")
                st.error(f"Intake & document analysis failed: {exc}")
            finally:
                orch.primary_llm.on_retry = prev_retry_cb

    # STEP 2: Document Intelligence
    elif step == 2:
        ctx: IntakeContext = st.session_state["intake_ctx"]
        st.subheader("Step 2 — Document Intelligence & Capability Map")
        st.write(ctx.capability_map.corpus_summary)
        if ctx.ingestion.injection_alerts:
            st.warning("Security Alert — Potential Prompt Injection Detected in Documents:\n" + "\n".join(ctx.ingestion.injection_alerts))
        if ctx.ingestion.errors:
            st.warning("Non-fatal Ingestion Errors:")
            st.dataframe(pd.DataFrame([e.model_dump() for e in ctx.ingestion.errors]), use_container_width=True, hide_index=True)

        st.dataframe(
            pd.DataFrame([
                {
                    "Filename": d.filename,
                    "Type": d.doc_type,
                    "Words": d.word_count,
                    "Topics": ", ".join(d.major_topics[:5]),
                    "Entities": ", ".join(d.entities[:5]),
                    "Available Knowledge": d.available_knowledge,
                }
                for d in ctx.capability_map.documents
            ]),
            use_container_width=True,
            hide_index=True,
        )
        c_back, c_next = st.columns([1, 4])
        if c_back.button("← Start Over"):
            st.session_state["factory_step"] = 1
            st.rerun()
        if c_next.button("Continue to Clarifying Questions →", type="primary"):
            st.session_state["factory_step"] = 3
            st.rerun()

    # STEP 3: Clarifying Questions
    elif step == 3:
        ctx = st.session_state["intake_ctx"]
        st.subheader("Step 3 — Intake Clarifying Questions (0–5)")
        answers_map: dict[str, str] = {}
        if not ctx.questions:
            st.success("Brief and documents were unambiguous — 0 clarifying questions needed.")
        else:
            for q in ctx.questions:
                st.markdown(f"**[{q.dimension}]** {q.question}")
                st.caption(f"Why needed: {q.why_needed}")
                answers_map[q.question_id] = st.text_input(
                    f"Answer ({q.question_id})",
                    value=q.default_assumption,
                    key=f"ans_{q.question_id}",
                )

        if st.button("Synthesize Requirements & Groundability Check →", type="primary"):
            if ctx.questions and any(answers_map[q.question_id] != q.default_assumption for q in ctx.questions):
                orch: FactoryOrchestrator = st.session_state["orch"]
                with st.spinner("Updating requirements and groundability matrix from your answers..."):
                    new_ctx = orch.stage_intake_and_groundability(
                        brief=ctx.brief,
                        document_dir=ctx.document_dir,
                        output_dir=ctx.output_dir,
                        unattended=False,
                        provided_answers=answers_map,
                        run_id=ctx.run_id,
                    )
                    st.session_state["intake_ctx"] = new_ctx
            st.session_state["factory_step"] = 4
            st.rerun()

    # STEP 4: Human Requirements Checkpoint + Groundability Guard
    elif step == 4:
        ctx = st.session_state["intake_ctx"]
        reqs = ctx.requirements
        g = ctx.groundability
        st.subheader("Step 4 — Groundability Guard & Requirements Checkpoint")

        if g.overall_status == "INSUFFICIENT_GROUNDING":
            st.error(g.blocking_reason or "Insufficient source grounding to proceed.")
        elif g.flagged_gaps:
            st.warning(
                f"Groundability Status: `{g.overall_status}` (score {g.overall_groundability_score:.2f}). "
                "Unsupported requests below have been flagged and moved to must-refuse scope:"
            )
            for gap in g.flagged_gaps:
                st.markdown(f"- ⚠️ {gap}")
        else:
            st.success(f"Groundability Status: `{g.overall_status}` (score {g.overall_groundability_score:.2f})")

        st.dataframe(
            pd.DataFrame([a.model_dump() for a in g.assessments]),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Review & Edit Structured Requirements")
        c1, c2 = st.columns(2)
        agent_name = c1.text_input("Agent Name", value=reqs.agent_name)
        audience = c2.text_input("Audience", value=reqs.audience)
        tone = c1.text_input("Tone", value=reqs.tone)
        scope = c2.text_area("Scope", value=reqs.scope, height=80)
        must_answer = st.text_area("Must-Answer Topics (one per line)", value="\n".join(reqs.must_answer_topics), height=100)
        must_refuse = st.text_area("Must-Refuse Topics (one per line)", value="\n".join(reqs.must_refuse_topics), height=100)
        run_tournament_opt = st.checkbox(
            "Run Prompt Tournament before Iteration 0 (stretch goal — adds ~18 LLM calls)",
            value=bool(settings.enable_tournament and not is_cloud_env),
            help="Benchmarks 3 prompt strategies on 3 cases first. Uncheck for faster local/free-tier Factory runs.",
        )

        if g.can_proceed and st.button("Approve & Launch Factory →", type="primary"):
            edited = reqs.model_copy(deep=True)
            edited.agent_name = agent_name.strip() or reqs.agent_name
            edited.audience = audience.strip() or reqs.audience
            edited.tone = tone.strip() or reqs.tone
            edited.scope = scope.strip() or reqs.scope
            edited.must_answer_topics = [ln.strip() for ln in must_answer.splitlines() if ln.strip()]
            edited.must_refuse_topics = [ln.strip() for ln in must_refuse.splitlines() if ln.strip()]
            edited.approved_by_human = True
            edited.human_edit_notes = "Reviewed and approved in ForgeAI Web UI."
            st.session_state["approved_reqs"] = edited
            st.session_state["run_tournament_flag"] = run_tournament_opt
            st.session_state["factory_step"] = 5
            st.rerun()

    # STEP 5: Factory Execution
    elif step == 5:
        ctx = st.session_state["intake_ctx"]
        orch = st.session_state["orch"]
        approved_reqs = st.session_state.get("approved_reqs", ctx.requirements)
        if "run_tournament_flag" in st.session_state:
            orch.settings.enable_tournament = bool(st.session_state["run_tournament_flag"])

        st.subheader("Step 5 — Autonomous Agent Factory Running")
        status_box = st.status("Executing ForgeAI Pipeline...", expanded=True)
        log_placeholder = st.empty()
        stages_seen: list[str] = []

        def _ui_progress(stage_name: str, message: str) -> None:
            stages_seen.append(f"[{stage_name}] {message}")
            status_box.write(f"**{stage_name}:** {message}")
            log_placeholder.code("\n".join(stages_seen[-12:]))

        prev_p_retry = orch.primary_llm.on_retry
        prev_j_retry = orch.judge_llm.on_retry

        def _ui_step5_retry(info: dict[str, object]) -> None:
            msg = (
                f"Retry {info.get('attempt')}/{info.get('max_attempts')} "
                f"({info.get('reason')}, wait {info.get('delay_seconds')}s): {info.get('error')}"
            )
            stages_seen.append(f"[LLM_RETRY] {msg}")
            status_box.warning(msg)
            log_placeholder.code("\n".join(stages_seen[-12:]))
            if prev_p_retry:
                prev_p_retry(info)

        orch.primary_llm.on_retry = _ui_step5_retry
        orch.judge_llm.on_retry = _ui_step5_retry

        try:
            artifacts = orch.stage_build_optimize_and_package(
                ctx=ctx,
                approved_requirements=approved_reqs,
                progress_cb=_ui_progress,
            )
            status_box.update(label="Factory Run Complete!", state="complete")
            st.session_state["completed_dir"] = artifacts.output_dir
            st.session_state["factory_step"] = 6
            st.rerun()
        except Exception as exc:
            status_box.update(label="Factory Run Failed", state="error")
            st.error(f"Factory pipeline failed: {exc}")
            if st.button("← Return to Step 1"):
                st.session_state["factory_step"] = 1
                st.rerun()
        finally:
            orch.primary_llm.on_retry = prev_p_retry
            orch.judge_llm.on_retry = prev_j_retry

    # STEP 6: Results Dashboard
    elif step == 6:
        out_dir: Path = st.session_state["completed_dir"]
        bundle = _load_artifact_bundle(out_dir)
        st.caption("Tip: On hosted platforms with ephemeral storage, download `final_report.md` and `agent_definition.yaml` below.")
        if st.button("← Start Another Factory Run"):
            st.session_state["factory_step"] = 1
            st.rerun()
        _render_results_dashboard(bundle, settings)


if __name__ == "__main__":
    main()
