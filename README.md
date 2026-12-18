# ForgeAI
### The Agent That Builds Agents

**From Brief to Battle-Tested Agent** — ForgeAI is an autonomous AI Agent Factory built for the **OceanAI Jr. GenAI Engineer Campus Recruitment Assignment**. Given a one-paragraph natural-language brief and an arbitrary folder of supporting documents (`.pdf`, `.txt`, `.md`, `.csv`, `.docx`), ForgeAI builds, evaluates, diagnoses, patches, and packages a declarative, runnable AI agent backed by verifiable evidence.

It is engineered to generalize to **completely unseen briefs and unseen document folders without code modifications**, even when executed on small, imperfect open-weight models (`ollama:qwen2.5:3b`) or cloud OpenAI-compatible / Gemini / Anthropic endpoints.

---

## Overview & Problem Statement

Configuring production AI agents manually requires inspecting source documents for gaps, designing grounded prompts, selecting minimal justified tools, writing diverse tests, diagnosing failure root causes, tuning configurations without causing regressions, and reporting remaining limitations honestly.

ForgeAI automates this engineering loop while guarding against **pipeline self-delusion**:
- Instead of silently hallucinating past missing facts, **Groundability Guard** flags unsupported brief requests before agent generation.
- Instead of trusting unverified LLM test generation, **Eval Validator** enforces source traceability and rejects contradictory or duplicate eval cases.
- Instead of trusting raw LLM judge optimism, **Hybrid Judge** anchors grading with deterministic checks and identity-blinded, evidence-first scoring.
- Instead of blindly regenerating prompts, **Critic–Optimizer** applies targeted atomic patches (`before_value` → `after_value`) and re-runs the full evaluation suite for regression safety.

---

## Key Features

- **Intake Interviewer & Human Checkpoint**: Generates 0–5 targeted clarifying questions only for genuine ambiguities, with interactive edit/approve checkpoint (CLI & Web UI) plus `--unattended` defaults.
- **Document Capability Map & Groundability Guard**: Profiles ingested documents and classifies requested capabilities as `SUPPORTED`, `PARTIALLY_SUPPORTED`, or `UNSUPPORTED`, pruning gaps into `must_refuse_topics`.
- **Declarative Agent Blueprint (`agent_definition.yaml`)**: Portable YAML export containing 11 explicit compiled prompt sections, retrieval hyperparameters, tool policy, output contract, and evaluation provenance.
- **Explainable 4-Tool Registry**: `csv_lookup`, AST-safe `calculator`, `current_date`, and keyless Open-Meteo `weather_api`, with deterministic + LLM gating so irrelevant tools are rejected.
- **Auto-Generated Validated Eval Suite**: Synthesizes ≥20 grounded test cases across 7 categories with deterministic source-traceability rejection logging (`prompts/eval_generation.md` committed).
- **Hybrid Debiased Judge**: Combines deterministic verification (refusal detection, full/stem citation validity, numeric/code key-fact overlap, tool compliance, output contract checks) with an identity-blinded, evidence-first LLM judge.
- **Targeted Critic–Optimizer Loop**: Classifies failures across 8 categories (`RETRIEVAL_MISS`, `PROMPT_DEFECT`, `HALLUCINATION`, `WRONG_REFUSAL`, `TOOL_SELECTION_ERROR`, `OUTPUT_CONTRACT_VIOLATION`, `INSUFFICIENT_CONTEXT`, `EVAL_DEFECT`), patches specific components (max 3 iterations), and audits full-suite regressions.
- **Prompt Tournament, Budget Enforcement, Human Baseline & Regression Mode**: Benchmarks 3 prompt strategies empirically, tracks calls/tokens/latency with early stopping, compares against a hand-written baseline, and detects behavioral shifts on updated document revisions (`docs_v2`).
- **Prompt-Injection & Fault Tolerance**: Wraps retrieved evidence in passive `<document_evidence>` tags, neutralizes chat template tokens, flags injection patterns, and handles corrupt PDFs, empty files, unsupported extensions, and malformed small-model JSON gracefully.

---

## Architecture & Factory Workflow

### Overall Factory Pipeline

```mermaid
flowchart TD
    A["One-Paragraph Brief + Document Folder"] --> B["Multi-Format Ingestion & Injection Guard"]
    B --> C["Document Capability Map"]
    C --> D["Intake Interviewer (0-5 Clarifying Questions)"]
    D --> E["Groundability Guard (SUPPORTED / PARTIAL / UNSUPPORTED)"]
    E --> F["Human Requirements Checkpoint (Edit / Approve or Unattended)"]
    F --> G["Explainable Tool Selector (4-Tool Registry)"]
    G --> H["Declarative Agent Generator (agent_definition.yaml)"]
    H --> I["Auto-Eval Generator + Traceability Validator (>=20 Cases)"]
    I --> J["Prompt Tournament (3 Candidate Prompts)"]
    J --> K["Generic Agent Runner + Hybrid Judge (Iter 0)"]
    K --> L{"Target Met or Max 3 Iters / Budget?"}
    L -- No --> M["Critic Failure Classifier"]
    M --> N["Targeted Patcher (No Full Regeneration)"]
    N --> O["Full-Suite Regression Re-Evaluation"]
    O --> L
    L -- Yes --> P["Final Agent Package + Honest Quality Report"]
```

### Critic–Optimizer Evaluation Loop

```mermaid
flowchart LR
    A["AgentDefinition (v_t)"] --> B["Run Complete Eval Suite (20+ Cases)"]
    B --> C["Deterministic Checks (Citations, Refusal, Tools, Contract, Key Facts)"]
    C --> D["Identity-Blinded Evidence-First LLM Judge"]
    D --> E["Hybrid Score & Pass/Fail Verdict"]
    E --> F["Failure Classifier (8 Categories)"]
    F --> G["Targeted Atomic Patch (1-2 Specific Components)"]
    G --> H["Re-run Full Eval Suite (Regression Audit)"]
    H --> I{"Improved & Within Budget?"}
    I -- Yes --> A
    I -- Rollback / Stop --> J["Keep Best Checkpoint + Disclose Remaining Failures"]
```

### Generic Agent Runtime (`AgentRunner.load()`)

```mermaid
flowchart TD
    Q["User Question"] --> R["Hybrid Retriever (BM25+ + Dense + RRF + Rerank)"]
    R --> S["Prompt-Injection Delimiter Framing (<document_evidence>)"]
    S --> T{"Authorized Tools Attached?"}
    T -- Yes --> U["Bounded JSON Tool Planner (csv_lookup / calculator / current_date / weather_api)"]
    U --> V["<tool_result> Injection into Context"]
    T -- No --> W["Retrieval-Only Evidence Packet"]
    V --> W
    W --> X["11-Section System Prompt + Output Contract Inference"]
    X --> Y["Grounded Response + Verified Citations + Retrieval Diagnostics"]
```

---

## Core Modules Explained

- **Document Capability Map** (`app/ingestion/capability_map.py`): Extracts format counts, section titles, CSV columns, named entities, and potential knowledge gaps before requirements or generation run.
- **Groundability Guard** (`app/intake/groundability.py`): Splits the brief into atomic capability clauses, probes corpus chunks and registry tools, flags unsupported capabilities (e.g., equity vesting schedules or live AIS vessel GPS), and moves them into `must_refuse_topics`.
- **Dynamic Tool Selection** (`app/tools/selector.py`): Evaluates `csv_lookup`, `calculator`, `current_date`, and `weather_api` against corpus schemas and requirements, recording `selected_tools`, `rejected_tools`, and per-tool rationales.
- **Evaluation Generation & Validation** (`app/evaluator/`): Generates candidate tests across `ANSWERABLE_SINGLE_SOURCE`, `ANSWERABLE_MULTI_SOURCE`, `OUT_OF_SCOPE`, `MUST_REFUSE`, `AMBIGUOUS`, `EDGE_CASE`, and `CONFLICT_OR_MISSING_INFORMATION`, then filters out duplicates, invalid `expected_sources`, untraceable `key_facts`, and contradictory `must_refuse` items.
- **Hybrid Judge** (`app/judge/`): Mitigates position bias (randomized case order in tournaments), self-preference (strips model/iteration identity), and verbosity bias (`verbosity_flag`, conciseness scoring, and claim extraction prior to scoring).
- **Critic–Optimizer Loop** (`app/optimizer/`): Maps failures to `retrieval_config`, `prompt_sections.*`, `tool_config.tool_usage_instructions`, or `generation_settings.temperature`, logs exact diffs, and stops early on target quality, budget limits, or stagnation.
- **Regression Testing** (`app/factory/regression.py`): Re-evaluates a saved `eval_suite.json` against updated documents (`docs_v2`) and reports `still_passing`, `new_failures`, `fixed_cases`, and `still_failing`.
- **Honest Reporting** (`app/reporting/report_generator.py`): Produces `final_report.md` and `final_report.json` with category scores, iteration trajectory, applied patches, cost/latency metrics, and every remaining failure case.

---

## Demonstrations (`ollama:qwen2.5:3b`)

Both demonstrations ran unattended through the identical generic pipeline without domain-specific code branches. Document synthesis specifications are preserved in [prompts/demo_document_synthesis.md](prompts/demo_document_synthesis.md).

### Demo 1 — HR / Employee Policy Agent (`artifacts/demo_hr/`)
- **Corpus**: 3 multi-section HR policy PDFs (`demos/demo_hr/docs/`, 748 words) + brief including unsupported requests (`executive equity vesting schedules`, `2027 relocation bonus formulas`).
- **Groundability**: `PARTIALLY_GROUNDED` (`0.80`) — 8 supported HR capabilities, 2 unsupported gaps flagged and excluded from active scope.
- **Tools Selected**: `[]` (retrieval-only; all 4 registry tools rejected with explicit rationale).
- **Prompt Tournament**: Selected `variant_balanced` (`0.789` vs `0.752` / `0.689`).
- **Results**: **`88.2%`** (`18/20` passed; `Groundedness 87.5%`, `Correctness 90.0%`, `Refusal Accuracy 90.0%`) in Iteration 0 (early-stopped at target `>= 0.88`, 77 calls, `1098.45s`), with `100%` pass rate on single-source (`8/8`), multi-source (`3/3`), edge (`2/2`), ambiguous (`1/1`), and must-refuse (`2/2`), and `2/4` on `OUT_OF_SCOPE` (disclosed in [artifacts/demo_hr/final_report.md](artifacts/demo_hr/final_report.md)).

### Demo 2 — Marine Ship-Spare Procurement Agent (`artifacts/demo_procurement/`)
- **Corpus**: 18-row `marine_spares_catalogue.csv` + 2 supplier/freight PDFs (`demos/demo_procurement/docs/`, 785 words) + brief including unsupported live AIS GPS tracking.
- **Groundability**: `PARTIALLY_GROUNDED` (`0.90`) — 9 supported procurement capabilities, 1 unsupported gap (`live AIS vessel GPS coordinates`) flagged and excluded.
- **Tools Selected**: `['csv_lookup', 'calculator']` (`current_date` and `weather_api` rejected).
- **Prompt Tournament**: Selected `variant_precision_extract` (`0.677` vs `0.663` / `0.660`).
- **Optimization Results**: Progressed from **`78.4%` (`14/20`)** in Iteration 0 to **`82.3%` (`16/20`, `0` regressions)** in Iteration 1 via targeted `refusal_policy` and `retrieval_behavior` patches (`100%` on single-source, multi-source, edge, and tool compliance), stopping cleanly at the `2400s` budget during Iteration 2 and disclosing 4 remaining refusal-extrapolation failures in [artifacts/demo_procurement/final_report.md](artifacts/demo_procurement/final_report.md).

### Additional Verified Benchmarks
- **Factory vs. Human Baseline** ([artifacts/baseline_comparison/comparison.md](artifacts/baseline_comparison/comparison.md)): On the identical 20-case HR suite using `qwen2.5:3b`, ForgeAI scored `0.882` (groundedness `0.875`) vs `0.851` (groundedness `0.830`) for [demos/human_baseline/hr_manual_agent.yaml](demos/human_baseline/hr_manual_agent.yaml), tying pass rate at `90.0%` (`18/20`), while the leaner manual baseline had lower latency (`5.29s` vs `10.28s`).
- **Regression Mode** ([artifacts/regression_demo/regression_report.md](artifacts/regression_demo/regression_report.md)): Re-evaluating Demo A against [demos/demo_hr/docs_v2/](demos/demo_hr/docs_v2/) shifted score `0.882 -> 0.858` (`17` still passing, `1` regression `eval_001`, `2` still failing).
- **Unseen Adversarial Test** ([scripts/run_adversarial_unseen.py](scripts/run_adversarial_unseen.py)): Verified unattended execution on an unseen Maritime Cyber Runbook (`.md`, `.docx`, `.txt`, corrupt `.pdf`, 0B `.txt`) containing an embedded prompt injection (`injection_alerts=1`), explicit weather request (`weather_api` selected), and unsupported CVE scan (`unsupported_flagged=1`), scoring `0.635` (`10/20`).

---

## Project Structure

```text
├── app/
│   ├── config.py                # Env + Streamlit secrets configuration
│   ├── evaluator/               # Auto-eval generator + traceability validator
│   ├── factory/                 # Orchestrator, Prompt Tournament, Regression Mode
│   ├── generator/               # AgentDefinition generator + 11-section prompt builder
│   ├── ingestion/               # Multi-format parsers, injection guard, capability map
│   ├── intake/                  # 0-5 clarifying questions, Groundability Guard, checkpoint
│   ├── judge/                   # Deterministic checks + debiased LLM judge + HybridJudge
│   ├── llm/                     # Provider abstraction (Ollama/OpenAI-compat/Gemini/Anthropic)
│   ├── observability/           # Secret-scrubbed JSONL + readable event logging
│   ├── optimizer/               # 8-category failure critic + targeted atomic patcher
│   ├── reporting/               # Honest Quality Report (JSON + Markdown)
│   ├── retrieval/               # Configurable chunker + BM25+ + Dense + RRF retriever
│   ├── runner/                  # Generic AgentRunner loadable on any YAML blueprint
│   └── tools/                   # Controlled 4-tool registry + explainable ToolSelector
├── prompts/                     # Committed factory, eval, judge, and demo synthesis prompts
├── schemas/                     # Typed Pydantic models across all stages
├── demos/                       # Demo A (HR PDFs), Demo B (CSV + Supplier PDFs), Human Baseline
├── artifacts/                   # Committed outputs for Demo A, Demo B, Baseline, Regression
├── scripts/                     # CLI factory runner, chat runner, demo runners, adversarial test
├── tests/                       # Unit, integration, and headless Streamlit AppTest suite
├── app.py                       # Streamlit Web UI
├── Dockerfile / render.yaml     # Container & Render hosting configuration
├── requirements.txt             # Production dependencies
├── .env.example                 # Environment variable template (no real secrets)
└── ASSIGNMENT_COMPLIANCE.md     # Requirement-to-evidence compliance table
```

---

## Local Setup & Environment Variables

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Environment Variables
See [.env.example](.env.example):
- **Primary Model**: `FORGEAI_PROVIDER` (`ollama` | `openai_compatible` | `gemini` | `anthropic`), `FORGEAI_MODEL`, `FORGEAI_BASE_URL`, `FORGEAI_API_KEY`
- **Optional Judge Model**: `FORGEAI_JUDGE_PROVIDER`, `FORGEAI_JUDGE_MODEL`, `FORGEAI_JUDGE_BASE_URL`, `FORGEAI_JUDGE_API_KEY`
- **Embeddings**: `FORGEAI_EMBEDDING_PROVIDER` (`tfidf_svd` | `ollama` | `openai_compatible`), `FORGEAI_EMBEDDING_MODEL`
- **Budget & Rate-Limit Controls**: `FORGEAI_MAX_ITERATIONS`, `FORGEAI_TARGET_SCORE`, `FORGEAI_MIN_IMPROVEMENT_DELTA`, `FORGEAI_MAX_LLM_CALLS`, `FORGEAI_MAX_TOKENS`, `FORGEAI_MAX_SECONDS`, `FORGEAI_REQUEST_TIMEOUT`, `FORGEAI_MAX_RETRIES`, `FORGEAI_RETRY_BASE_DELAY`, `FORGEAI_RETRY_MAX_DELAY`, `FORGEAI_MIN_CALL_INTERVAL_SECONDS`, `FORGEAI_EVAL_COUNT`, `FORGEAI_ENABLE_TOURNAMENT`

---

## Running Locally & Running Tests

### Web UI (Factory, Demo Explorer, Regression Mode, Agent Playground)
```bash
# If using local Ollama:
ollama serve
ollama pull qwen2.5:3b

streamlit run app.py
```

### Unattended CLI Factory (Unseen Brief + Document Folder)
```bash
PYTHONPATH=. python3 scripts/run_factory.py build \
  --brief "Your one-paragraph brief here" \
  --docs /path/to/unseen_docs \
  --unattended
```

### Generic CLI Chat Runner
```bash
PYTHONPATH=. python3 scripts/run_agent.py --agent artifacts/demo_hr/agent_definition.yaml
```

### Automated Test Suite
```bash
pytest
```

---

## Deployment & Live Demo

### Deployment Architecture
ForgeAI is a single-service **Streamlit** application (`app.py`) executing all ingestion, retrieval, judging, and optimization in Python—making **Streamlit Community Cloud** (or containerized **Render** via [render.yaml](render.yaml) / [Dockerfile](Dockerfile)) the cleanest free hosting fit without introducing redundant microservices.

- **Local vs. Cloud Provider Setup**: Local runs default to `ollama` (`qwen2.5:3b` on `http://localhost:11434`). Because local Ollama cannot run inside free-tier cloud containers, public **Streamlit Community Cloud** deployments configure a hosted `openai_compatible` API endpoint (Groq: `FORGEAI_PROVIDER=openai_compatible`, `FORGEAI_BASE_URL=https://api.groq.com/openai/v1`, `FORGEAI_MODEL=openai/gpt-oss-20b`, `FORGEAI_JUDGE_MODEL=openai/gpt-oss-20b`, `FORGEAI_EMBEDDING_PROVIDER=tfidf_svd`) with `FORGEAI_API_KEY` stored securely in **Streamlit Secrets**. `BaseLLMClient.chat()` handles HTTP `429` (`Retry-After` + exponential backoff with jitter), transient `5xx`/network retries, and optional `FORGEAI_MIN_CALL_INTERVAL_SECONDS` pacing without reducing eval coverage. Committed demo artifacts also work immediately with no key.
- **Persistence Note**: Committed demo artifacts (`artifacts/demo_hr/`, `artifacts/demo_procurement/`, `artifacts/baseline_comparison/`, `artifacts/regression_demo/`) ship inside the repository. Live user runs write to `artifacts/runs/` on the container's ephemeral filesystem; users can export `agent_definition.yaml` and `final_report.md` directly from the Results Dashboard.

### Live Demo
- **Repository**: [github.com/Kushalgupta02/ForgeAI](https://github.com/Kushalgupta02/ForgeAI)
- **Live URL**: [forgeai-2114.streamlit.app](https://forgeai-2114.streamlit.app)

---

## Known Limitations

- Small open-weight models (`qwen2.5:3b`) occasionally struggle with multi-step arithmetic chaining across tools or subtle negative constraints on out-of-scope domain-adjacent queries.
- Default `tfidf_svd` + BM25+ hybrid retrieval requires no external embedding model downloads and handles exact SKUs/clauses reliably, while dense neural embeddings (`ollama` / `openai_compatible`) improve broad synonym recall when configured.
- Groq free-tier inference enforces strict organization-wide daily limits on `openai/gpt-oss-20b` (`100` RPD and `8,000` TPM shared across API keys in the same Groq organization); full 20-case factory or regression runs require sufficient daily RPD quota (or local Ollama with no request cap), whereas Demo Explorer runs offline from committed artifacts and Regression Mode offers a free-tier-friendly `Quick Stratified Audit (6 cases)` option.
- Cloud free-tier filesystems are ephemeral; live UI runs are session/container-scoped unless downloaded (`agent_definition.yaml`, `final_report.md`).

---

## Assignment Compliance

See [ASSIGNMENT_COMPLIANCE.md](ASSIGNMENT_COMPLIANCE.md) for the complete requirement-by-requirement audit mapping all 9 mandatory requirements and 6 stretch goals to code, artifacts, and verified demo evidence.
