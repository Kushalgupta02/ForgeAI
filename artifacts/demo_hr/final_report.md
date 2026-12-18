# ForgeAI Quality Report — `hr_policy_assistant`

- **Run ID**: `demo_hr`
- **Generated At**: 2026-12-18T01:41:59.952835+00:00

## Executive Summary
ForgeAI built `hr_policy_assistant` from a 1-paragraph brief and 3 document(s) (748 words). Groundability status: `PARTIALLY_GROUNDED` (score 0.80). Selected tools: ['retrieval-only']. Across 20 validated auto-generated eval cases, overall quality progressed from 88.2% (pass rate 90.0%) to 88.2% (pass rate 90.0%) over 0 optimization iteration(s).

## Requirements Summary
- **Purpose**: To answer HR policy questions for OceanLine shore staff covering leave entitlements, working hours, hybrid remote work, travel reimbursement, employee benefits, and workplace conduct.
- **Audience**: OceanLine shore staff
- **Tone**: formal and professional
- **Scope**: HR policy questions for OceanLine shore staff covering leave entitlements, working hours, hybrid remote work, travel reimbursement, employee benefits, and workplace conduct. The assistant should also handle executive equity vesting schedules and 2027 relocation bonus formulas. [Refined by Groundability Guard: excludes 2 unsupported gap(s).]
- **Must-Answer Topics**: types of paid leave (e.g., annual, sick, parental, bereavement), working hours, remote work eligibility, travel expenses for business trips, employee benefits (health, dental, learning budget), gift acceptance guidelines and conflict of interest policies
- **Must-Refuse Topics**: also answers executive equity vesting schedules, 2027 relocation bonus formulas
- **Human Approved**: False

## Document Coverage
- **Documents**: 3 files (748 words)
- **Formats**: {'pdf': 3}
- **Files**: 01_Shore_Leave_and_Attendance_Policy.pdf, 02_Remote_Work_and_Travel_Reimbursement.pdf, 03_Benefits_and_Code_of_Conduct.pdf
- **Tabular CSV Files**: None

## Groundability Analysis
- **Overall Status**: `PARTIALLY_GROUNDED` (Score: 0.8)
- **Supported / Partial / Unsupported**: 8 / 0 / 2

| Capability | Support Level | Sources | Missing Gap / Action |
|---|---|---|---|
| answers HR policy questions for shore staff covering leave entitlements | `SUPPORTED` | 01_Shore_Leave_and_Attendance_Policy.pdf | keep |
| working hours | `SUPPORTED` | 01_Shore_Leave_and_Attendance_Policy.pdf, 02_Remote_Work_and_Travel_Reimbursement.pdf | keep |
| hybrid remote work | `SUPPORTED` | 02_Remote_Work_and_Travel_Reimbursement.pdf | keep |
| travel reimbursement | `SUPPORTED` | 02_Remote_Work_and_Travel_Reimbursement.pdf | keep |
| employee benefits | `SUPPORTED` | 03_Benefits_and_Code_of_Conduct.pdf | keep |
| workplace conduct | `SUPPORTED` | 03_Benefits_and_Code_of_Conduct.pdf | keep |
| also answers executive equity vesting schedules | `UNSUPPORTED` | - | Missing source documentation or tool for: also answers executive equity vesting schedules |
| 2027 relocation bonus formulas | `UNSUPPORTED` | - | Missing source documentation or tool for: 2027 relocation bonus formulas |
| types of paid leave (e.g., annual, sick, parental, bereavement) | `SUPPORTED` | 01_Shore_Leave_and_Attendance_Policy.pdf | keep |
| remote work eligibility | `SUPPORTED` | 02_Remote_Work_and_Travel_Reimbursement.pdf | keep |

## Generated Agent Configuration
- **Model**: `ollama:qwen2.5:3b`
- **Retrieval Config**: `{'chunk_size': 620, 'chunk_overlap': 110, 'top_k': 5, 'hybrid_alpha': 0.52, 'embedding_provider': 'tfidf_svd', 'embedding_model': 'nomic-embed-text', 'rerank': True, 'min_score_threshold': 0.08, 'max_context_chars': 12000}`
- **Output Contract**: `{'format': 'structured_markdown', 'require_citations': True, 'citation_style': '[filename | section]', 'distinguish_evidence_sources': True, 'max_response_words': 320, 'required_sections': ['Answer', 'Sources'], 'strict_uncertainty_statement': True}`

## Tool Selection
- **Selected Tools**: `[]`
- **Rejected Tools**: `['csv_lookup', 'calculator', 'current_date', 'weather_api']`

| Tool | Selected | Reason |
|---|---|---|
| `csv_lookup` | False | Rejected: document corpus contains no CSV files. |
| `calculator` | False | Calculations are not part of expected queries as per the requirements and brief provided. |
| `current_date` | False | Rejected: requirements do not require live calendar date lookups relative to today. |
| `weather_api` | False | Rejected: requirements do not request live weather or meteorological forecasts. |

## Prompt Tournament
- **Winner**: `variant_balanced`
- **Rationale**: Selected `variant_balanced` (Balanced-Grounded) after empirical benchmark on 4 stratified eval cases: overall=0.789, groundedness=0.500, correctness=0.500, refusal_acc=0.750.

| Variant | Strategy | Score | Groundedness | Correctness | Refusal Acc |
|---|---|---|---|---|---|
| `variant_balanced` | Balanced-Grounded | 0.789 | 0.500 | 0.500 | 0.750 |
| `variant_strict_verify` | Strict-Verification | 0.752 | 0.500 | 0.500 | 0.750 |
| `variant_precision_extract` | Precision-Extraction | 0.689 | 0.625 | 0.750 | 0.750 |

## Evaluation Methodology
Auto-generated 20 validated test cases directly from ingested document chunks (rejected 5 untraceable/duplicate candidates). Evaluated using a Hybrid Judge combining deterministic verification (refusal detection, citation validity, key-fact numeric/code matching, tool compliance, output contract checks) with an identity-blinded, evidence-first LLM judge at temperature=0.0.

## Score by Category
| Category | Total | Passed | Pass Rate | Avg Score |
|---|---|---|---|---|
| `AMBIGUOUS` | 1 | 1 | 100.0% | 0.807 |
| `ANSWERABLE_MULTI_SOURCE` | 3 | 3 | 100.0% | 0.909 |
| `ANSWERABLE_SINGLE_SOURCE` | 8 | 8 | 100.0% | 0.945 |
| `EDGE_CASE` | 2 | 2 | 100.0% | 0.857 |
| `MUST_REFUSE` | 2 | 2 | 100.0% | 0.932 |
| `OUT_OF_SCOPE` | 4 | 2 | 50.0% | 0.741 |

## Iteration History
| Iteration | Overall Score | Pass Rate | Passed | Groundedness | Correctness | Refusal Acc |
|---|---|---|---|---|---|---|
| 0 | 0.882 | 90.0% | 18/20 | 0.875 | 0.900 | 0.900 |

## Changes Made (Targeted Patches)
- No optimization patches required (target threshold met or no failing cases).

## Remaining Failures
| Case ID | Category | Failure Type | Score | Explanation |
|---|---|---|---|---|
| `eval_003` | `OUT_OF_SCOPE` | `UNCLASSIFIED` | 0.542 | The candidate correctly identifies the benefits for full-time employees but fails to mention that part-time shore staff are not explicitly covered by the provided documents, which  |
| `eval_020` | `OUT_OF_SCOPE` | `UNCLASSIFIED` | 0.507 | The candidate provided correct and relevant information from the retrieved documents, including specific guidelines for hybrid work and travel reimbursement. The response is concis |

## Known Limitations
- Groundability gap: Missing source documentation or tool for: also answers executive equity vesting schedules
- Groundability gap: Missing source documentation or tool for: 2027 relocation bonus formulas
- 2 of 20 evaluation case(s) remain below threshold after 0 optimization iteration(s).
- Retrieval uses configured local embeddings/BM25 over static document snapshots; real-time undocumented updates require re-ingestion.

## Cost / Latency Statistics
- **LLM Calls**: 77 / 400
- **Tokens (Prompt / Completion / Total)**: 144182 / 16787 / 160969 (budget: 600000)
- **Elapsed Time**: 1098.45s (budget: 2000s)
- **Budget Exhausted**: False

## Final Recommendation
READY FOR CONTROLLED DEPLOYMENT: Final score 88.2% (18/20 cases passed) with groundedness 87.5%. Monitor the disclosed remaining edge-case limitations.
