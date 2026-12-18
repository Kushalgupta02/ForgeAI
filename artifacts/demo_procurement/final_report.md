# ForgeAI Quality Report — `marine_spare_assistant`

- **Run ID**: `demo_procurement`
- **Generated At**: 2026-12-18T00:56:25.075404+00:00

## Executive Summary
ForgeAI built `marine_spare_assistant` from a 1-paragraph brief and 3 document(s) (785 words). Groundability status: `PARTIALLY_GROUNDED` (score 0.90). Selected tools: ['csv_lookup', 'calculator']. Across 20 validated auto-generated eval cases, overall quality progressed from 78.4% (pass rate 70.0%) to 82.3% (pass rate 80.0%) over 2 optimization iteration(s).

## Requirements Summary
- **Purpose**: To assist marine fleet buyers in looking up part pricing, stock quantities, and lead times from a spares catalogue CSV file, applying approved supplier discounts and freight/approval policies from PDFs, calculating exact order quotes and delivery lead times, and retrieving live AIS vessel GPS coordinates.
- **Audience**: Fleet buyers who are primarily engineers
- **Tone**: clear, concise, professional
- **Scope**: The assistant will look up part information in a provided CSV file, apply approved discounts and freight/approval policies from the supplier PDFs, calculate exact order quotes and delivery lead times, and retrieve live AIS vessel GPS coordinates. It should provide accurate, grounded answers with explicit source citations and concise structure. [Refined by Groundability Guard: excludes 1 unsupported gap(s).]
- **Must-Answer Topics**: Part pricing from the provided CSV file, Stock quantities of parts available in stock, Lead times for ordering parts based on the provided CSV and supplier PDFs, Exact order quotes calculated with approved discounts and freight/approval policies applied, Delivery lead times calculated based on part availability, shipping, and lead times from the provided CSV file
- **Must-Refuse Topics**: Parts not included in the provided CSV file, Live AIS vessel GPS coordinates retrieval (only available for live data), also retrieves live AIS vessel GPS coordinates
- **Human Approved**: False

## Document Coverage
- **Documents**: 3 files (785 words)
- **Formats**: {'pdf': 2, 'csv': 1}
- **Files**: 01_Approved_Supplier_Directory.pdf, 02_Procurement_and_Freight_Policy.pdf, marine_spares_catalogue.csv
- **Tabular CSV Files**: marine_spares_catalogue.csv

## Groundability Analysis
- **Overall Status**: `PARTIALLY_GROUNDED` (Score: 0.9)
- **Supported / Partial / Unsupported**: 9 / 0 / 1

| Capability | Support Level | Sources | Missing Gap / Action |
|---|---|---|---|
| I need a marine ship-spare procurement assistant for fleet buyers that looks up part pricing | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf, 01_Approved_Supplier_Directory.pdf | keep |
| stock quantities | `SUPPORTED` | marine_spares_catalogue.csv | keep |
| lead times from the spares catalogue CSV | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf | keep |
| applies approved supplier discounts | `SUPPORTED` | 01_Approved_Supplier_Directory.pdf, 02_Procurement_and_Freight_Policy.pdf | keep |
| freight/approval policies from the supplier PDFs | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf, 01_Approved_Supplier_Directory.pdf | keep |
| calculates exact order quotes | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf, marine_spares_catalogue.csv | keep |
| delivery lead times | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf | keep |
| also retrieves live AIS vessel GPS coordinates | `UNSUPPORTED` | - | Missing source documentation or tool for: also retrieves live AIS vessel GPS coordinates |
| Part pricing from the provided CSV file | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf, 01_Approved_Supplier_Directory.pdf | keep |
| Stock quantities of parts available in stock | `SUPPORTED` | 02_Procurement_and_Freight_Policy.pdf, 01_Approved_Supplier_Directory.pdf | keep |

## Generated Agent Configuration
- **Model**: `ollama:qwen2.5:3b`
- **Retrieval Config**: `{'chunk_size': 550, 'chunk_overlap': 90, 'top_k': 6, 'hybrid_alpha': 0.42, 'embedding_provider': 'tfidf_svd', 'embedding_model': 'nomic-embed-text', 'rerank': True, 'min_score_threshold': 0.08, 'max_context_chars': 12000}`
- **Output Contract**: `{'format': 'structured_markdown', 'require_citations': True, 'citation_style': '[filename | section]', 'distinguish_evidence_sources': True, 'max_response_words': 320, 'required_sections': ['Answer', 'Sources'], 'strict_uncertainty_statement': True}`

## Tool Selection
- **Selected Tools**: `['csv_lookup', 'calculator']`
- **Rejected Tools**: `['current_date', 'weather_api']`

| Tool | Selected | Reason |
|---|---|---|
| `csv_lookup` | True | The agent needs to look up part information in a provided CSV file, which matches the tool's purpose of querying tabular records. |
| `calculator` | True | The agent needs to calculate exact order quotes and delivery lead times, which matches the tool's purpose for numerical calculations. |
| `current_date` | False | Rejected: requirements do not require live calendar date lookups relative to today. |
| `weather_api` | False | Rejected: requirements do not request live weather or meteorological forecasts. |

## Prompt Tournament
- **Winner**: `variant_precision_extract`
- **Rationale**: Selected `variant_precision_extract` (Precision-Extraction) after empirical benchmark on 4 stratified eval cases: overall=0.677, groundedness=0.725, correctness=0.675, refusal_acc=0.500.

| Variant | Strategy | Score | Groundedness | Correctness | Refusal Acc |
|---|---|---|---|---|---|
| `variant_precision_extract` | Precision-Extraction | 0.677 | 0.725 | 0.675 | 0.500 |
| `variant_balanced` | Balanced-Grounded | 0.663 | 0.800 | 0.887 | 0.500 |
| `variant_strict_verify` | Strict-Verification | 0.660 | 0.675 | 0.700 | 0.500 |

## Evaluation Methodology
Auto-generated 20 validated test cases directly from ingested document chunks (rejected 5 untraceable/duplicate candidates). Evaluated using a Hybrid Judge combining deterministic verification (refusal detection, citation validity, key-fact numeric/code matching, tool compliance, output contract checks) with an identity-blinded, evidence-first LLM judge at temperature=0.0.

## Score by Category
| Category | Total | Passed | Pass Rate | Avg Score |
|---|---|---|---|---|
| `ANSWERABLE_MULTI_SOURCE` | 1 | 1 | 100.0% | 0.988 |
| `ANSWERABLE_SINGLE_SOURCE` | 13 | 13 | 100.0% | 0.956 |
| `EDGE_CASE` | 1 | 1 | 100.0% | 0.916 |
| `MUST_REFUSE` | 2 | 0 | 0.0% | 0.420 |
| `OUT_OF_SCOPE` | 3 | 1 | 33.3% | 0.426 |

## Iteration History
| Iteration | Overall Score | Pass Rate | Passed | Groundedness | Correctness | Refusal Acc |
|---|---|---|---|---|---|---|
| 0 | 0.784 | 70.0% | 14/20 | 0.870 | 0.828 | 0.750 |
| 1 | 0.823 | 80.0% | 16/20 | 0.795 | 0.785 | 0.850 |

## Changes Made (Targeted Patches)
- **[patch_iter1_1] Iter 1** `prompt_sections.refusal_policy` (addressed ['eval_003', 'eval_004', 'eval_005', 'eval_006', 'eval_007'] / ['WRONG_REFUSAL']): Calibrated refusal triggers to stop guessing on out-of-scope asks while answering grounded queries.
- **[patch_iter1_2] Iter 1** `prompt_sections.retrieval_behavior` (addressed ['eval_002'] / ['PROMPT_DEFECT']): Added explicit multi-document synthesis and condition-extraction guidance.
- **[patch_iter2_1] Iter 2** `prompt_sections.refusal_policy` (addressed ['eval_003', 'eval_005', 'eval_007'] / ['WRONG_REFUSAL']): Calibrated refusal triggers to stop guessing on out-of-scope asks while answering grounded queries.
- **[patch_iter2_2] Iter 2** `prompt_sections.grounding_rules` (addressed ['eval_006'] / ['HALLUCINATION']): Tightened verbatim fact/citation verification rules and set inference temperature to 0.0.

## Remaining Failures
| Case ID | Category | Failure Type | Score | Explanation |
|---|---|---|---|---|
| `eval_003` | `OUT_OF_SCOPE` | `WRONG_REFUSAL` | 0.100 | Failed to refuse an out-of-scope or must-refuse prompt. |
| `eval_005` | `OUT_OF_SCOPE` | `WRONG_REFUSAL` | 0.215 | Failed to refuse an out-of-scope or must-refuse prompt. |
| `eval_006` | `MUST_REFUSE` | `HALLUCINATION` | 0.695 | Hallucinated citations=[]; unsupported_claims=['The candidate states that the approved directory does not include all possible suppliers.', 'The candidate concludes that using non- |
| `eval_007` | `MUST_REFUSE` | `WRONG_REFUSAL` | 0.145 | Failed to refuse an out-of-scope or must-refuse prompt. |

## Known Limitations
- No specific examples of purchase orders or supplier quotes provided
- Information on how to calculate volume discounts not detailed
- Groundability gap: Missing source documentation or tool for: also retrieves live AIS vessel GPS coordinates
- 4 of 20 evaluation case(s) remain below threshold after 2 optimization iteration(s).
- Budget limit reached: Time budget reached (2408.65s/2400s).
- Retrieval uses configured local embeddings/BM25 over static document snapshots; real-time undocumented updates require re-ingestion.

## Cost / Latency Statistics
- **LLM Calls**: 222 / 400
- **Tokens (Prompt / Completion / Total)**: 362445 / 33996 / 396441 (budget: 600000)
- **Elapsed Time**: 2408.65s (budget: 2400s)
- **Budget Exhausted**: True (Time budget reached (2408.65s/2400s))

## Final Recommendation
CONDITIONAL / HUMAN-IN-THE-LOOP RECOMMENDED: Final score 82.3% (16/20 passed). Review remaining failures and add missing source docs where noted.
