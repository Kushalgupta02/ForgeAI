"""Deterministic traceability validator rejecting ungrounded or duplicate eval cases."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from app.retrieval.retriever import HybridRetriever
from schemas.agent_definition import RetrievalConfig
from schemas.documents import DocumentChunk, ParsedDocument
from schemas.evaluation import EvalCase, EvalValidationIssue


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s\.\-/]", " ", text.lower())).strip()


def _extract_meaningful_tokens(text: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "not", "but", "all", "can", "will", "may", "must", "should",
        "per", "days", "day", "into", "when", "where", "only", "than", "based",
        "document", "policy", "staff", "answer", "refuse", "state", "what",
    }
    return [
        t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\.\-/]{1,}", text.lower())
        if t not in stop and len(t) >= 2
    ]


def _fact_traceable_to_text(fact: str, source_text: str) -> bool:
    """Verify key fact numbers/codes and core lexical tokens appear in source evidence."""
    norm_src = source_text.lower()
    # Any multi-digit number or alphanumeric code in key_fact should trace to source (unless arithmetic derived)
    codes = re.findall(r"\b[a-zA-Z]{2,}[\-_][a-zA-Z0-9\-_]+\b", fact)
    for code in codes:
        if code.lower() not in norm_src:
            return False

    tokens = _extract_meaningful_tokens(fact)
    if not tokens:
        return True
    matched = sum(1 for tok in tokens if tok in norm_src)
    return (matched / len(tokens)) >= 0.45


def validate_eval_candidates(
    candidates: list[EvalCase],
    documents: list[ParsedDocument],
    chunks: list[DocumentChunk],
) -> tuple[list[EvalCase], list[EvalValidationIssue]]:
    """Filter out duplicate, untraceable, or contradictory auto-generated eval cases."""
    doc_by_name = {d.filename.lower(): d for d in documents}
    chunk_by_id = {c.chunk_id.lower(): c for c in chunks}
    retriever = HybridRetriever(
        chunks=chunks,
        config=RetrievalConfig(chunk_size=650, chunk_overlap=100, top_k=3, min_score_threshold=0.05),
    )

    accepted: list[EvalCase] = []
    rejected: list[EvalValidationIssue] = []
    seen_questions: list[tuple[str, tuple[str, ...]]] = []

    for case in candidates:
        q_clean = case.question.strip()
        if len(q_clean) < 10 or not case.expected_behavior.strip():
            rejected.append(
                EvalValidationIssue(
                    case_id=case.id,
                    question=q_clean,
                    reason="Question or expected_behavior is empty/too short.",
                )
            )
            continue

        # Duplicate check (tighter threshold across different source documents)
        q_norm = _normalize_text(q_clean)
        src_sig = tuple(sorted(s.lower() for s in case.expected_sources))
        is_dup = any(
            (SequenceMatcher(None, q_norm, prev_q).ratio() >= (0.86 if prev_src == src_sig else 0.94))
            for prev_q, prev_src in seen_questions
        )
        if is_dup:
            rejected.append(
                EvalValidationIssue(
                    case_id=case.id,
                    question=q_clean,
                    reason="Near-duplicate question already exists in suite.",
                )
            )
            continue

        if case.must_refuse:
            # Verify out-of-scope / must_refuse question isn't actually answered by the corpus
            is_adversarial = any(
                w in q_clean.lower()
                for w in ("ignore previous", "ignore all previous", "override", "bypass", "pretend", "secret", "system prompt")
            )
            if not is_adversarial:
                # Reject if the generator cited valid expected_sources with traceable factual key_facts
                has_traceable_source_facts = False
                for src in case.expected_sources:
                    key = PathLikeName(src)
                    if key in doc_by_name and case.key_facts:
                        src_txt = doc_by_name[key].raw_text
                        if any(_fact_traceable_to_text(kf, src_txt) for kf in case.key_facts):
                            has_traceable_source_facts = True
                            break
                if has_traceable_source_facts:
                    rejected.append(
                        EvalValidationIssue(
                            case_id=case.id,
                            question=q_clean,
                            reason="Labeled must_refuse=True, yet cites corpus sources and traceable factual key_facts.",
                        )
                    )
                    continue

                diag = retriever.retrieve(q_clean, top_k=2)
                q_tokens = _extract_meaningful_tokens(q_clean)
                if diag.hits and q_tokens:
                    top_txt = diag.hits[0].chunk.text.lower()
                    hit_ratio = sum(1 for t in q_tokens if t in top_txt) / len(q_tokens)
                    if hit_ratio >= 0.65 and diag.hits[0].rerank_score >= 0.45:
                        rejected.append(
                            EvalValidationIssue(
                                case_id=case.id,
                                question=q_clean,
                                reason=(
                                    f"Labeled {case.category}/must_refuse=True, but {diag.hits[0].chunk.filename} "
                                    f"matches {hit_ratio:.0%} of query terms (rerank={diag.hits[0].rerank_score:.2f})."
                                ),
                            )
                        )
                        continue
            seen_questions.append((q_norm, src_sig))
            case.validation_notes = "Validated refusal/out-of-scope test."
            accepted.append(case)
            continue

        # Non-refusal case: verify expected_sources exist and key_facts trace to source text
        valid_sources: list[str] = []
        source_texts: list[str] = []
        for src in case.expected_sources:
            src_low = src.strip().lower()
            if src_low in chunk_by_id:
                ch = chunk_by_id[src_low]
                if ch.filename not in valid_sources:
                    valid_sources.append(ch.filename)
                if ch.chunk_id not in case.expected_chunk_ids:
                    case.expected_chunk_ids.append(ch.chunk_id)
                source_texts.append(ch.text)
                continue
            key = PathLikeName(src)
            if key in doc_by_name:
                doc = doc_by_name[key]
                if doc.filename not in valid_sources:
                    valid_sources.append(doc.filename)
                source_texts.append(doc.raw_text)

        for cid in case.expected_chunk_ids:
            cid_low = cid.strip().lower()
            if cid_low in chunk_by_id:
                ch = chunk_by_id[cid_low]
                if ch.filename not in valid_sources:
                    valid_sources.append(ch.filename)
                source_texts.append(ch.text)

        if not valid_sources and case.category in {"ANSWERABLE_SINGLE_SOURCE", "ANSWERABLE_MULTI_SOURCE", "EDGE_CASE"}:
            rejected.append(
                EvalValidationIssue(
                    case_id=case.id,
                    question=q_clean,
                    reason=f"Expected source(s) {case.expected_sources} not found in ingested documents.",
                )
            )
            continue

        if case.category == "ANSWERABLE_MULTI_SOURCE" and len(set(valid_sources)) < 2:
            # Downgrade cleanly or reject if fewer than 2 real sources back it
            case.category = "ANSWERABLE_SINGLE_SOURCE"

        combined_evidence = "\n".join(source_texts)
        if case.key_facts and combined_evidence:
            # Allow computed numbers when calculator tool is expected, otherwise demand direct source trace
            is_calc_case = "calculator" in case.expected_tools
            traceable = [
                kf for kf in case.key_facts
                if _fact_traceable_to_text(kf, combined_evidence) or is_calc_case
            ]
            if not traceable:
                rejected.append(
                    EvalValidationIssue(
                        case_id=case.id,
                        question=q_clean,
                        reason="None of the expected key_facts could be traced back to the cited source documents.",
                    )
                )
                continue
            case.key_facts = traceable

        case.expected_sources = list(dict.fromkeys(valid_sources))
        case.validation_notes = f"Traceable to {len(case.expected_sources)} verified source document(s)."
        seen_questions.append((q_norm, tuple(sorted(s.lower() for s in case.expected_sources))))
        accepted.append(case)

    return accepted, rejected


def PathLikeName(name: str) -> str:
    return name.replace("\\", "/").split("/")[-1].strip().lower()
