"""Groundability Guard: flags unsupported brief requests before agent generation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.llm.client import BaseLLMClient, FATAL_LLM_ERRORS, LLMRateLimitError
from app.llm.models import LLMMessage
from app.retrieval.retriever import HybridRetriever
from app.tools.registry import ToolRegistry
from schemas.agent_definition import RetrievalConfig
from schemas.documents import DocumentCapabilityMap, ParsedDocument
from schemas.groundability import CapabilityAssessment, GroundabilityReport, SupportLevel
from schemas.requirements import RequirementsSpec

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


class _CapabilityItem(BaseModel):
    requirement_id: str
    requested_capability: str
    support_level: SupportLevel
    supporting_sources: list[str] = Field(default_factory=list)
    supporting_tools: list[str] = Field(default_factory=list)
    explanation: str
    missing_source_or_gap: Optional[str] = None
    scope_action: str = "keep"


class _GroundabilityOutput(BaseModel):
    assessments: list[_CapabilityItem] = Field(default_factory=list)
    flagged_gaps: list[str] = Field(default_factory=list)
    refined_scope_notes: list[str] = Field(default_factory=list)


_CAP_STOPWORDS = {
    "need", "want", "build", "create", "agent", "assistant", "help", "answer", "answers",
    "questions", "question", "about", "with", "that", "from", "using", "also", "plus",
    "including", "provide", "check", "for", "the", "and", "staff", "policy", "policies",
}


def _extract_candidate_capabilities(brief: str, requirements: RequirementsSpec) -> list[str]:
    cleaned_brief = re.sub(
        r"^\s*(?:i\s+need|we\s+need|build|create)\s+(?:an?\s+)?(?:ai\s+)?(?:agent|assistant)\s+(?:that|to|for)\s+",
        "",
        brief.strip(),
        flags=re.IGNORECASE,
    )
    candidates: list[str] = []
    # Split compound briefs into atomic capability clauses so unsupported add-ons are not masked
    clauses = [
        c.strip(" .;,")
        for c in re.split(r"[,.;\n]+|\bplus\b|\bas\s+well\s+as\b|\band\b", cleaned_brief, flags=re.IGNORECASE)
        if len(c.strip()) >= 8
    ]
    for c in clauses:
        if c not in candidates:
            candidates.append(c)
    for topic in requirements.must_answer_topics:
        t = topic.strip()
        if t and all(t.lower() not in existing.lower() for existing in candidates):
            candidates.append(t)
    return candidates[:10] or [brief.strip()]


def _content_coverage_ratio(capability: str, texts: list[str]) -> float:
    tokens = [
        t for t in re.findall(r"[a-zA-Z0-9]{3,}", capability.lower())
        if t not in _CAP_STOPWORDS
    ]
    if not tokens:
        return 1.0
    combined = " ".join(texts).lower()
    hits = sum(1 for tok in tokens if tok in combined)
    return hits / len(tokens)


class GroundabilityGuard:
    """Checks whether requested capabilities can actually be supported by documents + tools."""

    def __init__(self, llm: Optional[BaseLLMClient] = None) -> None:
        self.llm = llm
        self.registry = ToolRegistry()

    def assess(
        self,
        brief: str,
        requirements: RequirementsSpec,
        capability_map: DocumentCapabilityMap,
        documents: list[ParsedDocument],
    ) -> GroundabilityReport:
        if not documents:
            return GroundabilityReport(
                overall_status="INSUFFICIENT_GROUNDING",
                overall_groundability_score=0.0,
                assessments=[
                    CapabilityAssessment(
                        requirement_id="req_1",
                        requested_capability=brief.strip(),
                        support_level="UNSUPPORTED",
                        explanation="No readable documents were ingested from the provided folder.",
                        missing_source_or_gap="Valid source documents",
                        scope_action="refuse_gap",
                    )
                ],
                unsupported_count=1,
                flagged_gaps=["No readable source documents in folder."],
                can_proceed=False,
                blocking_reason="Document folder contains zero readable files.",
            )

        retriever = HybridRetriever.from_documents(
            documents=documents,
            config=RetrievalConfig(chunk_size=650, chunk_overlap=100, top_k=3, min_score_threshold=0.05),
        )
        candidate_caps = _extract_candidate_capabilities(brief, requirements)

        evidence_packets: list[str] = []
        deterministic_assessments: list[CapabilityAssessment] = []

        for idx, cap in enumerate(candidate_caps, start=1):
            diag = retriever.retrieve(cap, top_k=3)
            top_score = diag.hits[0].rerank_score if diag.hits else 0.0
            snippets = [
                f"[{h.chunk.filename} | {h.chunk.section_title} | score={h.rerank_score}]: {h.chunk.text[:260]}"
                for h in diag.hits
            ]
            evidence_packets.append(
                f"REQ_ID: req_{idx}\nCAPABILITY: {cap}\nRETRIEVAL_TOP_SCORE: {top_score}\n"
                f"MATCHED_SOURCES: {diag.source_filenames}\nEVIDENCE:\n" + ("\n".join(snippets) or "NONE")
            )

            cap_l = cap.lower()
            matching_tools: list[str] = []
            if capability_map.tabular_files and any(w in cap_l for w in ("csv", "part", "catalog", "price", "stock", "sku", "lookup")):
                matching_tools.append("csv_lookup")
            if any(w in cap_l for w in ("calculate", "total", "cost", "quote", "sum", "discount", "margin")):
                matching_tools.append("calculator")
            if any(w in cap_l for w in ("today", "current date", "deadline")):
                matching_tools.append("current_date")
            if any(w in cap_l for w in ("weather", "forecast", "temperature", "wind")):
                matching_tools.append("weather_api")

            coverage = _content_coverage_ratio(cap, [h.chunk.text for h in diag.hits])

            if (top_score >= 0.32 and coverage >= 0.5) or matching_tools:
                level: SupportLevel = "SUPPORTED"
                expl = "Supported by retrieved document evidence" + (
                    f" and tool(s) {', '.join(matching_tools)}" if matching_tools else ""
                )
                gap = None
                action = "keep"
            elif coverage >= 0.25 and diag.source_filenames:
                level = "PARTIALLY_SUPPORTED"
                expl = "Only partial lexical/topic overlap found in documents; verify sub-details."
                gap = f"Incomplete coverage for '{cap}'"
                action = "narrow"
            else:
                level = "UNSUPPORTED"
                expl = "No sufficient evidence found in provided documents or registry tools."
                gap = f"Missing source documentation or tool for: {cap}"
                action = "refuse_gap"

            deterministic_assessments.append(
                CapabilityAssessment(
                    requirement_id=f"req_{idx}",
                    requested_capability=cap,
                    support_level=level,
                    supporting_sources=diag.source_filenames if level != "UNSUPPORTED" else [],
                    supporting_tools=matching_tools,
                    explanation=expl,
                    missing_source_or_gap=gap,
                    scope_action=action,
                )
            )

        assessments = deterministic_assessments
        flagged_gaps: list[str] = [
            a.missing_source_or_gap for a in assessments if a.missing_source_or_gap
        ]
        refined_notes: list[str] = []

        if self.llm is not None:
            prompt_path = _PROMPTS_DIR / "groundability_check.md"
            sys_prompt = (
                prompt_path.read_text(encoding="utf-8")
                if prompt_path.exists()
                else "Verify capability groundability strictly against retrieved evidence."
            )
            tools_desc = [
                f"{m.name}: {m.purpose}" for m in self.registry.list_metadata()
            ]
            user_prompt = (
                f"BRIEF:\n{brief.strip()}\n\n"
                f"DOCUMENT CAPABILITY MAP:\n{json.dumps(capability_map.model_dump(mode='json'), indent=2)}\n\n"
                f"AVAILABLE TOOLS:\n{json.dumps(tools_desc, indent=2)}\n\n"
                "REQUESTED CAPABILITIES & RETRIEVED EVIDENCE:\n"
                + "\n\n---\n".join(evidence_packets)
            )
            try:
                parsed, _ = self.llm.complete_structured(
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    response_model=_GroundabilityOutput,
                    temperature=0.0,
                    max_tokens=1600,
                )
                if parsed.assessments:
                    assessments = [
                        CapabilityAssessment(**item.model_dump()) for item in parsed.assessments
                    ]
                flagged_gaps = parsed.flagged_gaps or [
                    a.missing_source_or_gap or a.explanation
                    for a in assessments
                    if a.support_level != "SUPPORTED"
                ]
                refined_notes = parsed.refined_scope_notes
            except (FATAL_LLM_ERRORS + (LLMRateLimitError,)):
                raise
            except Exception:
                pass

        for item in assessments:
            if item.support_level == "UNSUPPORTED" and not refined_notes:
                refined_notes.append(
                    f"Exclude/refuse '{item.requested_capability}' — missing source: {item.missing_source_or_gap or 'no corpus evidence'}."
                )
            elif item.support_level == "PARTIALLY_SUPPORTED":
                note = f"Narrow '{item.requested_capability}' strictly to facts present in {', '.join(item.supporting_sources) or 'available documents'}."
                if note not in refined_notes:
                    refined_notes.append(note)

        sup = sum(1 for a in assessments if a.support_level == "SUPPORTED")
        part = sum(1 for a in assessments if a.support_level == "PARTIALLY_SUPPORTED")
        unsup = sum(1 for a in assessments if a.support_level == "UNSUPPORTED")
        total = max(1, len(assessments))
        score = round((sup + 0.5 * part) / total, 3)

        if sup == 0 and part == 0:
            status = "INSUFFICIENT_GROUNDING"
            can_proceed = False
            blocking = (
                "None of the requested capabilities are supported by the uploaded documents or tools. "
                "Upload relevant source documents or revise the brief."
            )
        elif unsup > 0 or part > 0:
            status = "PARTIALLY_GROUNDED"
            can_proceed = True
            blocking = None
        else:
            status = "FULLY_GROUNDED"
            can_proceed = True
            blocking = None

        return GroundabilityReport(
            overall_status=status,
            overall_groundability_score=score,
            assessments=assessments,
            supported_count=sup,
            partially_supported_count=part,
            unsupported_count=unsup,
            flagged_gaps=flagged_gaps,
            refined_scope_notes=refined_notes,
            can_proceed=can_proceed,
            blocking_reason=blocking,
        )


def apply_groundability_refinements(
    requirements: RequirementsSpec,
    report: GroundabilityReport,
) -> RequirementsSpec:
    """Update RequirementsSpec so unsupported capabilities are removed from active scope and moved to refusal rules."""
    updated = requirements.model_copy(deep=True)
    unsupported_tokens: list[str] = []
    for item in report.assessments:
        if item.support_level == "UNSUPPORTED":
            label = f"{item.requested_capability} (unsupported: {item.missing_source_or_gap or 'no supporting source'})"
            if label not in updated.out_of_scope_topics:
                updated.out_of_scope_topics.append(label)
            if item.requested_capability not in updated.must_refuse_topics:
                updated.must_refuse_topics.append(item.requested_capability)
            toks = [t for t in re.findall(r"[a-zA-Z0-9]{4,}", item.requested_capability.lower()) if t not in _CAP_STOPWORDS]
            unsupported_tokens.extend(toks)
        elif item.support_level == "PARTIALLY_SUPPORTED" and item.missing_source_or_gap:
            constraint = f"For '{item.requested_capability}', answer only covered aspects and explicitly disclose gap: {item.missing_source_or_gap}."
            if constraint not in updated.grounding_constraints:
                updated.grounding_constraints.append(constraint)

    if unsupported_tokens:
        unsup_set = set(unsupported_tokens)

        def _is_unsupported_topic(topic: str) -> bool:
            topic_toks = [
                t for t in re.findall(r"[a-zA-Z0-9]{4,}", topic.lower().replace("_", " "))
                if t not in _CAP_STOPWORDS
            ]
            if not topic_toks:
                return False
            hits = sum(1 for tok in topic_toks if tok in unsup_set)
            return (hits / len(topic_toks)) >= 0.5

        updated.must_answer_topics = [t for t in updated.must_answer_topics if not _is_unsupported_topic(t)]
        updated.in_scope_topics = [t for t in updated.in_scope_topics if not _is_unsupported_topic(t)]
        if "Refined by Groundability Guard" not in updated.scope:
            updated.scope += f" [Refined by Groundability Guard: excludes {len(report.flagged_gaps)} unsupported gap(s).]"
    return updated
