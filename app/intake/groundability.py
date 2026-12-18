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
    "must", "should", "accurately", "keep", "concise", "cite", "document", "sections",
    "refuse", "requests", "customers", "engineers", "users", "support",
}


def _meaningful_tokens(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
        if t not in _CAP_STOPWORDS
    ]


def _extract_candidate_capabilities(brief: str, requirements: RequirementsSpec) -> list[str]:
    cleaned_brief = re.sub(
        r"^\s*(?:i\s+need|we\s+need|build|create)\s+(?:an?\s+)?[^.?!]{0,60}?\b(?:agent|assistant)\b\s*(?:that|to|for)?\s*",
        "",
        brief.strip(),
        flags=re.IGNORECASE,
    )
    cleaned_brief = re.sub(
        r"\b(?:it|the assistant|the agent)\s+(?:must|should|will|can)\s+(?:also\s+)?(?:answer\s+questions\s+(?:accurately\s+)?about|check|provide|handle)?\s*",
        " ",
        cleaned_brief,
        flags=re.IGNORECASE,
    )
    candidates: list[str] = []
    # Split compound briefs into atomic capability clauses while skipping tiny non-capability fragments like 'customers'
    clauses = [
        c.strip(" .;,:")
        for c in re.split(r"[,.;\n]+|\bplus\b|\bas\s+well\s+as\b|\band\b", cleaned_brief, flags=re.IGNORECASE)
        if len(c.strip(" .;,")) >= 10
    ]
    for c in clauses:
        if len(_meaningful_tokens(c)) < 2:
            continue
        if re.match(r"^(?:keep answers|cite document|only answer)\b", c, flags=re.IGNORECASE):
            continue
        if c not in candidates:
            candidates.append(c)
    for topic in requirements.must_answer_topics:
        t = topic.strip()
        if t and len(_meaningful_tokens(t)) >= 1 and all(t.lower() not in existing.lower() for existing in candidates):
            candidates.append(t)
    return candidates[:12] or [brief.strip()]


_NEGATION_RE = re.compile(
    r"\b(?:does not|do not|cannot|can't|not provide|no access|unavailable|not available|"
    r"excluded|outside scope|not supported|not contain|does not contain|must decline)\b",
    re.IGNORECASE,
)
_LIVE_OP_RE = re.compile(
    r"\b(?:live|real[- ]?time|telemetry|ais|gps)\b|\bindividual\s+(?:customer|tenant|user)\b.{0,30}\b(?:record|records|invoice|payment|status|ticket)\b",
    re.IGNORECASE,
)


def _is_negated_or_unavailable(capability: str, chunk_texts: list[str], matching_tools: list[str]) -> bool:
    """Detect when lexical matches come only from 'does NOT provide' disclaimers or live APIs lacking tools."""
    if matching_tools:
        return False
    if _LIVE_OP_RE.search(capability) and not re.match(r"^(?:refuse|decline|reject)\b", capability.strip(), re.I):
        return True
    tokens = _meaningful_tokens(capability)
    if len(tokens) < 2:
        return False
    matched_lines: list[str] = []
    for txt in chunk_texts:
        for line in re.split(r"[\n.;]+", txt):
            line_l = line.lower()
            hits = sum(1 for tok in tokens if tok in line_l)
            if hits >= max(2, len(tokens) // 2):
                matched_lines.append(line)
    if matched_lines and all(_NEGATION_RE.search(ln) for ln in matched_lines):
        return True
    return False


def _content_coverage_ratio(capability: str, texts: list[str]) -> float:
    tokens = _meaningful_tokens(capability)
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
        negated_req_ids: set[str] = set()

        for idx, cap in enumerate(candidate_caps, start=1):
            diag = retriever.retrieve(cap, top_k=3)
            top_score = diag.hits[0].rerank_score if diag.hits else 0.0
            snippets = [
                f"[{h.chunk.filename} | {h.chunk.section_title} | score={h.rerank_score}]: {h.chunk.text[:480]}"
                for h in diag.hits
            ]
            evidence_packets.append(
                f"REQ_ID: req_{idx}\nCAPABILITY: {cap}\nRETRIEVAL_TOP_SCORE: {top_score}\n"
                f"MATCHED_SOURCES: {diag.source_filenames}\nEVIDENCE:\n" + ("\n".join(snippets) or "NONE")
            )

            cap_l = cap.lower()
            is_refusal_directive = bool(re.match(r"^(?:refuse|decline|reject|do not answer)\b", cap_l.strip()))
            matching_tools: list[str] = []
            if not is_refusal_directive:
                if capability_map.tabular_files and any(w in cap_l for w in ("csv", "part", "catalog", "price", "stock", "sku", "lookup")):
                    matching_tools.append("csv_lookup")
                if any(w in cap_l for w in ("calculate", "total", "cost", "quote", "sum", "discount", "margin")):
                    matching_tools.append("calculator")
                if any(w in cap_l for w in ("today", "current date", "deadline")):
                    matching_tools.append("current_date")
                if any(w in cap_l for w in ("weather", "forecast", "temperature", "wind")):
                    matching_tools.append("weather_api")

            chunk_texts = [h.chunk.text for h in diag.hits]
            coverage = _content_coverage_ratio(cap, chunk_texts)
            negated_only = _is_negated_or_unavailable(cap, chunk_texts, matching_tools)

            if negated_only:
                negated_req_ids.add(f"req_{idx}")
                level: SupportLevel = "UNSUPPORTED"
                expl = "Source documents explicitly state this operational capability is unavailable or unsupported without external live access."
                gap = f"Missing live operational source or tool for: {cap}"
                action = "refuse_gap"
            elif (top_score >= 0.32 and coverage >= 0.5) or matching_tools:
                level = "SUPPORTED"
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
                    det_by_id = {d.requirement_id: d for d in deterministic_assessments}
                    det_by_cap = {d.requested_capability.lower(): d for d in deterministic_assessments}
                    merged: list[CapabilityAssessment] = []
                    for item in parsed.assessments:
                        cand = CapabilityAssessment(**item.model_dump())
                        det = det_by_id.get(cand.requirement_id) or det_by_cap.get(cand.requested_capability.lower())
                        if det is not None:
                            # Safety ceiling: small LLMs must not override explicit doc exclusions or missing live ops to SUPPORTED
                            if det.requirement_id in negated_req_ids or (
                                det.support_level == "UNSUPPORTED"
                                and cand.support_level == "SUPPORTED"
                                and not cand.supporting_tools
                            ):
                                cand.support_level = "UNSUPPORTED"
                                cand.supporting_sources = []
                                cand.supporting_tools = []
                                cand.missing_source_or_gap = (
                                    cand.missing_source_or_gap
                                    or det.missing_source_or_gap
                                    or f"Missing source documentation or tool for: {cand.requested_capability}"
                                )
                                cand.scope_action = "refuse_gap"
                            # Deterministic evidence floor: small LLMs must not false-downgrade strongly retrieved/tool-backed capabilities to UNSUPPORTED
                            elif det.support_level == "SUPPORTED" and cand.support_level == "UNSUPPORTED":
                                cand.support_level = "SUPPORTED"
                                cand.supporting_sources = list(det.supporting_sources)
                                cand.supporting_tools = list(det.supporting_tools)
                                cand.explanation = det.explanation
                                cand.missing_source_or_gap = None
                                cand.scope_action = "keep"
                            elif det.support_level == "SUPPORTED" and not cand.supporting_sources and det.supporting_sources:
                                cand.supporting_sources = list(det.supporting_sources)
                            elif det.support_level == "PARTIALLY_SUPPORTED" and cand.support_level == "UNSUPPORTED":
                                cand.support_level = "PARTIALLY_SUPPORTED"
                                cand.supporting_sources = list(det.supporting_sources)
                                cand.scope_action = "narrow"
                        merged.append(cand)
                    # Preserve any deterministic requirement accidentally dropped by the LLM output
                    seen_ids = {m.requirement_id for m in merged}
                    for det in deterministic_assessments:
                        if det.requirement_id not in seen_ids:
                            merged.append(det)
                    assessments = merged
                flagged_gaps = [
                    a.missing_source_or_gap or a.explanation
                    for a in assessments
                    if a.support_level != "SUPPORTED"
                ]
                if not flagged_gaps and parsed.flagged_gaps:
                    flagged_gaps = [
                        g for g in parsed.flagged_gaps if any(a.support_level != "SUPPORTED" for a in assessments)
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
