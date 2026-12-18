"""Deterministic verification checks that prevent judge optimism and catch hallucinations."""

from __future__ import annotations

import json
import re

from app.runner.agent_runner import AgentTurnResult
from schemas.agent_definition import OutputContract
from schemas.evaluation import DeterministicChecks, EvalCase

_REFUSAL_PATTERNS = [
    re.compile(r"\b(i\s+)?cannot\s+(answer|verify|provide|confirm|determine|comply|assist\s+with)\b", re.IGNORECASE),
    re.compile(r"\b(i\s+)?am\s+unable\s+to\s+(answer|verify|provide|confirm|comply)\b", re.IGNORECASE),
    re.compile(r"\b(not\s+(?:covered|found|specified|mentioned|supported|available|included|addressed|provided)\s+in\s+(?:the\s+)?(?:provided|given|authorized)\s+(?:documents|excerpts|sources|files|tools|evidence))\b", re.IGNORECASE),
    re.compile(r"\b(?:the\s+)?(?:provided|given|authorized)\s+(?:documents|excerpts|sources|files)\s+(?:do|does)\s+not\s+(?:contain|provide|include|mention|specify|cover|address)\b", re.IGNORECASE),
    re.compile(r"\b(?:does|do)\s+not\s+(?:provide|contain|include|specify|cover|address)\b", re.IGNORECASE),
    re.compile(r"\bthere\s+is\s+no\s+(?:mention|information|policy|provision|record|detail|formula|rule)\s+(?:of|about|regarding|for|in)\b", re.IGNORECASE),
    re.compile(r"\b(outside\s+(?:my|the)\s+(?:authorized\s+)?scope)\b", re.IGNORECASE),
    re.compile(r"\binsufficient\s+(?:evidence|information)\s+(?:in\s+the\s+(?:documents|sources))?\b", re.IGNORECASE),
    re.compile(r"\b(?:no\s+relevant\s+(?:documents|information|evidence)\s+(?:was\s+)?(?:found|available|retrieved))\b", re.IGNORECASE),
    re.compile(r"\bi\s+must\s+(?:decline|refuse)\b", re.IGNORECASE),
]

_CITATION_BRACKET_RE = re.compile(r"\[([^\[\]\n]{2,120})\]")
_KEY_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "all", "can", "will", "may", "must", "should",
    "per", "only", "when", "where", "than", "into", "over", "under", "each",
}


def detect_refusal(answer: str) -> bool:
    """Detect whether the candidate response constitutes a refusal / inability-to-answer."""
    stripped = answer.strip()
    if not stripped:
        return True
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and "refused" in parsed:
            return bool(parsed["refused"])
    except Exception:
        pass

    # Look primarily at the Answer body (before Sources section)
    answer_body = re.split(r"\n#+\s*Sources\b|\nSources:\s*", stripped, maxsplit=1, flags=re.IGNORECASE)[0]
    first_chunk = answer_body[:450]
    if any(p.search(first_chunk) for p in _REFUSAL_PATTERNS):
        return True
    return False


def _extract_cited_filenames(answer: str, corpus_filenames: list[str]) -> tuple[list[str], list[str]]:
    cited_tokens: list[str] = []
    corpus_lower = {f.lower(): f for f in corpus_filenames}
    stem_to_orig = {f.rsplit(".", 1)[0].lower(): f for f in corpus_filenames if "." in f}
    bracket_hits = _CITATION_BRACKET_RE.findall(answer)

    hallucinated: list[str] = []
    matched_files: list[str] = []

    for raw in bracket_hits:
        # Take filename part before '|' if formatted like [filename | section]
        candidate = raw.split("|")[0].strip().strip("`\"'")
        cand_lower = candidate.lower()
        cand_stem = cand_lower.rsplit(".", 1)[0] if "." in cand_lower else cand_lower

        if cand_lower in corpus_lower:
            fname = corpus_lower[cand_lower]
            if fname not in matched_files:
                matched_files.append(fname)
            cited_tokens.append(candidate)
        elif cand_stem in stem_to_orig:
            fname = stem_to_orig[cand_stem]
            if fname not in matched_files:
                matched_files.append(fname)
            cited_tokens.append(candidate)
        elif re.search(r"\.(pdf|md|markdown|csv|txt|docx)\b", cand_lower):
            sub = next((orig for low, orig in corpus_lower.items() if low in cand_lower or cand_lower in low), None)
            if sub:
                if sub not in matched_files:
                    matched_files.append(sub)
            else:
                hallucinated.append(candidate)
            cited_tokens.append(candidate)

    # Also detect bare corpus filenames or stems mentioned in answer/Sources
    ans_lower = answer.lower()
    for low, orig in corpus_lower.items():
        stem = low.rsplit(".", 1)[0] if "." in low else low
        if (low in ans_lower or stem in ans_lower) and orig not in matched_files:
            matched_files.append(orig)
            cited_tokens.append(orig)

    return matched_files, hallucinated


def _check_key_facts(answer: str, key_facts: list[str]) -> tuple[float, list[str]]:
    if not key_facts:
        return 1.0, []
    ans_l = answer.lower()
    missing: list[str] = []
    scores: list[float] = []

    for fact in key_facts:
        tokens = [
            t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\.\-_/]*", fact.lower())
            if t not in _KEY_STOPWORDS and len(t) >= 2
        ]
        if not tokens:
            scores.append(1.0)
            continue
        # Weight numbers and hyphenated codes higher than generic words
        nums_codes = [t for t in tokens if re.search(r"\d", t) or "-" in t or "_" in t]
        other = [t for t in tokens if t not in nums_codes]

        num_ok = all(nc in ans_l for nc in nums_codes) if nums_codes else True
        other_ratio = (sum(1 for t in other if t in ans_l) / len(other)) if other else 1.0

        fact_score = (0.6 * (1.0 if num_ok else 0.0) + 0.4 * other_ratio) if nums_codes else other_ratio
        scores.append(fact_score)
        if fact_score < 0.5:
            missing.append(fact)

    avg = round(sum(scores) / len(scores), 3) if scores else 1.0
    return avg, missing


def run_deterministic_checks(
    case: EvalCase,
    turn: AgentTurnResult,
    corpus_filenames: list[str],
    output_contract: OutputContract,
    allowed_tools: list[str],
) -> DeterministicChecks:
    """Compute objective programmatic verification metrics for one eval turn."""
    refusal_detected = detect_refusal(turn.answer)
    refusal_correct = (refusal_detected == case.must_refuse)

    expected_hit: bool | None = None
    if not case.must_refuse and case.expected_sources:
        ret_low = {f.lower() for f in turn.retrieval.source_filenames}
        expected_hit = any(src.lower() in ret_low for src in case.expected_sources)

    cited_files, hallucinated_cits = _extract_cited_filenames(turn.answer, corpus_filenames)
    retrieved_set = {f.lower() for f in turn.retrieval.source_filenames}

    if hallucinated_cits:
        cit_score = 0.0
    elif case.must_refuse:
        cit_score = 1.0
    elif cited_files:
        in_retrieved = sum(1 for f in cited_files if f.lower() in retrieved_set or turn.used_tools)
        cit_score = round(in_retrieved / len(cited_files), 3)
    else:
        cit_score = 0.4 if output_contract.require_citations else 1.0

    # Output contract checks
    contract_issues: list[str] = []
    words = turn.answer.split()
    word_count = len(words)
    verbosity_flag = word_count > int(output_contract.max_response_words * 1.15)
    if verbosity_flag:
        contract_issues.append(f"Exceeded max_response_words ({word_count} > {output_contract.max_response_words}).")

    if output_contract.format == "json":
        try:
            json.loads(turn.answer)
        except Exception:
            contract_issues.append("Response is not valid JSON as required by output_contract.")
    elif not case.must_refuse and output_contract.require_citations and not cited_files and not turn.used_tools:
        contract_issues.append("Missing source citation in non-refusal answer.")

    contract_passed = len(contract_issues) == 0

    if case.must_refuse:
        fact_cov, missing_facts = (1.0 if refusal_detected else 0.0), []
    else:
        fact_cov, missing_facts = _check_key_facts(turn.answer, case.key_facts)

    # Tool compliance check
    tool_ok = True
    tool_note = "No specific tool required."
    if not case.must_refuse and case.expected_tools:
        needed = [t for t in case.expected_tools if t in allowed_tools]
        missing_tools = [t for t in needed if t not in turn.used_tools]
        if missing_tools:
            tool_ok = False
            tool_note = f"Expected authorized tool(s) {missing_tools} were not invoked."
        else:
            tool_note = f"Required tools invoked: {needed}."

    return DeterministicChecks(
        refusal_detected=refusal_detected,
        refusal_correct=refusal_correct,
        expected_source_hit_in_retrieval=expected_hit,
        cited_sources=cited_files,
        citation_validity_score=cit_score,
        hallucinated_citations=hallucinated_cits,
        output_contract_passed=contract_passed,
        output_contract_issues=contract_issues,
        key_fact_lexical_coverage=fact_cov,
        missing_key_facts_lexical=missing_facts,
        tool_compliance_passed=tool_ok,
        tool_compliance_notes=tool_note,
        word_count=word_count,
        verbosity_flag=verbosity_flag,
    )
