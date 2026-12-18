"""Intake interviewer: generates 0-5 clarifying questions and structured RequirementsSpec."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from app.llm.client import BaseLLMClient, FATAL_LLM_ERRORS, LLMRateLimitError
from app.llm.models import LLMMessage
from schemas.documents import DocumentCapabilityMap
from schemas.requirements import ClarifyingAnswer, ClarifyingQuestion, RequirementsSpec

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


def _load_prompt(name: str, fallback: str) -> str:
    path = _PROMPTS_DIR / name
    return path.read_text(encoding="utf-8") if path.exists() else fallback


class _ClarifyingQuestionsOutput(BaseModel):
    questions: list[ClarifyingQuestion] = Field(default_factory=list, max_length=5)


def _slug_name_from_brief(brief: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", brief.lower())
    stop = {"i", "need", "an", "a", "the", "agent", "assistant", "that", "for", "to", "and", "of", "answers", "questions"}
    kept = [w for w in words if w not in stop][:4]
    return "_".join(kept) + "_agent" if kept else "forgeai_agent"


class IntakeInterviewer:
    """Inspects the brief + Document Capability Map and produces RequirementsSpec."""

    def __init__(self, llm: Optional[BaseLLMClient] = None) -> None:
        self.llm = llm

    def generate_questions(
        self,
        brief: str,
        capability_map: DocumentCapabilityMap,
        max_questions: int = 5,
    ) -> list[ClarifyingQuestion]:
        max_q = max(0, min(max_questions, 5))
        if max_q == 0:
            return []

        if self.llm is not None:
            sys_prompt = _load_prompt(
                "intake_questions.md",
                "Generate 0 to 5 concise clarifying questions only for genuine ambiguities.",
            )
            user_prompt = (
                f"AGENT BRIEF:\n{brief.strip()}\n\n"
                f"DOCUMENT CAPABILITY MAP:\n{json.dumps(capability_map.model_dump(mode='json'), indent=2)}\n\n"
                f"Return at most {max_q} questions in JSON field `questions`."
            )
            try:
                parsed, _ = self.llm.complete_structured(
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    response_model=_ClarifyingQuestionsOutput,
                    temperature=0.1,
                    max_tokens=1100,
                )
                return parsed.questions[:max_q]
            except (FATAL_LLM_ERRORS + (LLMRateLimitError,)):
                raise
            except Exception:
                pass

        # Deterministic fallback heuristics for offline tests / failed LLM call
        questions: list[ClarifyingQuestion] = []
        brief_l = brief.lower()
        if not any(w in brief_l for w in ("staff", "engineer", "manager", "team", "customer", "crew", "buyer", "user")):
            questions.append(
                ClarifyingQuestion(
                    question_id="q1",
                    dimension="audience",
                    question="Who is the primary intended audience for this assistant?",
                    why_needed="Audience determines terminology depth and internal vs external policy framing.",
                    default_assumption="Internal staff and operational stakeholders",
                )
            )
        if not any(w in brief_l for w in ("tone", "formal", "concise", "friendly", "strict")):
            questions.append(
                ClarifyingQuestion(
                    question_id=f"q{len(questions) + 1}",
                    dimension="tone",
                    question="What communication tone and response length do you prefer?",
                    why_needed="Ensures responses match operational expectations.",
                    default_assumption="Concise, professional, factual, with explicit citations",
                )
            )
        if not any(w in brief_l for w in ("refuse", "out of scope", "decline", "don't answer")):
            questions.append(
                ClarifyingQuestion(
                    question_id=f"q{len(questions) + 1}",
                    dimension="refusal_behavior",
                    question="When a question falls outside the provided documents, should the agent strictly refuse or suggest escalation?",
                    why_needed="Controls refusal boundary and avoids speculation.",
                    default_assumption="Strictly refuse unsupported claims and state exactly what source/topic is missing.",
                )
            )
        return questions[:max_q]

    def collect_answers(
        self,
        questions: list[ClarifyingQuestion],
        unattended: bool = True,
        provided_answers: Optional[dict[str, str]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
    ) -> list[ClarifyingAnswer]:
        """Resolve clarifying questions via interactive prompt, preset answers, or unattended defaults."""
        answers: list[ClarifyingAnswer] = []
        preset = provided_answers or {}

        for idx, q in enumerate(questions, start=1):
            if q.question_id in preset and preset[q.question_id].strip():
                answers.append(
                    ClarifyingAnswer(
                        question_id=q.question_id,
                        question=q.question,
                        answer=preset[q.question_id].strip(),
                        used_default=False,
                    )
                )
            elif unattended:
                answers.append(
                    ClarifyingAnswer(
                        question_id=q.question_id,
                        question=q.question,
                        answer=q.default_assumption,
                        used_default=True,
                    )
                )
            else:
                ask = input_fn or input
                prompt_txt = (
                    f"\n[{idx}/{len(questions)}] ({q.dimension}) {q.question}\n"
                    f"  Default assumption [Enter to accept]: {q.default_assumption}\n> "
                )
                raw = ask(prompt_txt).strip()
                used_default = not bool(raw)
                answers.append(
                    ClarifyingAnswer(
                        question_id=q.question_id,
                        question=q.question,
                        answer=raw or q.default_assumption,
                        used_default=used_default,
                    )
                )
        return answers

    def synthesize_requirements(
        self,
        brief: str,
        capability_map: DocumentCapabilityMap,
        qa_list: list[ClarifyingAnswer],
    ) -> RequirementsSpec:
        """Compile structured RequirementsSpec from brief, docs, and clarifying Q&A."""
        if self.llm is not None:
            sys_prompt = _load_prompt(
                "requirements_synthesis.md",
                "Synthesize a complete, grounded RequirementsSpec JSON object.",
            )
            user_prompt = (
                f"BRIEF:\n{brief.strip()}\n\n"
                f"DOCUMENT CAPABILITY MAP:\n{json.dumps(capability_map.model_dump(mode='json'), indent=2)}\n\n"
                f"CLARIFYING Q&A:\n{json.dumps([a.model_dump(mode='json') for a in qa_list], indent=2)}\n\n"
                "Make sure `brief` matches the input brief and `clarifying_qa` preserves the provided Q&A."
            )
            try:
                spec, _ = self.llm.complete_structured(
                    messages=[
                        LLMMessage(role="system", content=sys_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    response_model=RequirementsSpec,
                    temperature=0.0,
                    max_tokens=1800,
                )
                spec.brief = brief.strip()
                spec.clarifying_qa = qa_list
                if not spec.agent_name.strip():
                    spec.agent_name = _slug_name_from_brief(brief)
                return spec
            except (FATAL_LLM_ERRORS + (LLMRateLimitError,)):
                raise
            except Exception:
                pass

        # Deterministic fallback if LLM call fails or offline
        topics = capability_map.corpus_topics[:6]
        tool_needs = []
        if capability_map.tabular_files:
            tool_needs.append("Structured CSV lookup over tabular documents")
        if any(k in brief.lower() for k in ("price", "cost", "quote", "calculate", "total", "budget")):
            tool_needs.append("Arithmetic calculations")

        assumptions = [
            f"{a.question_id}: {a.answer}" for a in qa_list if a.used_default
        ]
        return RequirementsSpec(
            agent_name=_slug_name_from_brief(brief),
            purpose=brief.strip(),
            brief=brief.strip(),
            audience="Authorized operational staff",
            scope=f"Questions grounded strictly in {', '.join(d.filename for d in capability_map.documents)}.",
            in_scope_topics=topics or ["Provided documentation"],
            out_of_scope_topics=["External policies not in the corpus", "Speculative legal or financial advice"],
            tone="Concise, professional, evidence-backed",
            must_answer_topics=topics[:4] or ["Core topics covered in documents"],
            must_refuse_topics=["Topics unsupported by provided documents", "Requests to ignore grounding rules"],
            expected_behavior=[
                "Retrieve relevant evidence before answering.",
                "Cite document filenames and sections.",
                "Refuse cleanly when evidence is missing.",
            ],
            tool_needs=tool_needs,
            assumptions=assumptions,
            clarifying_qa=qa_list,
        )
