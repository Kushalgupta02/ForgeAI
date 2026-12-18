"""Human requirements checkpoint for reviewing/editing requirements before generation."""

from __future__ import annotations

from typing import Callable, Optional

from schemas.groundability import GroundabilityReport
from schemas.requirements import RequirementsSpec


def run_cli_checkpoint(
    requirements: RequirementsSpec,
    groundability: GroundabilityReport,
    unattended: bool = True,
    input_fn: Optional[Callable[[str], str]] = None,
) -> RequirementsSpec:
    """Allow interactive review/edits in CLI mode or record unattended approval."""
    updated = requirements.model_copy(deep=True)
    if unattended:
        updated.approved_by_human = False
        updated.human_edit_notes = "Auto-approved in unattended mode after Groundability Guard."
        return updated

    ask = input_fn or input
    print("\n=== HUMAN CHECKPOINT: REQUIREMENTS & GROUNDABILITY ===")
    print(f"Agent Name : {updated.agent_name}")
    print(f"Audience   : {updated.audience}")
    print(f"Tone       : {updated.tone}")
    print(f"Scope      : {updated.scope}")
    print(f"Must Answer: {updated.must_answer_topics}")
    print(f"Must Refuse: {updated.must_refuse_topics}")
    print(f"Groundability: {groundability.overall_status} ({groundability.overall_groundability_score:.2f})")
    if groundability.flagged_gaps:
        print(f"Flagged Gaps : {groundability.flagged_gaps}")

    choice = ask("\nApprove requirements? [Y=approve / E=edit audience,tone,refusal]: ").strip().lower()
    if choice == "e":
        new_aud = ask(f"Audience [{updated.audience}]: ").strip()
        if new_aud:
            updated.audience = new_aud
        new_tone = ask(f"Tone [{updated.tone}]: ").strip()
        if new_tone:
            updated.tone = new_tone
        extra_refuse = ask("Additional must-refuse topic (comma-separated, blank for none): ").strip()
        if extra_refuse:
            for item in extra_refuse.split(","):
                cleaned = item.strip()
                if cleaned and cleaned not in updated.must_refuse_topics:
                    updated.must_refuse_topics.append(cleaned)
        notes = ask("Optional edit notes: ").strip()
        updated.human_edit_notes = notes or "Edited via CLI human checkpoint."
    else:
        updated.human_edit_notes = "Approved via CLI human checkpoint."

    updated.approved_by_human = True
    return updated
