"""Turns a name score + DOB comparison into a screening decision.

Principles
  * The name decides whether two records can be the same person.
  * DOB only confirms (keeps the score) or weakens (lowers it). It never raises it,
    so "Ahmed Mohammed" with the right DOB stays a name mismatch.
  * "Identity confirmed" needs BOTH a very high name match AND a matching DOB.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import dob as D
from .scorer import ScoreBreakdown

# name-strength bands (name score only)
NAME_BANDS = [
    (100.0, "Exact"),
    (93.0, "Very high"),
    (85.0, "High"),
    (75.0, "Potential"),
    (60.0, "Partial"),
    (0.0, "Weak"),
]

DOB_TEXT = {
    D.MATCH: "DOB match",
    D.PARTIAL: "DOB partially matches",
    D.YEAR_MATCH: "birth year matches",
    D.MISMATCH: "DOB conflict",
    D.NOT_PROVIDED: "DOB not entered",
    D.NOT_ON_RECORD: "no DOB on record",
}

FLAG_TEXT = {
    "exact": "identical name",
    "exact_after_normalisation": "identical after normalisation (case/accents/hyphens/spacing)",
    "reversed_order": "name components in a different order",
    "name_variant": "known spelling variant of the same name",
    "spelling_variant": "spelling variation in a name component",
    "initial_used": "initial used in place of a name",
    "spacing_normalised": "joined/split name components normalised",
    "additional_name_component": "query has additional name component(s)",
    "missing_name_component": "some reference name components are absent",
    "low_component_coverage": "only part of the name is present",
    "conflicting_name_component": "a name component contradicts the reference",
    "conflicting_middle_name": "a middle name differs from the reference",
}


@dataclass
class Decision:
    overall_score: float
    name_score: float
    name_strength: str
    dob_status: str
    match_type: str            # human readable verdict
    risk_level: str            # High / Medium / Low / None
    identity_confirmed: bool
    recommended_action: str
    reasons: list[str]


def name_strength(bd: ScoreBreakdown) -> str:
    if "conflicting_name_component" in bd.flags:
        return "Mismatch"
    if "low_component_coverage" in bd.flags:
        return "Partial" if bd.score >= 60 else "Weak"
    if bd.extra or bd.missing or "conflicting_middle_name" in bd.flags:
        return "Partial"
    return next(label for floor, label in NAME_BANDS if bd.score >= floor)


def decide(bd: ScoreBreakdown, dob_status: str) -> Decision:
    strength = name_strength(bd)
    overall = round(bd.score * D.DOB_FACTOR[dob_status], 2)
    dob_txt = DOB_TEXT[dob_status]

    if strength == "Mismatch":
        match_type = "Name mismatch despite DOB match" if dob_status == D.MATCH else "Name mismatch"
    elif strength == "Exact" and "exact_after_normalisation" in bd.flags and dob_status == D.MATCH:
        match_type = "Exact match after normalisation"
    elif strength == "Exact" and dob_status == D.MATCH:
        match_type = "Exact match"
    elif dob_status == D.MISMATCH:
        match_type = f"{strength} name match with DOB conflict"
    elif dob_status in (D.NOT_PROVIDED, D.NOT_ON_RECORD):
        match_type = f"{strength} name-based potential match ({dob_txt})"
    elif strength == "Weak":
        match_type = "Weak name match - not an identity confirmation"
    elif strength == "Partial":
        match_type = "Partial name match"
    else:
        match_type = {
            "Exact": "Exact name match",
            "Very high": "Very high match",
            "High": "High potential match",
            "Potential": "Potential match",
        }[strength]
    if "reversed_order" in bd.flags and strength not in ("Mismatch", "Weak"):
        match_type += " (reversed order)"
    if "initial_used" in bd.flags and strength not in ("Mismatch", "Weak"):
        match_type += " (initial)"

    identity_confirmed = strength in ("Exact", "Very high") and dob_status == D.MATCH

    if strength == "Mismatch" or overall < 60:
        risk, action = "Low", "Auto-clear (log the check)"
    elif identity_confirmed:
        risk, action = "High", "Block / escalate to compliance - confirmed match"
    elif dob_status == D.MISMATCH and bd.score >= 85:
        risk, action = "Medium", "Manual review - strong name similarity but DOB conflicts"
    elif overall >= 85:
        risk, action = "High", "Manual review required before proceeding"
    elif overall >= 70:
        risk, action = "Medium", "Manual review - request additional identifiers"
    else:
        risk, action = "Low", "Review optional - weak/partial similarity only"

    reasons = [FLAG_TEXT.get(f, f) for f in bd.flags]
    if bd.extra:
        reasons.append("additional: " + ", ".join(bd.extra))
    if bd.missing:
        reasons.append("missing: " + ", ".join(bd.missing))
    if bd.conflicts:
        reasons.append("conflict: " + ", ".join(bd.conflicts))
    reasons.append(dob_txt)
    if dob_status == D.MATCH and strength in ("Mismatch", "Weak", "Partial"):
        reasons.append("DOB match alone does not confirm identity")

    return Decision(overall, bd.score, strength, dob_status, match_type, risk,
                    identity_confirmed, action, reasons)
