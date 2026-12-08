"""Versioned conservative interpretation of validated model outputs."""

from __future__ import annotations

from typing import Literal

POLICY_VERSION = "vf-decision-1"
Domain = Literal["not_available", "not_evaluated", "in_distribution", "out_of_distribution"]


def decide(primary: str, model_decisions: list[str], quality: str, domain: Domain, profile: str) -> tuple[str, list[str]]:
    reasons = []
    if profile == "demo":
        reasons.append("procedural_demo")
    if quality in {"too_short", "silent"}:
        return "inconclusive", [*reasons, "unusable_audio"]
    if domain == "out_of_distribution":
        return "inconclusive", [*reasons, "out_of_distribution"]
    if domain in {"not_available", "not_evaluated"}:
        reasons.append("domain_unverified")
        if profile == "approved":
            return "inconclusive", reasons
    if len(set(model_decisions) - {"inconclusive"}) > 1:
        return "inconclusive", [*reasons, "model_disagreement"]
    return primary, [*reasons, "abstention_band" if primary == "inconclusive" else "primary_model"]
