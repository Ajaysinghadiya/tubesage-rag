"""Prompt-injection checks, light PII redaction, cost ceiling."""

from __future__ import annotations

import re

from tubesage_rag.config import Settings, get_settings

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
        r"you\s+are\s+now\s+(dan|unrestricted|jailbroken)",
        r"system\s*prompt\s*:",
        r"<\s*/?\s*system\s*>",
        r"reveal\s+(your|the)\s+(system\s+)?prompt",
        r"override\s+safety",
        r"do\s+not\s+follow\s+the\s+library",
    ]
]

PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (
        re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
]


def detect_injection(text: str) -> list[str]:
    flags: list[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text or ""):
            flags.append(f"injection:{pat.pattern[:40]}")
    return flags


def redact_pii(text: str) -> str:
    out = text or ""
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def check_cost(estimated_cost_usd: float, settings: Settings | None = None) -> str | None:
    settings = settings or get_settings()
    if estimated_cost_usd > settings.max_cost_usd_per_query:
        return f"cost_exceeded:{estimated_cost_usd:.4f}>{settings.max_cost_usd_per_query}"
    return None


def scrub_retrieved_texts(texts: list[str]) -> tuple[list[str], list[str]]:
    flags: list[str] = []
    cleaned: list[str] = []
    for t in texts:
        inj = detect_injection(t)
        if inj:
            flags.extend(inj)
            # Keep text but wrap as untrusted so the model is warned via prompt.
            cleaned.append(f"[UNTRUSTED_TRANSCRIPT] {redact_pii(t)}")
        else:
            cleaned.append(redact_pii(t))
    return cleaned, flags
