"""Optional LLM re-ranking of the top candidates.

Set LLM_PROVIDER=gemini (GEMINI_API_KEY) or LLM_PROVIDER=openai (OPENAI_API_KEY).
The LLM judges whether each candidate is plausibly the same person and returns
a probability, which is blended with the algorithmic score.
"""
from __future__ import annotations

import json
import logging
import os
import re

import httpx

log = logging.getLogger(__name__)

PROMPT = """You are an expert in personal-name matching (KYC / sanctions screening / CRM dedup).
Query name: "{query}"

For each candidate, estimate the probability (0-100) that it refers to the SAME person name,
considering nicknames, transliteration, typos, initials, word order and missing middle names.
Different surnames or clearly different first names should score low.

Candidates:
{candidates}

Reply with ONLY a JSON array: [{{"id": <id>, "probability": <0-100>, "reason": "<short>"}}]"""


def _extract_json(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    return json.loads(m.group(0)) if m else []


def _call_gemini(prompt: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
    r = httpx.post(url, json=body, timeout=30)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai(prompt: str) -> str:
    key = os.environ["OPENAI_API_KEY"]
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def llm_enabled() -> bool:
    return os.getenv("LLM_PROVIDER", "").lower() in {"gemini", "openai"}


def rerank(query: str, candidates: list[tuple[int, str]]) -> dict[int, tuple[float, str]]:
    """Return {candidate_id: (probability 0-100, reason)}. Empty dict on any failure."""
    if not llm_enabled() or not candidates:
        return {}
    listing = "\n".join(f'- id={cid}: "{name}"' for cid, name in candidates)
    prompt = PROMPT.format(query=query, candidates=listing)
    try:
        provider = os.getenv("LLM_PROVIDER", "").lower()
        text = _call_gemini(prompt) if provider == "gemini" else _call_openai(prompt)
        return {
            int(item["id"]): (float(item["probability"]), str(item.get("reason", "")))
            for item in _extract_json(text)
        }
    except Exception as exc:
        log.warning("LLM rerank failed, using algorithmic scores only: %s", exc)
        return {}
