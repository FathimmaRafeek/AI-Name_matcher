"""Matching / screening engine: index the reference database once, then screen queries fast.

Pipeline per query
  1. Normalize query name (transliterate, strip titles, map variants) and parse DOB.
  2. Candidate retrieval (fast, vectorised):
       - rapidfuzz search over all names (token-set ratio), top-K
       - phonetic index hits (sound-alike name components)
       - compact (no-space) key lookup ("AliMohammed")
       - embedding nearest neighbours (if enabled)
  3. Component-aware name scoring of each candidate -> name score 0-100 %.
  4. DOB comparison -> confirms or weakens (never raises) -> overall score + decision.
  5. Optional LLM re-rank of the top N (name score only), blended in.
  6. Sort by overall score, apply threshold.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from rapidfuzz import fuzz, process

from . import llm
from .decision import decide
from .dob import DOB, compare_dob, parse_dob
from .embeddings import Embedder
from .normalize import NormalizedName, normalize
from .scorer import ScoreBreakdown, phonetic_codes, score

LLM_WEIGHT = float(os.getenv("LLM_WEIGHT", "0.4"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "300"))

# A record is (id, name) or (id, name, dob)
Record = Sequence


@dataclass
class Match:
    id: str
    name: str
    dob: str | None
    score: float               # overall score (name adjusted by DOB) - used for ranking
    name_score: float
    name_strength: str
    dob_status: str
    match_type: str
    risk_level: str
    identity_confirmed: bool
    recommended_action: str
    reasons: list[str]
    matched_components: list[str]
    components: dict[str, float]
    llm_probability: float | None = None
    llm_reason: str | None = None


@dataclass
class MatchResult:
    query: str
    query_dob: str | None
    normalized_query: str
    total_records: int
    candidates_scored: int
    took_ms: float
    matches: list[Match] = field(default_factory=list)


class NameMatcher:
    def __init__(self, records: list[Record], embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.load(records)

    # ---------- indexing ----------
    def load(self, records: list[Record]) -> None:
        self.ids = [str(r[0]) for r in records]
        self.names = [str(r[1]) for r in records]
        self.dob_raw = [(r[2] if len(r) > 2 and r[2] else None) for r in records]
        self.dobs: list[DOB | None] = []
        for d in self.dob_raw:
            try:
                self.dobs.append(parse_dob(d))
            except ValueError:
                self.dobs.append(None)
        self.norm: list[NormalizedName] = [normalize(n) for n in self.names]
        self.keys = [n.canonical_str for n in self.norm]

        self.phonetic_index: dict[str, set[int]] = defaultdict(set)
        self.compact_index: dict[str, set[int]] = defaultdict(set)
        for idx, n in enumerate(self.norm):
            self.compact_index[n.compact].add(idx)
            for tok in n.canonical:
                for code in phonetic_codes(tok):
                    self.phonetic_index[code].add(idx)

        self.vectors = None
        if self.embedder.enabled and self.names:
            self.vectors = self.embedder.encode(self.names)

    def __len__(self) -> int:
        return len(self.names)

    # ---------- retrieval ----------
    def _candidates(self, q: NormalizedName, raw_query: str) -> tuple[set[int], dict[int, float]]:
        cands: set[int] = set()
        if not self.keys:
            return cands, {}

        k = min(RETRIEVAL_K, len(self.keys))
        for _, _, idx in process.extract(
            q.canonical_str, self.keys, scorer=fuzz.token_set_ratio, limit=k, score_cutoff=40
        ):
            cands.add(idx)
        cands.update(self.compact_index.get(q.compact, ()))

        for tok in q.canonical:
            if len(tok) > 1:
                for code in phonetic_codes(tok):
                    hits = self.phonetic_index.get(code, ())
                    if len(hits) <= 5000:  # skip ultra-common codes
                        cands.update(hits)

        semantic: dict[int, float] = {}
        if self.vectors is not None:
            qv = self.embedder.encode([raw_query])[0]
            sims = self.vectors @ qv
            top = np.argsort(-sims)[: min(50, len(sims))]
            cands.update(int(i) for i in top)
            semantic = {i: float(sims[i]) for i in cands}
        return cands, semantic

    def _build(self, idx: int, bd: ScoreBreakdown, query_dob: DOB | None) -> Match:
        dec = decide(bd, compare_dob(query_dob, self.dobs[idx]))
        ref_dob = self.dobs[idx]
        return Match(
            id=self.ids[idx], name=self.names[idx], dob=str(ref_dob) if ref_dob else None,
            score=dec.overall_score, name_score=dec.name_score, name_strength=dec.name_strength,
            dob_status=dec.dob_status, match_type=dec.match_type, risk_level=dec.risk_level,
            identity_confirmed=dec.identity_confirmed, recommended_action=dec.recommended_action,
            reasons=dec.reasons, matched_components=bd.matched, components=bd.components,
        )

    # ---------- public API ----------
    def match(
        self,
        query: str,
        dob: str | None = None,
        top_k: int = 10,
        min_score: float = 50.0,
        use_llm: bool | None = None,
    ) -> MatchResult:
        """Screen `query` (+ optional DOB, DD-MM-YYYY) against the reference records.

        `min_score` filters on the overall score. Raises ValueError for an invalid DOB.
        """
        t0 = time.perf_counter()
        q = normalize(query)
        qdob = parse_dob(dob)
        cands, semantic = self._candidates(q, query)

        scored: list[tuple[int, ScoreBreakdown]] = []
        for idx in cands:
            bd = score(q, self.norm[idx], semantic.get(idx) if semantic else None)
            if bd.score >= min_score * 0.7:  # margin: LLM may lift borderline cases
                scored.append((idx, bd))
        scored.sort(key=lambda t: t[1].score, reverse=True)

        llm_info: dict[int, tuple[float, str]] = {}
        use_llm = llm.llm_enabled() if use_llm is None else (use_llm and llm.llm_enabled())
        if use_llm and scored:
            head = scored[: max(top_k, 10)]
            verdicts = llm.rerank(query, [(i, self.names[idx]) for i, (idx, _) in enumerate(head)])
            for i, (idx, bd) in enumerate(head):
                if i in verdicts and bd.score < 100:
                    prob, reason = verdicts[i]
                    llm_info[idx] = (prob, reason)
                    blended = (1 - LLM_WEIGHT) * bd.score + LLM_WEIGHT * prob
                    # the LLM may not overturn a hard name conflict
                    if "conflicting_name_component" in bd.flags:
                        blended = min(blended, bd.score)
                    bd.score = round(blended, 2)

        matches = []
        for idx, bd in scored:
            m = self._build(idx, bd, qdob)
            if idx in llm_info:
                m.llm_probability, m.llm_reason = llm_info[idx]
            matches.append(m)
        matches.sort(key=lambda m: (m.score, m.name_score), reverse=True)
        final = [m for m in matches if m.score >= min_score][:top_k]

        return MatchResult(
            query=query,
            query_dob=str(qdob) if qdob else None,
            normalized_query=q.canonical_str,
            total_records=len(self),
            candidates_scored=len(cands),
            took_ms=round((time.perf_counter() - t0) * 1000, 2),
            matches=final,
        )
