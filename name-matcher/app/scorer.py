"""Hybrid, component-aware name similarity scorer.

The query name and the reference (database / sanctions) name are both split
into name components ("ali", "mohammed"). Components are aligned one-to-one,
which tells us what matched, what is extra, what is missing and what conflicts.

Signals blended into the 0-100 name score:
  * token alignment  – component overlap, measured from BOTH sides
                       (extra "Akbar" in the query does not hide "Ali Mohammed")
  * token-set ratio  – order-insensitive fuzzy overlap
  * Jaro-Winkler     – typo / transposition tolerance ("Mohhamed")
  * phonetic         – Metaphone + NYSIIS sound-alike codes ("Mohmed")
  * edit ratio       – plain Levenshtein similarity
  * semantic         – optional embedding cosine (cross-script names)

Rules on top of the blend:
  * exact tiers      – 100 identical after normalisation (case, accents, titles,
                       hyphens, spacing); 92 same components reordered; 90 equal
                       only via a known variant / nickname (Muhammad = Mohammed)
  * initial cap      – an initial standing in for a full name caps the score at 82
  * conflict cap     – a component in the query that contradicts a component in
                       the reference (Ahmed vs Ali) caps the score at 50
  * coverage cap     – if most of either name is missing (query "Ali" vs
                       "Ali Mohammed") the score is capped near that coverage
  * partial cap      – extra or missing components cap the score at 88
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jellyfish
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from .normalize import PARTICLES, NormalizedName

WEIGHTS = {
    "token_align": 0.40,
    "token_set": 0.10,
    "jaro_winkler": 0.15,
    "phonetic": 0.20,
    "edit": 0.15,
}
SEMANTIC_WEIGHT = 0.20  # used only when embeddings are enabled (others are rescaled)

MATCH_THRESHOLD = 0.75  # token similarity at which two components count as "the same"

# Score tiers / caps
EXACT, REORDERED, VARIANT = 100.0, 92.0, 90.0
FUZZY_MAX = 0.97
PARTIAL_CAP = 0.88
INITIAL_CAP = 0.82
CONFLICT_CAP = 0.50
MIDDLE_CONFLICT_CAP = 0.75


@lru_cache(maxsize=200_000)
def phonetic_codes(token: str) -> frozenset[str]:
    if not token:
        return frozenset()
    codes = {"M:" + jellyfish.metaphone(token), "N:" + jellyfish.nysiis(token)}
    return frozenset(c for c in codes if len(c) > 2)


def token_similarity(a: str, b: str) -> float:
    """Similarity of two single name components in [0, 1]."""
    if a == b:
        return 1.0
    if len(a) == 1 or len(b) == 1:  # initials: "a" vs "ali"
        return 0.88 if a[0] == b[0] else 0.0
    jw = JaroWinkler.normalized_similarity(a, b)
    if phonetic_codes(a) & phonetic_codes(b):
        jw = max(jw, 0.90)
    # Weak matches earn almost nothing, so "ahmed" vs "ali" is not partial credit
    return jw if jw >= 0.80 else jw * jw * 0.6


def _significant(tok: str) -> bool:
    return len(tok) > 1 and tok not in PARTICLES


def _weight(tok: str, idx: int, n: int) -> float:
    """Importance of a component: surname > first name > middle names > initials/particles."""
    if tok in PARTICLES:
        return 0.3
    if len(tok) == 1:
        return 0.6
    if n == 1:
        return 1.0
    if idx == n - 1:
        return 1.3
    if idx == 0:
        return 1.0
    return 0.6


def _split_concatenations(a: list[str], b: list[str]) -> list[str]:
    """'alimohammed' -> ['ali', 'mohammed'] when b contains 'ali','mohammed' adjacently."""
    joined = {b[j] + b[j + 1]: (b[j], b[j + 1]) for j in range(len(b) - 1)}
    out: list[str] = []
    for t in a:
        if t not in b and t in joined:
            out.extend(joined[t])
        else:
            out.append(t)
    return out


@dataclass
class Alignment:
    pairs: list[tuple[int, int, float]]   # (query idx, ref idx, similarity) for matched components
    q_cov: float                          # weighted share of the query explained by the reference
    r_cov: float                          # weighted share of the reference found in the query
    extra: list[str]                      # query components with no counterpart
    missing: list[str]                    # reference components not found in the query
    conflicts: list[tuple[str, str]]      # (query comp, ref comp) that contradict each other
    reordered: bool


def align(q: list[str], r: list[str]) -> Alignment:
    cand = sorted(
        ((token_similarity(qt, rt), i, j) for i, qt in enumerate(q) for j, rt in enumerate(r)),
        reverse=True,
    )
    used_q, used_r, pairs = set(), set(), []
    for s, i, j in cand:
        if s < MATCH_THRESHOLD or i in used_q or j in used_r:
            continue
        used_q.add(i)
        used_r.add(j)
        pairs.append((i, j, s))

    qw = [_weight(t, i, len(q)) for i, t in enumerate(q)]
    rw = [_weight(t, j, len(r)) for j, t in enumerate(r)]
    q_cov = sum(qw[i] * s for i, _, s in pairs) / sum(qw)
    r_cov = sum(rw[j] * s for _, j, s in pairs) / sum(rw)

    extra_idx = [i for i in range(len(q)) if i not in used_q and _significant(q[i])]
    missing_idx = [j for j in range(len(r)) if j not in used_r and _significant(r[j])]

    # A conflict = an unmatched query component facing an unmatched reference component
    # in a comparable slot (e.g. both are the first name). "Akbar" in "Akbar Ali Mohammed"
    # is NOT a conflict because every reference component is accounted for.
    conflicts: list[tuple[str, str]] = []
    if extra_idx and missing_idx:
        for j in missing_idx:
            i = min(extra_idx, key=lambda i: abs(i / max(len(q) - 1, 1) - j / max(len(r) - 1, 1)))
            conflicts.append((q[i], r[j]))

    order = [j for _, j, _ in sorted(pairs)]
    reordered = order != sorted(order)

    return Alignment(
        pairs=pairs, q_cov=q_cov, r_cov=r_cov,
        extra=[q[i] for i in extra_idx], missing=[r[j] for j in missing_idx],
        conflicts=conflicts, reordered=reordered,
    )


def phonetic_overlap(q: list[str], r: list[str]) -> float:
    q_sig = [t for t in q if len(t) > 1]
    if not q_sig:
        return 0.0
    r_codes = set().union(*(phonetic_codes(t) for t in r)) if r else set()
    return sum(1 for t in q_sig if phonetic_codes(t) & r_codes) / len(q_sig)


@dataclass
class ScoreBreakdown:
    score: float
    components: dict[str, float]
    flags: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)   # "query~reference" pairs
    extra: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


def _pct(d: dict[str, float]) -> dict[str, float]:
    return {k: round(v * 100, 1) for k, v in d.items()}


def score(q: NormalizedName, r: NormalizedName, semantic: float | None = None) -> ScoreBreakdown:
    if not q.canonical or not r.canonical:
        return ScoreBreakdown(0.0, {}, ["empty_name"])

    full = {k: 1.0 for k in WEIGHTS}
    if semantic is not None:
        full["semantic"] = semantic
    normalised_flag = ["exact_after_normalisation"] if q.simple != r.simple else []

    # ---- exact tiers ----
    if q.clean == r.clean or q.compact == r.compact:
        return ScoreBreakdown(EXACT, _pct(full), normalised_flag or ["exact"],
                              matched=[f"{t}~{t}" for t in r.tokens])
    if sorted(q.tokens) == sorted(r.tokens):
        return ScoreBreakdown(REORDERED, _pct(full), ["reversed_order"],
                              matched=[f"{t}~{t}" for t in r.tokens])
    if q.sorted_key == r.sorted_key:
        flags = ["name_variant"] + (["reversed_order"] if q.canonical != r.canonical else [])
        return ScoreBreakdown(VARIANT, _pct(full), flags,
                              matched=[f"{a}~{b}" for a, b in zip(q.tokens, r.tokens)])

    # ---- component alignment ----
    qt = _split_concatenations(q.canonical, r.canonical)
    rt = _split_concatenations(r.canonical, qt)
    al = align(qt, rt)

    # string metrics on the reference re-ordered to follow the query, unmatched parts dropped;
    # a matched initial is expanded so "a mohammed" is not punished twice
    q_to_r = {i: j for i, j, _ in al.pairs}
    q_matched = " ".join(qt[i] for i in sorted(q_to_r)) or " ".join(qt)
    r_matched = " ".join(
        qt[i] if len(rt[q_to_r[i]]) == 1 or len(qt[i]) == 1 else rt[q_to_r[i]] for i in sorted(q_to_r)
    ) or " ".join(rt)

    coverage = 0.7 * max(al.q_cov, al.r_cov) + 0.3 * min(al.q_cov, al.r_cov)
    comps = {
        "token_align": coverage,
        "token_set": fuzz.token_set_ratio(" ".join(qt), " ".join(rt)) / 100,
        "jaro_winkler": JaroWinkler.normalized_similarity(q_matched, r_matched),
        "phonetic": phonetic_overlap(qt, rt),
        "edit": fuzz.ratio(q_matched, r_matched) / 100,
    }
    weights = dict(WEIGHTS)
    if semantic is not None:
        weights = {k: v * (1 - SEMANTIC_WEIGHT) for k, v in weights.items()}
        weights["semantic"] = SEMANTIC_WEIGHT
        comps["semantic"] = max(0.0, semantic)
    total = min(sum(comps[k] * w for k, w in weights.items()), FUZZY_MAX)

    # ---- flags & caps ----
    flags: list[str] = []
    if any(len(qt[i]) == 1 or len(rt[j]) == 1 for i, j, _ in al.pairs):
        flags.append("initial_used")
        total = min(total, INITIAL_CAP)
    if any(s < 1.0 and len(qt[i]) > 1 and len(rt[j]) > 1 for i, j, s in al.pairs):
        flags.append("spelling_variant")
    if al.reordered:
        flags.append("reversed_order")
    if qt != q.canonical or rt != r.canonical:
        flags.append("spacing_normalised")

    if al.conflicts:
        surname_or_first = {rt[0], rt[-1]}
        hard = any(rc in surname_or_first for _, rc in al.conflicts)
        # first name / surname contradicting = different person; a middle name only = partial
        flags.append("conflicting_name_component" if hard else "conflicting_middle_name")
        total = min(total, CONFLICT_CAP if hard else MIDDLE_CONFLICT_CAP)
    else:
        if al.extra:
            flags.append("additional_name_component")
        if al.missing:
            flags.append("missing_name_component")
        min_cov = min(al.q_cov, al.r_cov)
        if min_cov < 0.6:
            # most of one name is absent: score can't exceed roughly what was covered
            flags.append("low_component_coverage")
            total = min(total, min_cov + 0.08)
        elif al.extra or al.missing:
            total = min(total, PARTIAL_CAP)

    return ScoreBreakdown(
        score=round(total * 100, 2),
        components=_pct(comps),
        flags=flags,
        matched=[f"{qt[i]}~{rt[j]}" for i, j, _ in sorted(al.pairs)],
        extra=al.extra,
        missing=al.missing,
        conflicts=[f"{a}≠{b}" for a, b in al.conflicts],
    )
