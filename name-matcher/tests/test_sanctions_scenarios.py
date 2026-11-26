"""Acceptance tests: the 15 'Ali Mohammed' sanctions-screening scenarios.

Reference record (the only record in the sanctions database):
    Name: Ali Mohammed     DOB: 16-12-1990
"""
import pytest

from app.matcher import NameMatcher

REFERENCE = [("SAN-001", "Ali Mohammed", "16-12-1990")]

# (no, query name, query dob, expected name_strength, expected dob_status,
#  overall score range, identity_confirmed, required words in match_type)
SCENARIOS = [
    (1,  "Ali Mohammed",       "16-12-1990", "Exact",     "match",        (100, 100), True,  ["Exact match"]),
    (2,  "Ali Mohhamed",       "16-12-1990", "Very high", "match",        (93, 99),   True,  ["Very high match"]),
    (3,  "Ali Muhammad",       "16-12-1990", "High",      "match",        (85, 93),   False, ["High potential"]),
    (4,  "Mohammed Ali",       "16-12-1990", "High",      "match",        (85, 93),   False, ["High", "reversed order"]),
    (5,  "A. Mohammed",        "16-12-1990", "Potential", "match",        (75, 85),   False, ["Potential match", "initial"]),
    (6,  "Ali Mohammed",       "16-12-1991", "Exact",     "mismatch",     (60, 75),   False, ["DOB conflict"]),
    (7,  "Ali Mohammed",       None,         "Exact",     "not_provided", (85, 95),   False, ["name-based potential", "DOB not entered"]),
    (8,  "Akbar Ali Mohammed", "16-12-1990", "Partial",   "match",        (80, 90),   False, ["Partial name match"]),
    (9,  "Akbar Ali Mohammed", "16-12-1991", "Partial",   "mismatch",     (55, 70),   False, ["Partial", "DOB conflict"]),
    (10, "Ali Mohmed",         "16-12-1990", "High",      "match",        (85, 93),   False, ["High potential"]),
    (11, "Ali-Mohammed",       "16-12-1990", "Exact",     "match",        (100, 100), True,  ["Exact match after normalisation"]),
    (12, "AliMohammed",        "16-12-1990", "Exact",     "match",        (100, 100), True,  ["Exact match after normalisation"]),
    (13, "Mohammed",           "16-12-1990", "Partial",   "match",        (60, 75),   False, ["Partial name match"]),
    (14, "Ali",                "16-12-1990", "Weak",      "match",        (40, 60),   False, ["Weak", "not an identity confirmation"]),
    (15, "Ahmed Mohammed",     "16-12-1990", "Mismatch",  "match",        (0, 55),    False, ["Name mismatch despite DOB match"]),
]


@pytest.fixture(scope="module")
def matcher():
    return NameMatcher(REFERENCE)


@pytest.mark.parametrize("no,name,dob,strength,dob_status,rng,confirmed,words", SCENARIOS,
                         ids=[f"{s[0]:02d}-{s[1]}-{s[2]}" for s in SCENARIOS])
def test_scenario(matcher, no, name, dob, strength, dob_status, rng, confirmed, words):
    res = matcher.match(name, dob, top_k=5, min_score=0)
    assert res.matches, f"scenario {no}: reference record was not returned at all"
    m = res.matches[0]
    assert m.id == "SAN-001"
    assert m.name_strength == strength, f"scenario {no}: {m.match_type} / {m.reasons}"
    assert m.dob_status == dob_status
    assert rng[0] <= m.score <= rng[1], f"scenario {no}: overall {m.score} not in {rng}"
    assert m.identity_confirmed is confirmed
    for w in words:
        assert w.lower() in m.match_type.lower(), f"scenario {no}: '{w}' not in '{m.match_type}'"


def test_dob_never_creates_a_match(matcher):
    """Scenario 15 rule: a matching DOB must not lift a different name to a match."""
    with_dob = matcher.match("Ahmed Mohammed", "16-12-1990", min_score=0).matches[0]
    without = matcher.match("Ahmed Mohammed", None, min_score=0).matches[0]
    assert with_dob.score <= with_dob.name_score
    assert with_dob.name_score == without.name_score
    assert not with_dob.identity_confirmed and with_dob.risk_level == "Low"


def test_additional_name_does_not_hide_reference(matcher):
    """'Akbar' must not cause the system to miss 'Ali Mohammed'."""
    m = matcher.match("Akbar Ali Mohammed", "16-12-1990", min_score=70).matches
    assert m and m[0].id == "SAN-001"
    assert set(m[0].matched_components) == {"ali~ali", "mohammed~mohammed"}
    assert any("additional: akbar" in r for r in m[0].reasons)


def test_ranking_monotonic(matcher):
    """Stronger evidence must never rank below weaker evidence."""
    s = {n: matcher.match(q, d, min_score=0).matches[0].score for n, q, d, *_ in SCENARIOS}
    assert s[1] >= s[2] >= s[3] >= s[5] > s[14] > s[15] - 1e-9
    assert s[1] > s[7] > s[6]        # DOB match > DOB missing > DOB conflict
    assert s[8] > s[9]               # same name, conflict lowers it


def test_invalid_dob_rejected(matcher):
    with pytest.raises(ValueError):
        matcher.match("Ali Mohammed", "31-02-1990")
