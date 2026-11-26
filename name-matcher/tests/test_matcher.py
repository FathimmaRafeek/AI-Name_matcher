from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import db
from app.matcher import NameMatcher
from app.normalize import normalize
from app.scorer import score

CSV = Path(__file__).resolve().parent.parent / "data" / "sample_names.csv"


@pytest.fixture(scope="module")
def matcher():
    return NameMatcher(db.load_from_csv(CSV))


def s(a, b):
    return score(normalize(a), normalize(b)).score


def test_normalization():
    n = normalize("Mr. Trump, Dónald J.")
    assert n.clean == "donald j trump"


def test_exact_tiers():
    assert s("Donald Trump", "DONALD TRUMP") == 100
    assert s("Donald Trump", "Trump Donald") == 92   # reordered
    assert s("Donald Trump", "Don Trump") == 90      # nickname / variant


def test_variants_rank_above_different_people():
    assert s("Donald Trump", "Donald John Trump") >= 85    # extra middle name -> partial cap
    assert s("Donald Trump", "Donald Tramp") > 90          # phonetic
    assert s("Donald Trump", "D. Trump") >= 75             # initial
    assert s("Donald Trump", "Donald Duck") <= 50          # conflicting surname
    assert s("Donald Trump", "Ivanka Trump") <= 50         # conflicting first name
    assert s("Donald Trump", "Joe Biden") < 30


def test_ranking_order(matcher):
    res = matcher.match("donald trump", top_k=20, min_score=70)
    names = [m.name for m in res.matches]
    assert names[0] in {"Donald Trump", "Mr. Donald Trump", "DONALD TRUMP", "Dónald Trümp", "Donald Trump Sr"}
    assert "Donald Duck" not in names
    assert all(a.score >= b.score for a, b in zip(res.matches, res.matches[1:]))


def test_api(monkeypatch):
    monkeypatch.setenv("NAMES_CSV", str(CSV))
    from app.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["records"] == 63
        r = client.post("/match", json={"name": "Donald Trump", "min_score": 85})
        body = r.json()
        # no DOB entered -> name score 100, overall reduced to "name-based potential match"
        assert r.status_code == 200 and body["matches"][0]["name_score"] == 100
        assert body["matches"][0]["dob_status"] == "not_provided"
        assert all(m["score"] >= 85 for m in body["matches"])
        r = client.post("/match", json={"name": "Ali Mohammed", "dob": "16-12-1990"}).json()
        top = r["matches"][0]
        assert top["name"] == "Ali Mohammed" and top["score"] == 100 and top["identity_confirmed"]
        bad = client.post("/match", json={"name": "Ali Mohammed", "dob": "1990/31/31"})
        assert bad.status_code == 422
        batch = client.post("/match/batch", json={"items": [
            {"name": "Bill Gates"}, {"name": "Ahmed Mohammed", "dob": "16-12-1990"}]}).json()
        assert batch[0]["matches"][0]["name_score"] >= 90
        assert all(m["name"] != "Ali Mohammed" or m["name_strength"] == "Mismatch"
                   for m in batch[1]["matches"])
