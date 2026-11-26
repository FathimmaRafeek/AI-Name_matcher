# AI Name Matcher & Sanctions Screening

Takes a name and an optional date of birth from your application, screens them against every record in your database (for example a sanctions list), and returns the matches ranked by percentage. Each match comes with a verdict, a risk level and the reasons behind it.

```
python cli.py "Akbar Ali Mohammed" --dob 16-12-1990

#   Overall    Name  Record                DOB         Risk   Verdict
1     88.0%   88.0%  Ali Mohammed          16-12-1990  High   Partial name match
                             -> Manual review required before proceeding; additional: akbar; DOB match;
                                DOB match alone does not confirm identity
```

## How it works

```
name + DOB ─► normalize ─► candidate retrieval ─► component-aware name scoring ─► DOB check ─► decision ─► ranked %
                                                         (optional LLM re-rank of top results)
```

1. **Normalize.** The query is transliterated (`Dónald` → `donald`), and titles and suffixes are removed (`Mr.`, `Jr.`). Hyphens and joined names are handled (`Ali-Mohammed`, `AliMohammed`), and `Trump, Donald` is reordered. Name variants are mapped too (`Muhammad`/`Mohamed`/`Md` → `mohammed`, `Bill` → `william`).
2. **Retrieve candidates fast.** Four sources feed the candidate list: a vectorised fuzzy search, a phonetic index, a no-space key lookup, and embedding neighbours if those are enabled. 200k names take about 80 ms per query on one CPU.
3. **Score the name component by component.** Each part of the query is paired with its best counterpart in the reference record. That shows what **matched**, what is **additional**, what is **missing** and what **conflicts**. The name score blends these signals:

   | Signal | Catches | Weight |
   |---|---|---|
   | Component alignment (coverage from both sides) | reordering, extra or missing names, initials, variants | 40% |
   | Phonetic (Metaphone + NYSIIS) | sound-alikes: `Mohmed`, `Tramp` | 20% |
   | Jaro-Winkler | typos, transpositions: `Mohhamed` | 15% |
   | Edit ratio | character similarity | 15% |
   | Token-set ratio | order-insensitive overlap | 10% |
   | *Embeddings (optional)* | names in other scripts | 20% (others rescaled) |

4. **Check the DOB.** It is compared, then the overall score and a decision are produced (see below).
5. **LLM re-rank (optional).** Gemini or OpenAI judges the top candidates, and its verdict is blended in. The LLM can never overturn a hard name conflict.

## Sanctions screening: name + DOB

Every match returns:

| Field | Meaning |
|---|---|
| `name_score` | name similarity only (0–100) |
| `name_strength` | Exact · Very high (≥93) · High (≥85) · Potential (≥75) · Partial · Weak (<60) · Mismatch |
| `dob_status` | `match` · `partial` (typo, or day/month swapped) · `mismatch` · `not_provided` · `not_on_record` |
| `score` | **overall** = name score × DOB factor (match 1.0 · partial 0.9 · not entered 0.9 · conflict 0.7) |
| `match_type` | the verdict, e.g. *Partial name match with DOB conflict* |
| `identity_confirmed` | `true` only for an Exact or Very high name **and** a matching DOB |
| `risk_level` / `recommended_action` | High → block/escalate or manual review · Medium → review · Low → auto-clear |
| `matched_components` / `reasons` | e.g. `ali~ali`, `additional: akbar`, `conflict: ahmed≠ali` |

**Rules the system follows**
* **DOB confirms, never creates.** The DOB factor is at most 1.0, so a matching DOB cannot lift a different name. *Ahmed Mohammed* with the right DOB stays at 50%: **Name mismatch despite DOB match**.
* **Names are compared component by component.** An extra name like *Akbar* is reported as `additional: akbar` and caps the score at 88% (partial). It never hides that *Ali* and *Mohammed* both matched.
* **Contradictions are caught.** A different first name or surname facing the reference (*Ahmed* vs *Ali*) is a conflict, and the name score is capped at 50%. A different middle name gives a partial match capped at 75%.
* **Exact tiers.**

  | Case | Score |
  |---|---|
  | Identical after normalisation (case, accents, titles, hyphens, spacing) | 100 |
  | Same components, reordered | 92 |
  | Known variant (Muhammad = Mohammed) | 90 |
  | Initial in place of a name | capped at 82 |
  | Other fuzzy matches | capped at 97 |
* **A single name is never an identity.** When most of a name is missing ("Ali" against "Ali Mohammed"), the score is capped near the share of the name present.

### Acceptance scenarios (reference record: Ali Mohammed, DOB 16-12-1990)

| # | Search | DOB entered | Overall | Name | Verdict | Risk |
|---|---|---|---|---|---|---|
| 1 | Ali Mohammed | 16-12-1990 | 100.0% | 100.0% | Exact match | High |
| 2 | Ali Mohhamed | 16-12-1990 | 96.1% | 96.1% | Very high match | High |
| 3 | Ali Muhammad | 16-12-1990 | 90.0% | 90.0% | High potential match | High |
| 4 | Mohammed Ali | 16-12-1990 | 92.0% | 92.0% | High potential match (reversed order) | High |
| 5 | A. Mohammed | 16-12-1990 | 82.0% | 82.0% | Potential match (initial) | Medium |
| 6 | Ali Mohammed | 16-12-1991 | 70.0% | 100.0% | Exact name match with DOB conflict | Medium |
| 7 | Ali Mohammed | not entered | 90.0% | 100.0% | Exact name-based potential match (DOB not entered) | High |
| 8 | Akbar Ali Mohammed | 16-12-1990 | 88.0% | 88.0% | Partial name match | High |
| 9 | Akbar Ali Mohammed | 16-12-1991 | 61.6% | 88.0% | Partial name match with DOB conflict | Medium |
| 10 | Ali Mohmed | 16-12-1990 | 85.9% | 85.9% | High potential match | High |
| 11 | Ali-Mohammed | 16-12-1990 | 100.0% | 100.0% | Exact match after normalisation | High |
| 12 | AliMohammed | 16-12-1990 | 100.0% | 100.0% | Exact match after normalisation | High |
| 13 | Mohammed | 16-12-1990 | 64.5% | 64.5% | Partial name match | Low |
| 14 | Ali | 16-12-1990 | 51.5% | 51.5% | Weak name match - not an identity confirmation | Low |
| 15 | Ahmed Mohammed | 16-12-1990 | 50.0% | 50.0% | Name mismatch despite DOB match | Low |

Identity is confirmed only in scenarios 1, 2, 11 and 12. These are automated tests (`pytest tests/test_sanctions_scenarios.py -v`). `python scripts/run_scenarios.py` writes `reports/scenario_report.csv`.

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

* UI: http://localhost:8000/ (name + DOB form, verdicts and reasons)
* Swagger docs: http://localhost:8000/docs
* CLI: `python cli.py "Ali Mohammed" --dob 16-12-1990`. Add `--csv data/sanctions_reference.csv` to screen against the single reference record.
* Tests: `pytest -q`

With no configuration, it seeds and uses a sample SQLite database built from `data/sample_names.csv` (63 names, some with DOB).

DOB formats accepted: `DD-MM-YYYY`, `DD/MM/YYYY`, `DD.MM.YYYY`, `YYYY-MM-DD`, or a bare year. An invalid date returns HTTP 422.

## Connect your database

Set environment variables (see `.env.example`):

```bash
export DATABASE_URL="postgresql+psycopg2://user:pass@host:5432/mydb"
export NAME_TABLE=sanctions ID_COLUMN=entity_id NAME_COLUMN=full_name DOB_COLUMN=date_of_birth
# or, when names are split across columns:
export NAME_QUERY="SELECT id, first_name || ' ' || last_name, dob FROM sanctions"
```

MySQL, SQL Server, SQLite and Oracle also work: install the driver and use the matching SQLAlchemy URL. A CSV with `id,full_name,dob` works via `NAMES_CSV`. After the data changes, call `POST /reload`.

## API

### `POST /match`
```json
{ "name": "Akbar Ali Mohammed", "dob": "16-12-1990", "top_k": 10, "min_score": 50 }
```
Response (abridged):
```json
{
  "query": "Akbar Ali Mohammed", "query_dob": "16-12-1990", "total_records": 63,
  "matches": [{
    "id": "61", "name": "Ali Mohammed", "dob": "16-12-1990",
    "score": 88.0, "name_score": 88.0, "name_strength": "Partial", "dob_status": "match",
    "match_type": "Partial name match", "risk_level": "High", "identity_confirmed": false,
    "recommended_action": "Manual review required before proceeding",
    "matched_components": ["ali~ali", "mohammed~mohammed"],
    "reasons": ["query has additional name component(s)", "additional: akbar", "DOB match",
                "DOB match alone does not confirm identity"],
    "components": {"token_align": 89.7, "token_set": 100.0, "jaro_winkler": 100.0, "phonetic": 66.7, "edit": 100.0}
  }]
}
```

| Endpoint | Purpose |
|---|---|
| `GET /match?name=Ali%20Mohammed&dob=16-12-1990` | same as above, via query string |
| `POST /match/batch` `{"items": [{"name": "...", "dob": "..."}]}` | screen up to 1000 people at once (no LLM) |
| `POST /reload` | re-read the database |
| `GET /health` | record counts and which AI layers are on |

Calling it from your application:
```python
import httpx
r = httpx.post("http://localhost:8000/match", json={"name": "Ali Mohammed", "dob": "16-12-1990"})
for m in r.json()["matches"]:
    print(m["score"], m["name"], m["match_type"], m["recommended_action"])
```

## Turn on the AI layers

```bash
# Semantic embeddings (multilingual; downloads about 470 MB once). Useful for names in non-Latin scripts.
pip install sentence-transformers
export ENABLE_EMBEDDINGS=1

# LLM verification of the top results
export LLM_PROVIDER=gemini GEMINI_API_KEY=...      # or: LLM_PROVIDER=openai OPENAI_API_KEY=...
```

## Docker

```bash
docker build -t name-matcher .
docker run -p 8000:8000 -e DATABASE_URL=... -e DOB_COLUMN=dob name-matcher
```

## Tuning

* **Thresholds and caps.** These are constants at the top of `app/scorer.py` (`REORDERED`, `VARIANT`, `PARTIAL_CAP`, `INITIAL_CAP`, `CONFLICT_CAP`). DOB factors are in `app/dob.py`, and risk/action rules in `app/decision.py`.
* **Name variants.** Extend `NICKNAMES` in `app/normalize.py` with your region's transliterations (Mohammed/Muhammad/Mohamed, Hussain/Hussein, and so on).
* **Weights.** With labelled match/non-match pairs, fit `WEIGHTS` with logistic regression on the `components` output.
* **Scale.** The index is held in memory and takes about 0.6 s for 200k names. For tens of millions, move candidate retrieval to pgvector, FAISS or `pg_trgm`, and keep this scorer for the final ranking.

## Project layout

```
app/
  normalize.py   cleaning, transliteration, name variants
  scorer.py      component-aware hybrid name similarity -> 0-100 %
  dob.py         DOB parsing and comparison
  decision.py    name + DOB -> verdict, risk level, action, reasons
  matcher.py     indexing, candidate retrieval, ranking, LLM blend
  embeddings.py  optional sentence-transformers
  llm.py         optional Gemini / OpenAI re-ranking
  db.py          load records from any SQL database or CSV
  main.py        FastAPI service
static/index.html            screening UI
cli.py                       command-line tool
scripts/run_scenarios.py     15-scenario report -> reports/scenario_report.csv
tests/                       pytest suite (incl. test_sanctions_scenarios.py)
data/sample_names.csv        demo database (63 names, some with DOB)
data/sanctions_reference.csv single reference record: Ali Mohammed, 16-12-1990
```
