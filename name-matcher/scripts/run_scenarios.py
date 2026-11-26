"""Runs the 15 'Ali Mohammed' sanctions scenarios and writes a report.

    python scripts/run_scenarios.py            # prints table, writes reports/scenario_report.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.matcher import NameMatcher  # noqa: E402
from tests.test_sanctions_scenarios import REFERENCE, SCENARIOS  # noqa: E402

EXPECTED = {
    1: "100% exact match", 2: "Very high match", 3: "High potential match",
    4: "High name match; reversed order", 5: "Potential match; initial",
    6: "Name match, DOB conflict", 7: "Name-based potential match", 8: "Partial name match",
    9: "Partial name match with DOB conflict", 10: "High potential match",
    11: "Exact after normalisation", 12: "Exact after normalisation", 13: "Partial name match",
    14: "Weak name match; not identity confirmation", 15: "Name mismatch despite DOB match",
}


def main() -> None:
    m = NameMatcher(REFERENCE)
    rows = []
    for no, name, dob, *_ in SCENARIOS:
        r = m.match(name, dob, min_score=0).matches[0]
        rows.append({
            "No": no, "Search name": name, "DOB entered": dob or "not entered",
            "Expected": EXPECTED[no], "Name score %": r.name_score, "Overall score %": r.score,
            "Name strength": r.name_strength, "DOB status": r.dob_status, "System verdict": r.match_type,
            "Risk": r.risk_level, "Identity confirmed": "Yes" if r.identity_confirmed else "No",
            "Action": r.recommended_action, "Reasons": "; ".join(r.reasons),
        })
    out = ROOT / "reports" / "scenario_report.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['No']:>2}  {r['Search name']:<20}{r['DOB entered']:<13}{r['Overall score %']:>6.1f}%  "
              f"name {r['Name score %']:>6.1f}%  {r['Risk']:<7}{r['System verdict']}")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
