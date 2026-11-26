"""Command-line usage:

    python cli.py "Ali Mohammed" --dob 16-12-1990
    python cli.py "Donald Trump" --min 70 --top 20
    python cli.py "Ali Mohammed" --csv data/sanctions_reference.csv
"""
import argparse

from app import db
from app.matcher import NameMatcher


def main() -> None:
    ap = argparse.ArgumentParser(description="AI name matcher / sanctions screening")
    ap.add_argument("name")
    ap.add_argument("--dob", help="Date of birth, DD-MM-YYYY")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min", type=float, default=50.0)
    ap.add_argument("--csv", help="Read records from a CSV (id,full_name[,dob]) instead of the database")
    ap.add_argument("--llm", action="store_true", help="Enable LLM re-ranking (needs LLM_PROVIDER + key)")
    args = ap.parse_args()

    records = db.load_from_csv(args.csv) if args.csv else db.load_from_db()
    r = NameMatcher(records).match(args.name, args.dob, args.top, args.min, use_llm=args.llm)

    print(f'\nQuery: "{r.query}"  DOB: {r.query_dob or "not entered"}  ->  normalized: "{r.normalized_query}"')
    print(f"{len(r.matches)} matches from {r.total_records} records in {r.took_ms} ms\n")
    print(f"{'#':<3}{'Overall':>8}{'Name':>8}  {'Record':<22}{'DOB':<12}{'Risk':<7}Verdict")
    print("-" * 100)
    for i, m in enumerate(r.matches, 1):
        print(f"{i:<3}{m.score:>7.1f}%{m.name_score:>7.1f}%  {m.name[:21]:<22}{(m.dob or '-'):<12}"
              f"{m.risk_level:<7}{m.match_type}")
        print(f"{'':<29}-> {m.recommended_action}; " + "; ".join(m.reasons))


if __name__ == "__main__":
    main()
