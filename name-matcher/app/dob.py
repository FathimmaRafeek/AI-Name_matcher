"""Date-of-birth parsing and comparison.

DOB is a *secondary* identifier: it can confirm or weaken a name match, but it
can never create one. A matching DOB on a different name stays a non-match.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

# Status values
MATCH = "match"
PARTIAL = "partial"            # same year and one of day/month equal, or day & month swapped
YEAR_MATCH = "year_match"      # only a year is known on one side, and it matches
MISMATCH = "mismatch"
NOT_PROVIDED = "not_provided"  # user did not enter a DOB
NOT_ON_RECORD = "not_on_record"  # reference record has no DOB

# Multiplier applied to the name score for each status (never > 1.0)
DOB_FACTOR = {
    MATCH: 1.00,
    PARTIAL: 0.90,
    YEAR_MATCH: 0.95,
    MISMATCH: 0.70,
    NOT_PROVIDED: 0.90,
    NOT_ON_RECORD: 0.90,
}


@dataclass(frozen=True)
class DOB:
    year: int
    month: int | None = None
    day: int | None = None

    def __str__(self) -> str:
        if self.month and self.day:
            return f"{self.day:02d}-{self.month:02d}-{self.year}"
        return str(self.year)


def parse_dob(value: str | date | None) -> DOB | None:
    """Accepts dd-mm-yyyy, dd/mm/yyyy, dd.mm.yyyy, yyyy-mm-dd, or a bare year."""
    if value is None:
        return None
    if isinstance(value, date):
        return DOB(value.year, value.month, value.day)
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}", s):
        return DOB(int(s))
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s)
        if not m:
            raise ValueError(f"Unrecognised DOB format: {value!r} (use DD-MM-YYYY)")
        d, mo, y = map(int, m.groups())
    date(y, mo, d)  # validates (raises ValueError for 31-02-1990 etc.)
    return DOB(y, mo, d)


def compare_dob(query: DOB | None, ref: DOB | None) -> str:
    if query is None:
        return NOT_PROVIDED
    if ref is None:
        return NOT_ON_RECORD
    if query.year != ref.year:
        return MISMATCH
    if query.month is None or ref.month is None:
        return YEAR_MATCH
    if (query.day, query.month) == (ref.day, ref.month):
        return MATCH
    if (query.day, query.month) == (ref.month, ref.day):
        return PARTIAL  # day/month transposed (US vs EU format)
    if query.day == ref.day or query.month == ref.month:
        return PARTIAL
    return MISMATCH
