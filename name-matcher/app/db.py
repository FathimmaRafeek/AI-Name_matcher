"""Load names from your database (any SQLAlchemy URL) or a CSV file.

Configure with environment variables:
  DATABASE_URL   e.g. postgresql+psycopg2://user:pass@host/db, mysql+pymysql://..., sqlite:///data/names.db
  NAME_TABLE     table holding the names           (default: persons)
  ID_COLUMN      primary key column                 (default: id)
  NAME_COLUMN    full-name column                   (default: full_name)
  DOB_COLUMN     optional date-of-birth column      (default: none)
  NAME_QUERY     optional custom SQL returning (id, name[, dob]) - overrides the columns above,
                 e.g. "SELECT id, first_name || ' ' || last_name FROM customers"
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from sqlalchemy import create_engine, text

DEFAULT_DOB_COLUMN = "dob"  # used for the bundled sample DB
DEFAULT_DB = f"sqlite:///{Path(__file__).resolve().parent.parent / 'data' / 'names.db'}"


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_names.csv"


def load_from_db(url: str | None = None) -> list[tuple]:
    url = url or os.getenv("DATABASE_URL", DEFAULT_DB)
    if url == DEFAULT_DB and not Path(DEFAULT_DB.replace("sqlite:///", "")).exists():
        seed_sqlite_from_csv(SAMPLE_CSV)  # first run with no DB configured: use the sample data
    query = os.getenv("NAME_QUERY")
    if not query:
        table = os.getenv("NAME_TABLE", "persons")
        id_col = os.getenv("ID_COLUMN", "id")
        name_col = os.getenv("NAME_COLUMN", "full_name")
        dob_col = os.getenv("DOB_COLUMN", DEFAULT_DOB_COLUMN if url == DEFAULT_DB else "")
        cols = f"{id_col}, {name_col}" + (f", {dob_col}" if dob_col else "")
        query = f"SELECT {cols} FROM {table} WHERE {name_col} IS NOT NULL"
    engine = create_engine(url)
    with engine.connect() as conn:
        return [
            (str(r[0]), str(r[1]), (r[2] if len(r) > 2 else None))
            for r in conn.execute(text(query))
        ]


def load_from_csv(path: str | Path) -> list[tuple]:
    """CSV with id/full_name/dob-style or expanded sanctions columns."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = {name.strip().lower(): name for name in (reader.fieldnames or []) if name}

        def value(row: dict, *names: str) -> str:
            for name in names:
                field = fields.get(name.strip().lower())
                if field:
                    result = row.get(field)
                    if result:
                        return str(result).strip()
            return ""

        rows = []
        for row in reader:
            record_id = value(row, "id", "ID")
            full_name = value(row, "full_name", "Full Name", "name")
            dob = value(row, "dob", "DOB") or None
            if full_name:
                rows.append((record_id or "", full_name, dob))
        return rows


def seed_sqlite_from_csv(csv_path: str | Path, db_url: str = DEFAULT_DB) -> int:
    rows = load_from_csv(csv_path)
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS persons"))
        conn.execute(text("CREATE TABLE persons (id TEXT PRIMARY KEY, full_name TEXT NOT NULL, dob TEXT)"))
        conn.execute(
            text("INSERT INTO persons (id, full_name, dob) VALUES (:id, :n, :d)"),
            [{"id": i, "n": n, "d": d} for i, n, d in rows],
        )
    return len(rows)
