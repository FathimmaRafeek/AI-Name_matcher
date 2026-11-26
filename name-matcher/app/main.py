"""FastAPI service exposing the name matcher.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs     UI: http://localhost:8000/
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import db, llm
from .matcher import NameMatcher

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("name-matcher")

STATIC = Path(__file__).resolve().parent.parent / "static"
state: dict[str, NameMatcher] = {}


def _load_records() -> list[tuple[str, str]]:
    csv_path = os.getenv("NAMES_CSV")
    if csv_path:
        return db.load_from_csv(csv_path)
    return db.load_from_db()


@asynccontextmanager
async def lifespan(_: FastAPI):
    records = _load_records()
    state["matcher"] = NameMatcher(records)
    log.info("Indexed %d names", len(records))
    yield


app = FastAPI(title="AI Name Matcher & Sanctions Screening", version="2.0.0", lifespan=lifespan)


class MatchRequest(BaseModel):
    name: str = Field(..., min_length=1, examples=["Ali Mohammed"])
    dob: str | None = Field(None, description="Date of birth, DD-MM-YYYY (optional)", examples=["16-12-1990"])
    top_k: int = Field(10, ge=1, le=200)
    min_score: float = Field(50.0, ge=0, le=100)
    use_llm: bool | None = Field(None, description="Override LLM re-ranking (default: on if configured)")


class BatchItem(BaseModel):
    name: str = Field(..., min_length=1)
    dob: str | None = None


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(5, ge=1, le=50)
    min_score: float = Field(60.0, ge=0, le=100)


def _run(name: str, dob: str | None, top_k: int, min_score: float, use_llm: bool | None = None):
    try:
        return asdict(state["matcher"].match(name, dob, top_k, min_score, use_llm))
    except ValueError as exc:  # bad DOB format
        raise HTTPException(422, str(exc)) from exc


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    m = state["matcher"]
    return {
        "status": "ok",
        "records": len(m),
        "records_with_dob": sum(d is not None for d in m.dobs),
        "embeddings": m.embedder.enabled,
        "llm": llm.llm_enabled(),
    }


@app.post("/match")
def match(req: MatchRequest):
    return _run(req.name, req.dob, req.top_k, req.min_score, req.use_llm)


@app.get("/match")
def match_get(
    name: str = Query(..., min_length=1),
    dob: str | None = Query(None, description="DD-MM-YYYY"),
    top_k: int = Query(10, ge=1, le=200),
    min_score: float = Query(50.0, ge=0, le=100),
):
    return _run(name, dob, top_k, min_score)


@app.post("/match/batch")
def match_batch(req: BatchRequest):
    return [_run(i.name, i.dob, req.top_k, req.min_score, use_llm=False) for i in req.items]


@app.post("/reload")
def reload_index():
    """Re-read the database (call after inserting/updating names)."""
    try:
        records = _load_records()
    except Exception as exc:
        raise HTTPException(500, f"Could not load names: {exc}") from exc
    state["matcher"].load(records)
    return {"status": "reloaded", "records": len(records)}
