"""FastAPI application for Lexicon — Semantic Name Explorer."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from name_explorer.angles import expand_angles
from name_explorer.availability import AvailabilityChecker
from name_explorer.embedder import Embedder, OnnxEmbedder
from name_explorer.engine import LexiconEngine

_REPO_ROOT = Path(__file__).resolve().parents[2]


class SeedPayload(BaseModel):
    text: str
    mode: Literal["pin", "focus", "repel"] = "pin"
    sense_idx: int | None = Field(default=None, ge=0)


SeedInput = SeedPayload


class SearchRequest(BaseModel):
    seeds: list[SeedPayload | str] = Field(default_factory=list)
    angles: list[str | dict[str, Any]] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    steer_toward: str = Field(default="", max_length=200)
    steer_away: str = Field(default="", max_length=200)
    compass: str | None = Field(default=None, max_length=32)
    compass_strength: float = Field(default=0.55, ge=0.0, le=0.70)
    regex: str = Field(default="", max_length=200)
    obscurity: float = Field(default=0.5, ge=0.0, le=1.0)
    lateral: float = Field(default=0.5, ge=0.0, le=1.0)
    pos: list[str] = Field(default_factory=list)
    ngrams: list[int] = Field(default_factory=list)
    blend: Literal["centroid", "any"] = "centroid"
    exclude_ids: list[int] = Field(default_factory=list)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=60, ge=1, le=500)


class ExpandAnglesRequest(BaseModel):
    seeds: list[SeedPayload | str] = Field(default_factory=list)
    count: int = Field(default=8, ge=1, le=16)
    refresh: bool = False


class AvailabilityRequest(BaseModel):
    words: list[str] = Field(default_factory=list, max_length=50)


def _default_data_dir() -> Path:
    env_dir = os.environ.get("NAME_EXPLORER_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return _REPO_ROOT / "data"


def _serialize_seeds(seeds: list[SeedPayload | str]) -> list[dict[str, Any] | str]:
    out: list[dict[str, Any] | str] = []
    for s in seeds:
        if isinstance(s, SeedPayload):
            entry: dict[str, Any] = {"text": s.text, "mode": s.mode}
            if s.sense_idx is not None:
                entry["sense_idx"] = s.sense_idx
            out.append(entry)
        else:
            out.append(s)
    return out


def create_app(
    data_dir: Path | str | None = None,
    embedder: Embedder | None = None,
    *,
    engine: LexiconEngine | None = None,
    availability_checker: AvailabilityChecker | None = None,
    static_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
    allow_llm: bool = True,
) -> FastAPI:
    """Create and configure the Name Explorer FastAPI application."""
    resolved_static = Path(static_dir) if static_dir is not None else (_REPO_ROOT / "static")
    resolved_docs = Path(docs_dir) if docs_dir is not None else (_REPO_ROOT / "docs")
    resolved_data = Path(data_dir) if data_dir is not None else _default_data_dir()

    checker = availability_checker or AvailabilityChecker()

    state: dict[str, Any] = {
        "engine": engine,
        "embedder": embedder,
        "data_dir": resolved_data,
        "allow_llm": allow_llm,
    }

    # If caller explicitly passed data_dir (e.g., tests or custom runtime), load eagerly.
    if state["engine"] is None and data_dir is not None:
        active_embedder = state["embedder"]
        if active_embedder is None:
            try:
                active_embedder = OnnxEmbedder()
            except FileNotFoundError:
                active_embedder = None
            state["embedder"] = active_embedder
        state["engine"] = LexiconEngine(resolved_data, embedder=active_embedder)

    def get_engine() -> LexiconEngine:
        eng = state["engine"]
        if eng is not None:
            return eng
        db_file = state["data_dir"] / "lexicon.db"
        if not db_file.exists():
            raise HTTPException(
                status_code=503,
                detail="Lexicon database is not available yet.",
            )
        active_embedder = state["embedder"]
        if active_embedder is None:
            try:
                active_embedder = OnnxEmbedder()
            except FileNotFoundError:
                active_embedder = None
            state["embedder"] = active_embedder
        eng = LexiconEngine(state["data_dir"], embedder=active_embedder)
        state["engine"] = eng
        return eng

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None and (state["data_dir"] / "lexicon.db").exists():
            get_engine()
        yield

    application = FastAPI(
        title="Lexicon — Semantic Name Explorer",
        version="0.1.0",
        lifespan=lifespan,
    )

    if resolved_static.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(resolved_static)),
            name="static",
        )

    @application.get("/", include_in_schema=False)
    def serve_index() -> Any:
        index_path = resolved_static / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        return JSONResponse(
            {"status": "ok", "detail": "static/index.html not found"},
            status_code=404,
        )

    @application.get("/docs/ui-mockup.jpg", include_in_schema=False)
    def serve_mockup() -> FileResponse:
        mockup_path = resolved_docs / "ui-mockup.jpg"
        if not mockup_path.is_file():
            raise HTTPException(status_code=404, detail="ui-mockup.jpg not found")
        return FileResponse(mockup_path, media_type="image/jpeg")

    @application.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        return get_engine().stats()

    @application.post("/api/search")
    def api_search(req: SearchRequest) -> dict[str, Any]:
        return get_engine().search(
            seeds=_serialize_seeds(req.seeds),
            angles=req.angles,
            domains=req.domains,
            steer_toward=req.steer_toward,
            steer_away=req.steer_away,
            compass=req.compass,
            compass_strength=req.compass_strength,
            regex=req.regex,
            obscurity=req.obscurity,
            lateral=req.lateral,
            pos=req.pos,
            ngrams=req.ngrams,
            blend=req.blend,
            exclude_ids=req.exclude_ids,
            offset=req.offset,
            limit=req.limit,
        )

    @application.get("/api/word/{id_or_word}")
    def api_word(id_or_word: str) -> dict[str, Any]:
        detail = get_engine().get_word(id_or_word)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Word not found: {id_or_word}")
        return detail

    @application.post("/api/expand-angles")
    async def api_expand_angles(req: ExpandAnglesRequest) -> dict[str, Any]:
        return await expand_angles(
            _serialize_seeds(req.seeds),
            get_engine(),
            count=req.count,
            refresh=req.refresh,
            allow_llm=state["allow_llm"],
        )

    @application.post("/api/availability")
    async def api_availability(req: AvailabilityRequest) -> dict[str, Any]:
        results = await checker.check(req.words)
        return {"results": results}

    return application


app = create_app()
