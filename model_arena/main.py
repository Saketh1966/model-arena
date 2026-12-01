"""FastAPI application for ModelArena."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from model_arena import __version__
from model_arena.evaluator import (
    MODEL_CATALOG,
    ArenaService,
    EvalRunRequest,
    PairwiseVoteRequest,
    default_eval_dataset,
)


def create_app() -> FastAPI:
    arena = ArenaService()
    app = FastAPI(title="ModelArena", version=__version__)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "models": len(MODEL_CATALOG)}

    @app.get("/api/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"models": [{"id": k, **v, "elo": arena.elo_ratings.get(k, 1200.0)} for k, v in MODEL_CATALOG.items()]}

    @app.get("/api/v1/dataset/default")
    async def get_dataset() -> dict[str, Any]:
        return {"items": [d.model_dump() for d in default_eval_dataset()]}

    @app.post("/api/v1/evals/run")
    async def run_eval(body: EvalRunRequest) -> dict[str, Any]:
        return arena.run_evaluation(body)

    @app.post("/api/v1/arena/vote")
    async def vote(body: PairwiseVoteRequest) -> dict[str, Any]:
        return {"elo_leaderboard": arena.record_pairwise_vote(body)}

    @app.get("/api/v1/leaderboard")
    async def leaderboard() -> dict[str, Any]:
        return {"elo_leaderboard": dict(sorted(arena.elo_ratings.items(), key=lambda x: -x[1])), "history_count": len(arena.eval_history)}

    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
