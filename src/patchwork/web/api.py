"""FastAPI application for the browser Patchwork client."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .schemas import ActionRequest, CreateGameRequest
from .sessions import SessionError, SessionStore

VITE_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def create_app() -> FastAPI:
    app = FastAPI(title="Patchwork UI API", version="0.1.0")
    app.state.sessions = SessionStore()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=VITE_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(SessionError)
    async def session_error(_: Request, exc: SessionError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": app.version}

    @app.post("/api/games")
    def create_game(request: CreateGameRequest):
        session = app.state.sessions.create(
            human_player=request.humanPlayer,
            opponent=request.opponent,
            seed=request.seed,
            shuffle=request.shufflePatches,
        )
        return session.start()

    @app.get("/api/games/{game_id}")
    def get_game(game_id: str):
        return app.state.sessions.get(game_id).payload()

    @app.post("/api/games/{game_id}/actions")
    def action(game_id: str, request: ActionRequest):
        return app.state.sessions.get(game_id).apply_human(request)

    @app.delete("/api/games/{game_id}")
    def delete_game(game_id: str):
        app.state.sessions.delete(game_id)
        return {"deleted": True}

    # In a production build, serve the compiled Vite app from the same origin.
    # During development Vite runs separately and proxies /api to this server.
    static_dir = Path(__file__).resolve().parents[3] / "ui" / "dist"
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="ui")

    return app


app = create_app()
