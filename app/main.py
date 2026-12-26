"""FastAPI app: `uvicorn --factory app.main:create_app`.

A factory, so settings are read when the server starts, not when the module is imported."""

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_core.exceptions import OutputParserException

from app import __version__
from app.api import router
from app.config import Settings, get_settings
from app.services import Services, build_services

log = logging.getLogger("ai-service")


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


def _models(s: Settings) -> dict[str, str]:
    """Which provider and model each feature uses, e.g. {"assistant": "openai:gpt-4o-mini", ...}."""
    return {
        "assistant": f"{s.assistant}:{s.chat_model_for(s.assistant)}",
        "categorize": f"{s.categorizer}:{s.chat_model_for(s.categorizer)}",
        "embeddings": f"{s.embedding_provider}:{s.embedding_model}",
    }


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """`services` can be passed in (tests use fake models); otherwise they are built from the settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(settings or get_settings())
        s = app.state.services.settings
        log.info(
            "AI service ready: assistant=%s categorize=%s embeddings=%s",
            *_models(s).values(),
        )
        yield
        app.state.services.client.close()

    cfg = settings or (services.settings if services else get_settings())
    logging.basicConfig(level=cfg.log_level)
    app = FastAPI(
        title="InstaAccounting AI service",
        version=__version__,
        lifespan=lifespan,
        docs_url=None if cfg.app_env == "production" else "/docs",
        redoc_url=None,
    )
    app.include_router(router)

    @app.get("/health", tags=["health"])
    def health(request: Request):
        s = request.app.state.services.settings
        return {
            "status": "ok",
            "version": __version__,
            **_models(s),
            "vector_store": "qdrant" if s.qdrant_url else "qdrant-embedded",
        }

    @app.get("/health/ready", tags=["health"])
    def ready(request: Request):
        """Ready once the vector store opens, which also proves the embedding model answers."""
        try:
            request.app.state.services.store()
        except Exception as exc:
            log.warning("not ready: %s", exc)
            return _error(503, "not_ready", f"Vector store or embedding model unavailable: {type(exc).__name__}")
        return {"status": "ready"}

    # A model or vector store that cannot be reached is the usual failure: say so instead of a bare 500.
    unreachable: list[type[BaseException]] = [ConnectionError, httpx.ConnectError, httpx.TimeoutException]
    try:
        import openai

        unreachable += [openai.APIConnectionError, openai.APITimeoutError]

        @app.exception_handler(openai.AuthenticationError)
        async def _openai_auth(_: Request, exc: Exception):
            return _error(502, "provider_auth", "The OpenAI API rejected the API key")

        @app.exception_handler(openai.RateLimitError)
        async def _openai_rate(_: Request, exc: Exception):
            return _error(503, "provider_busy", "The OpenAI API is rate limiting requests; try again shortly")
    except ImportError:  # pragma: no cover
        pass

    async def _unreachable(_: Request, exc: Exception):
        log.warning("provider unreachable: %r", exc)
        return _error(503, "provider_unavailable", "The AI model or vector store could not be reached")

    for exc_type in unreachable:
        app.add_exception_handler(exc_type, _unreachable)

    @app.exception_handler(OutputParserException)
    async def _unreadable(_: Request, exc: Exception):
        return _error(502, "unreadable_answer", "The model returned an answer that could not be read; try again")

    return app
