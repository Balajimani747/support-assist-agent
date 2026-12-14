"""FastAPI service exposing the same core as the Streamlit demo.

Run:  uvicorn support_assist.api.main:create_app --factory --port 8080
Docs: http://localhost:8080/docs

The API is stateless: clients send the conversation history with each request.
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from support_assist import __version__
from support_assist.api import schemas as s
from support_assist.config_files import ConfigError
from support_assist.container import AppContainer, build_container
from support_assist.models import ChatMessage, Document, Sentiment, label_from_score
from support_assist.observability import tracing_status
from support_assist.settings import Settings, configure_logging

logger = logging.getLogger(__name__)


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def require_api_key(
    request: Request, x_api_key: str | None = Header(default=None, alias="X-API-Key")
) -> None:
    """When API_KEY is configured, every /v1 call must send it in the X-API-Key header."""
    expected = request.app.state.container.settings.api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _history(messages: list[s.MessageIn]) -> list[ChatMessage]:
    return [ChatMessage(m.role, m.content) for m in messages]


router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@router.post("/chat", response_model=s.ChatResponse, summary="Send a customer message")
def chat(body: s.ChatRequest, c: AppContainer = Depends(get_container)) -> s.ChatResponse:
    """Runs guardrails, hybrid retrieval, the LLM answer and live sentiment for one turn."""
    return s.ChatResponse.from_turn(c.chat_service.respond(body.message, _history(body.history)))


@router.post("/sentiment", response_model=s.SentimentOut, summary="Score sentiment and emotion")
def sentiment(body: s.SentimentRequest, c: AppContainer = Depends(get_container)):
    return s.SentimentOut.from_model(c.sentiment.analyze(body.text, body.context))


@router.post("/summary", response_model=s.SummaryOut, summary="Post-call summary")
def summary(body: s.SummaryRequest, c: AppContainer = Depends(get_container)):
    scores = [max(-1.0, min(1.0, x)) for x in body.sentiment_scores]
    sentiments = [Sentiment(label_from_score(x), x, "external") for x in scores]
    return s.SummaryOut.from_model(c.summary_agent.summarise(_history(body.messages), sentiments))


@router.post("/knowledge/search", response_model=s.SearchResponse, summary="Hybrid search only")
def search(body: s.SearchRequest, c: AppContainer = Depends(get_container)):
    results = c.knowledge.search(body.query, top_k=body.top_k)
    return s.SearchResponse(results=[s.RetrievedOut.from_model(r) for r in results])


@router.get("/knowledge/documents", response_model=s.DocumentList, summary="List documents")
def list_documents(limit: int = 50, offset: int = 0, c: AppContainer = Depends(get_container)):
    total, docs = c.knowledge.list_documents(limit=min(max(limit, 1), 200), offset=max(offset, 0))
    return s.DocumentList(
        total=total, documents=[s.DocumentOut(id=d.id, title=d.title, text=d.text) for d in docs]
    )


@router.post("/knowledge/documents", status_code=201, summary="Add or update documents")
def upsert_documents(body: s.DocumentsIn, c: AppContainer = Depends(get_container)):
    c.knowledge.add_documents([Document(d.id, d.title, d.text) for d in body.documents])
    return {"upserted": len(body.documents), "total": c.knowledge.count()}


@router.delete("/knowledge/documents/{doc_id}", summary="Delete a document")
def delete_document(doc_id: str, c: AppContainer = Depends(get_container)):
    if not c.knowledge.delete_documents([doc_id]):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id, "total": c.knowledge.count()}


@router.get("/scenarios", response_model=s.ScenarioList, summary="Demo scenarios and presets")
def scenarios(c: AppContainer = Depends(get_container)):
    return s.ScenarioList(
        preset_questions=list(c.scenarios.preset_questions),
        scenarios=[
            s.ScenarioOut(
                id=x.id, title=x.title, description=x.description,
                mode=x.mode, max_turns=x.max_turns,
            )
            for x in c.scenarios.scenarios
        ],
    )


@router.post(
    "/simulate/customer-message", response_model=s.SimulateResponse,
    summary="Next message from the simulated customer",
)
def simulate(body: s.SimulateRequest, c: AppContainer = Depends(get_container)):
    try:
        scenario = c.scenarios.get(body.scenario_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown scenario") from exc
    message = c.customer_simulator.next_message(scenario, _history(body.history), body.turn_index)
    return s.SimulateResponse(message=message)


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Application factory. Pass a container in tests; otherwise it is built at startup."""
    settings = container.settings if container else Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        app.state.container = container or build_container(settings)
        if not settings.api_key:
            logger.warning("API_KEY is not set: /v1 endpoints are open (development only)")
        yield

    app = FastAPI(
        title="Support Assist Agent API",
        version=__version__,
        description="Hybrid-RAG chat, live sentiment, guardrails and post-call summary.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["X-API-Key", "Content-Type"],
        )

    @app.get("/health", tags=["ops"], summary="Liveness probe")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"], summary="Readiness probe with component status")
    def ready(c: AppContainer = Depends(get_container)) -> dict:
        llm = c.llm
        return {
            "status": "ready",
            "version": __version__,
            "documents": c.knowledge.count(),
            "vector_store": c.knowledge.description,
            "tracing": tracing_status(),
            "llm": f"groq/{llm.model_name}" if llm else "offline-fallback",
            "llm_health": None if llm is None else ("ok" if llm.last_error is None else "degraded"),
        }

    @app.exception_handler(ConfigError)
    async def config_error_handler(_: Request, exc: ConfigError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": f"Configuration error: {exc}"})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")  # details stay in the log, never in the response
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    app.include_router(router)
    return app
