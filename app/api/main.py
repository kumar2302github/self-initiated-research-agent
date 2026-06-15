# app/api/main.py

"""
FastAPI layer for the Self-Initiated Research Agent.
3 endpoints + SSE streaming + HITL resume.
"""

import json
import logging
import uuid
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.graph.builder import get_agent_graph
from app.graph.hitl import get_pending_questions
from app.schemas.models import ResearchBrief
logger = logging.getLogger(__name__)
from contextlib import asynccontextmanager
from app.graph.builder import shutdown_agent_graph


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await shutdown_agent_graph()


app = FastAPI(
    title="Self-Initiated Research Agent",
    description="Streams agent progress via SSE. HITL-aware.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response models ────────────────────────────────────────────────

class ResearchGoalRequest(BaseModel):
    goal: str = Field(..., min_length=10)
    max_iterations: int = Field(default=5, ge=1, le=10)


class UserAnswerRequest(BaseModel):
    answers: list[str] = Field(..., min_length=1)


class AgentStatusResponse(BaseModel):
    thread_id: str
    status: str
    iteration_count: int
    papers_found: int
    pending_questions: list[str]
    research_brief: Optional[ResearchBrief] = None


# ── SSE helper ────────────────────────────────────────────────────────────────

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def event_stream(
    thread_id: str,
    input_state: Optional[dict],
) -> AsyncIterator[str]:
    """Stream agent progress as SSE events until pause or completion."""
    config = {"configurable": {"thread_id": thread_id}}
    research_app = await get_agent_graph()

    try:
        # Stream node lifecycle events
        async for event in research_app.astream_events(
            input_state, config=config, version="v2"
        ):
            kind = event.get("event")
            name = event.get("name", "")

            if kind == "on_chain_start" and name in {
                "planning",
                "paper_collection",
                "ranking",
                "context_budgeting",
                "gap_analysis",
                "clarification",
                "synthesis",
            }:
                yield _sse("node_started", {"node": name})

            elif kind == "on_chain_end" and name == "paper_collection":
                out = (event.get("data") or {}).get("output") or {}
                papers = out.get("papers", []) if isinstance(out, dict) else []
                yield _sse("papers_found", {"count": len(papers)})

        # ── Stream finished. Now read the settled state ONCE. ─────────────────
        snap = await research_app.aget_state(config)
        state = snap.values or {}

        if snap.next:
            # Graph is paused (interrupt boundary). Surface gaps as questions.
            questions = await get_pending_questions(research_app, config)
            logger.info(
                f"event_stream: paused at {snap.next}, "
                f"gaps={len(state.get('gaps') or [])}, questions={len(questions)}"
            )
            yield _sse(
                "questions_ready",
                {"questions": questions, "thread_id": thread_id},
            )
        else:
            # Graph completed — emit the brief.
            brief = state.get("research_brief")
            yield _sse(
                "complete",
                {
                    "research_brief": (
                        brief.model_dump()
                        if brief is not None and hasattr(brief, "model_dump")
                        else brief
                    )
                },
            )

    except Exception as e:
        logger.exception("event_stream error")
        yield _sse("error", {"message": str(e)})


# ── Endpoint 1: start ────────────────────────────────────────────────────────

@app.post("/research")
async def start_research(request: ResearchGoalRequest):
    thread_id = str(uuid.uuid4())

    input_state = {
        "goal": request.goal,
        "max_iterations": request.max_iterations,
        "iteration_count": 0,
        "papers": [],
        "gaps": [],
        "conversation_history": [],
        "failed_searches": [],
        "search_queries_tried": [],
        "user_preferences": {},
    }

    return StreamingResponse(
        event_stream(thread_id, input_state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Thread-ID": thread_id},
    )


# ── Endpoint 2: respond (HITL resume) ─────────────────────────────────────────

@app.post("/research/{thread_id}/respond")
async def respond_to_questions(thread_id: str, request: UserAnswerRequest):
    config = {"configurable": {"thread_id": thread_id}}
    research_app = await get_agent_graph()

    try:
        snap = await research_app.aget_state(config)
    except Exception:
        raise HTTPException(status_code=404, detail="Thread not found")

    if not snap.next:
        raise HTTPException(
            status_code=400, detail="Agent is not paused; cannot submit answers."
        )

    pending = await get_pending_questions(research_app, config)

    structured = [
        {
            "question": pending[i] if i < len(pending) else "",
            "answer": ans,
            "question_type": "clarification",
        }
        for i, ans in enumerate(request.answers)
    ]

    await research_app.aupdate_state(
        config, {"user_answers": structured}, as_node="human_input"
    )

    return StreamingResponse(
        event_stream(thread_id, None),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# ── Endpoint 3: status ────────────────────────────────────────────────────────

@app.get("/research/{thread_id}/status", response_model=AgentStatusResponse)
async def get_status(thread_id: str) -> AgentStatusResponse:
    config = {"configurable": {"thread_id": thread_id}}
    research_app = await get_agent_graph()

    try:
        snap = await research_app.aget_state(config)
    except Exception:
        raise HTTPException(status_code=404, detail="Thread not found")

    state = snap.values
    is_paused = bool(snap.next)

    pending = (
        await get_pending_questions(research_app, config) if is_paused else []
    )

    if state.get("status") == "error":
        status = "error"
    elif state.get("research_brief"):
        status = "completed"
    elif is_paused and pending:
        status = "paused"
    else:
        status = "running"

    return AgentStatusResponse(
        thread_id=thread_id,
        status=status,
        iteration_count=state.get("iteration_count", 0),
        papers_found=len(state.get("papers", []) or []),
        pending_questions=pending,
        research_brief=state.get("research_brief"),
    )


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    logger.error(f"422 validation error: {exc.errors()}")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal agent error", "error": str(exc)},
    )
