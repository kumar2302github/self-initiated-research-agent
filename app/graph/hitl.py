# app/graph/hitl.py

"""
HITL helpers — run until pause, read pending questions, resume, time-travel.
"""

import logging
from typing import Any, Optional

from app.graph.builder import get_agent_graph

logger = logging.getLogger(__name__)


# ── 1. Run until HITL pause ───────────────────────────────────────────────────

async def run_until_pause(
    goal: str,
    thread_id: str,
    user_preferences: Optional[dict] = None,
    max_iterations: int = 5,
) -> dict:
    app = await get_agent_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial: dict[str, Any] = {
        "goal": goal,
        "user_preferences": user_preferences or {},
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "papers": [],
        "gaps": [],
        "conversation_history": [],
        "failed_searches": [],
        "search_queries_tried": [],
    }
    logger.info(f"run_until_pause: thread_id={thread_id}")
    return await app.ainvoke(initial, config=config)


# ── 2. Inspect pending questions ──────────────────────────────────────────────

async def get_pending_questions(app, config: dict) -> list[str]:
    """Return the question texts (or gap descriptions) waiting for the user."""
    snapshot = await app.aget_state(config)
    state = snapshot.values or {}

    # Prefer typed clarifying questions if clarification_node already ran
    cq = state.get("clarifying_questions") or []
    if cq:
        return [
            q.question if hasattr(q, "question") else str(q.get("question", q))
            for q in cq
        ]

    # Otherwise fall back to gap descriptions (we're paused before clarification)
    gaps = state.get("gaps") or []
    out = []
    for g in gaps[:5]:
        if hasattr(g, "description"):
            out.append(g.description)
        elif isinstance(g, dict):
            out.append(g.get("description", str(g)))
        else:
            out.append(str(g))
    return out



# ── 3. Resume with answers ────────────────────────────────────────────────────

async def resume_with_answers(app, config: dict, answers: list[dict]) -> dict:
    logger.info(
        f"resume_with_answers: thread="
        f"{config.get('configurable', {}).get('thread_id')}, "
        f"answers={len(answers)}"
    )
    await app.aupdate_state(
        config,
        {"user_answers": answers, "status": "user_input_merged"},
        as_node="human_input",
    )
    return await app.ainvoke(None, config=config)


# ── 4. Time travel: rewind ────────────────────────────────────────────────────

async def rewind_to_checkpoint(thread_id: str, checkpoint_id: str) -> dict:
    app = await get_agent_graph()
    config = {
        "configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}
    }
    return await app.ainvoke(None, config=config)


# ── 5. Time travel: fork ──────────────────────────────────────────────────────

async def fork_from_checkpoint(
    source_thread_id: str,
    checkpoint_id: str,
    new_thread_id: str,
    state_override: Optional[dict] = None,
) -> dict:
    app = await get_agent_graph()
    source_cfg = {
        "configurable": {
            "thread_id": source_thread_id,
            "checkpoint_id": checkpoint_id,
        }
    }
    fork_cfg = {"configurable": {"thread_id": new_thread_id}}

    snapshot = await app.aget_state(source_cfg)
    forked = dict(snapshot.values)
    if state_override:
        forked.update(state_override)

    await app.aupdate_state(fork_cfg, forked)
    return await app.ainvoke(None, config=fork_cfg)


# ── Utility: list checkpoints ─────────────────────────────────────────────────

async def list_checkpoints(thread_id: str) -> list[dict]:
    app = await get_agent_graph()
    config = {"configurable": {"thread_id": thread_id}}
    out: list[dict] = []
    async for snap in app.aget_state_history(config):
        out.append({
            "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
            "next": snap.next,
            "status": snap.values.get("status"),
            "iteration_count": snap.values.get("iteration_count"),
            "papers_found": len(snap.values.get("papers") or []),
            "gaps_found": len(snap.values.get("gaps") or []),
        })
    return out
