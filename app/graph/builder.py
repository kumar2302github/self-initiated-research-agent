# app/graph/builder.py

"""
Build and compile the LangGraph StateGraph.

AsyncSqliteSaver must be constructed via from_conn_string() inside the
running event loop. We lazy-build the compiled graph on first await and
keep the saver's async context manager alive for the process lifetime.
"""

import asyncio
import logging

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graph.nodes import (
    clarification_node,
    context_budgeting_node,
    gap_analysis_node,
    human_input_node,
    paper_collection_node,
    planning_node,
    ranking_node,
    synthesis_node,
)
from app.graph.router import should_continue
from app.graph.state import StateDict

logger = logging.getLogger(__name__)


def _assemble() -> StateGraph:
    """Pure graph topology — no checkpointer attached yet."""
    graph = StateGraph(StateDict)

    graph.add_node("planning", planning_node)
    graph.add_node("paper_collection", paper_collection_node)
    graph.add_node("ranking", ranking_node)
    graph.add_node("context_budgeting", context_budgeting_node)
    graph.add_node("gap_analysis", gap_analysis_node)
    graph.add_node("clarification", clarification_node)
    graph.add_node("human_input", human_input_node)
    graph.add_node("synthesis", synthesis_node)

    graph.add_edge(START, "planning")
    graph.add_edge("planning", "paper_collection")
    graph.add_edge("paper_collection", "ranking")
    graph.add_edge("ranking", "context_budgeting")
    graph.add_edge("context_budgeting", "gap_analysis")
    graph.add_edge("human_input", "clarification")
    graph.add_edge("clarification", "synthesis")
    graph.add_edge("synthesis", END)

    graph.add_conditional_edges(
        "gap_analysis",
        should_continue,
        {
            "paper_collection": "paper_collection",
            "clarification": "clarification",
            "human_input": "human_input",
            "synthesis": "synthesis",
        },
    )
    return graph


# ── Lazy singleton ────────────────────────────────────────────────────────────

_compiled_graph = None
_lock = asyncio.Lock()


async def get_agent_graph():
    """Lazily compile the graph inside the running event loop."""
    global _compiled_graph

    if _compiled_graph is not None:
        return _compiled_graph

    async with _lock:
        if _compiled_graph is not None:
            return _compiled_graph

        # Dev checkpointer — fully async, no driver issues.
        # Swap to AsyncSqliteSaver (pinned versions) before deployment
        # when cross-restart persistence is required.
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()

        _compiled_graph = _assemble().compile(
            checkpointer=checkpointer,
            interrupt_after=["gap_analysis"],
        )
        logger.info(
            "get_agent_graph: compiled with MemorySaver (dev) "
            "and interrupt_after=['gap_analysis']"
        )
        return _compiled_graph


async def shutdown_agent_graph() -> None:
    """No-op for MemorySaver; kept for API symmetry."""
    global _compiled_graph
    _compiled_graph = None


