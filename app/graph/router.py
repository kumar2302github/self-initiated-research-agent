# app/graph/router.py

"""
Conditional routing for the research agent graph.

The router is called after gap_analysis_node and turns state signals into the
next node name.
"""

import logging
from typing import Literal

from app.graph.state import StateDict

logger = logging.getLogger(__name__)

RoutingDecision = Literal[
    "paper_collection",
    "clarification",
    "human_input",
    "synthesis",
]


def should_continue(state: StateDict) -> RoutingDecision:
    """
    Route by priority:
    1. HITL resume path
    2. Hard stop
    3. Error or invalid state
    4. No papers
    5. Empty corpus
    6. Gaps resolved
    7. Loop detection
    8. Continue research
    """
    if state.get("user_answers") or state["status"] == "awaiting_user_input":
        logger.info("should_continue: HITL resume -> human_input")
        return "human_input"

    max_iterations = state.get("max_iterations", 5)
    if state["iteration_count"] >= max_iterations:
        logger.info("should_continue: max_iterations (%s) reached", max_iterations)
        return "synthesis"

    if state["status"] == "error" or not state.get("strategy"):
        logger.warning(
            "should_continue: error or missing strategy -> synthesis | last_error=%s",
            state.get("last_error"),
        )
        return "synthesis"

    if state["status"] == "no_results":
        logger.info("should_continue: no papers found -> clarification")
        return "clarification"

    if state["status"] in ("no_papers_to_analyze", "no_papers_to_rank"):
        logger.info("should_continue: empty corpus (%s) -> synthesis", state["status"])
        return "synthesis"

    if state["status"] == "gaps_resolved":
        logger.info("should_continue: gaps resolved -> synthesis")
        return "synthesis"

    failed = set(state.get("failed_searches", []))
    tried = set(state.get("search_queries_tried", []))
    if failed and failed == tried:
        logger.warning("should_continue: all tried queries have failed -> clarification")
        return "clarification"

    logger.info("should_continue: continuing research loop -> paper_collection")
    return "paper_collection"
