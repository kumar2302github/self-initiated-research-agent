# app/graph/state.py

"""
LangGraph state definition (TypedDict + reducers).

This is the SHAPE LangGraph sees. Pydantic models in schemas/models.py
are the data shapes; this file defines how state merges across nodes.
"""

from typing import Annotated, List, Optional, Any, Dict
from typing_extensions import TypedDict
import operator

from app.schemas.models import (
    RankedPaper,
    KnowledgeGap,
    ResearchStrategy,
    ClarifyingQuestion,
    ResearchBrief,
)


# ── REDUCERS ──────────────────────────────────────────────────────────────────

def merge_papers(
    existing: List[RankedPaper], new: List[RankedPaper]
) -> List[RankedPaper]:
    """Accumulate papers across iterations, deduplicating by arxiv_id."""
    if not existing:
        return list(new or [])
    if not new:
        return list(existing)
    seen = {p.arxiv_id for p in existing}
    return list(existing) + [p for p in new if p.arxiv_id not in seen]


def replace_gaps(
    existing: List[KnowledgeGap], new: List[KnowledgeGap]
) -> List[KnowledgeGap]:
    """
    Gaps are recomputed every iteration — REPLACE, do not append.
    If a node returns no gaps (empty list / None), keep existing.
    """
    if new is None or new == []:
        return existing or []
    return list(new)


# ── STATE ─────────────────────────────────────────────────────────────────────

class StateDict(TypedDict, total=False):
    """LangGraph state. total=False so nodes can return partial updates."""

    # Goal & context
    goal: str
    user_preferences: Dict[str, Any]

    # Planning
    strategy: Optional[ResearchStrategy]

    # Papers — dedup-append across iterations
    papers: Annotated[List[RankedPaper], merge_papers]
    ranked_papers: Optional[List[RankedPaper]]

    # Gaps — replace each iteration
    gaps: Annotated[List[KnowledgeGap], replace_gaps]

    # Memory
    conversation_history: Annotated[List[Dict[str, Any]], operator.add]
    summarized_history: Optional[str]

    # Iteration + control
    iteration_count: int
    max_iterations: int
    status: str
    last_error: Optional[str]

    # Search history (loop detection)
    search_queries_tried: Annotated[List[str], operator.add]
    failed_searches: Annotated[List[str], operator.add]

    # HITL
    clarifying_questions: Optional[List[ClarifyingQuestion]]
    user_answers: Optional[List[Dict[str, Any]]]

    # Output
    research_brief: Optional[ResearchBrief]
