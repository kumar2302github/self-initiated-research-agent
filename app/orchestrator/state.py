# app/orchestrator/state.py

"""
State schema for the orchestrator graph.
Minimal — the orchestrator never sees the research agent's internals.
"""

from typing import Optional
from typing_extensions import TypedDict

from app.schemas.models import ResearchBrief


class OrchestratorState(TypedDict, total=False):
    """Orchestrator-level state. Subgraphs have their own internal state."""
    goal: str
    task_type: Optional[str]                   # "research" | "writing"
    research_brief: Optional[ResearchBrief]
    final_output: Optional[str]
    status: Optional[str]
    last_error: Optional[str]
