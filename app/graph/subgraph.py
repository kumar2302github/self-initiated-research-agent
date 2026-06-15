# app/graph/subgraph.py

"""
Expose the compiled research agent as a single subgraph node
for the orchestrator graph.
"""

import logging
from typing import Any

from app.graph.builder import get_agent_graph
from app.schemas.models import ResearchBrief

logger = logging.getLogger(__name__)


async def invoke_research_subgraph(state: dict[str, Any]) -> dict[str, Any]:
    """Run the full research agent and return only the ResearchBrief."""
    goal = state.get("goal", "")
    if not goal:
        return {"research_brief": None, "status": "error", "last_error": "no goal"}

    app = await get_agent_graph()
    config = {"configurable": {"thread_id": f"subgraph-{abs(hash(goal))}"}}

    try:
        final_state = await app.ainvoke({"goal": goal}, config=config)
        brief: ResearchBrief | None = final_state.get("research_brief")
        return {"research_brief": brief, "status": "completed"}
    except Exception as e:
        logger.error(f"invoke_research_subgraph: {e}")
        return {"research_brief": None, "status": "error", "last_error": str(e)}
