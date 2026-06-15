# app/orchestrator/graph.py

"""
Orchestrator graph — routes between the research subgraph and a writing
placeholder. The research agent is a single node from here.
"""

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.subgraph import invoke_research_subgraph
from app.orchestrator.state import OrchestratorState

logger = logging.getLogger(__name__)


# ── Nodes ─────────────────────────────────────────────────────────────────────

async def routing_node(state: OrchestratorState) -> dict[str, Any]:
    goal = (state.get("goal") or "").lower()

    if any(k in goal for k in ("research", "papers", "study", "survey", "find")):
        task_type = "research"
    elif any(k in goal for k in ("write", "draft", "summarize", "report")):
        task_type = "writing"
    else:
        task_type = "research"

    logger.info(f"routing_node: task_type={task_type}")
    return {"task_type": task_type, "status": "routing"}


async def writing_subgraph_placeholder(state: OrchestratorState) -> dict[str, Any]:
    brief = state.get("research_brief")
    if not brief:
        return {"final_output": "No research brief available.", "status": "error"}

    lines = [f"Executive Summary: {brief.executive_summary}", "", "Key Findings:"]
    lines += [f"- {f}" for f in brief.key_findings]
    if brief.remaining_gaps:
        lines += ["", "Remaining Gaps:"]
        lines += [f"- {g}" for g in brief.remaining_gaps]
    if brief.next_steps:
        lines += ["", "Next Steps:"]
        lines += [f"- {s}" for s in brief.next_steps]

    return {"final_output": "\n".join(lines), "status": "completed"}


# ── Routers ───────────────────────────────────────────────────────────────────

def should_research_or_write(state: OrchestratorState) -> str:
    if state.get("task_type") == "writing" and state.get("research_brief"):
        return "writing"
    return "research"


def after_research(state: OrchestratorState) -> str:
    if state.get("status") == "error":
        return "end"
    return "writing"


# ── Build ─────────────────────────────────────────────────────────────────────

def build_orchestrator():
    graph = StateGraph(OrchestratorState)

    graph.add_node("routing", routing_node)
    graph.add_node("research", invoke_research_subgraph)
    graph.add_node("writing", writing_subgraph_placeholder)

    graph.add_edge(START, "routing")
    graph.add_conditional_edges(
        "routing",
        should_research_or_write,
        {"research": "research", "writing": "writing"},
    )
    graph.add_conditional_edges(
        "research",
        after_research,
        {"writing": "writing", "end": END},
    )
    graph.add_edge("writing", END)

    return graph.compile()


# Singleton
orchestrator_app = build_orchestrator()
