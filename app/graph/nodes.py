# app/graph/nodes.py

"""
Node functions for the research agent graph.

Contract:
- Each node is `async def name(state: StateDict) -> dict[str, Any]`
- Returns only the fields it updates (LangGraph reducers merge)
- Never raises — on error returns {"status": "error", "last_error": "..."}
- iteration_count is incremented ONLY by planning_node (start of each cycle)
"""

import asyncio
import json
import logging
import re
from typing import Any, List

import tiktoken

from app.config import settings
from app.graph.state import StateDict
from app.schemas.models import (
    CitationData,
    ClarifyingQuestion,
    ClarifyingQuestionList,
    KnowledgeGap,
    PaperMetadata,
    RankedPaper,
    ResearchBrief,
    ResearchStrategy,
)
from app.services.llm import llm
from app.services.structured import structured_invoke
from app.tools.definitions import (
    arxiv_search_tool,
    semantic_scholar_search_tool,
    gap_analyzer_tool,
    paper_ranker_tool,
    semantic_scholar_tool,
)

logger = logging.getLogger(__name__)

HISTORY_TOKEN_THRESHOLD = 2000


# ============================================================================
# NODE 1: PLANNING_NODE
# ============================================================================

async def planning_node(state: StateDict) -> dict[str, Any]:
    """Decompose the goal into a typed ResearchStrategy."""
    try:
        iteration = state.get("iteration_count", 0)
        logger.info(
            f"planning_node: iteration {iteration + 1} for goal '{state.get('goal')}'"
        )

        failed = state.get("failed_searches", []) or []
        failed_ctx = f"\nFailed searches (DO NOT retry): {failed}" if failed else ""

        history = state.get("conversation_history", []) or []
        user_msgs = [m.get("content", "") for m in history if m.get("role") == "user"]
        history_ctx = (
            f"\nUser clarifications so far: {user_msgs}" if user_msgs else ""
        )

        covered = sorted({(p.title or "")[:40] for p in state.get("papers", []) or []})
        covered_ctx = (
            f"\nTopics already covered (avoid duplicating): {covered[:10]}"
            if covered else ""
        )

        prompt = f"""You are a research strategist. Iteration {iteration + 1}.

Research Goal: {state.get('goal', '')}

User Preferences: {state.get('user_preferences', {}) or {}}
{failed_ctx}
{history_ctx}
{covered_ctx}

Create a strategy with NEW topics not already covered above:
1. Topics (3-5 specific topics to search for)
2. Date range (start/end for paper filtering, YYYY-MM-DD, optional)
3. Ranking criteria ("balanced" | "citations" | "recency" | "relevance")
4. Search depth ("broad" | "balanced" | "deep")
"""

        strategy: ResearchStrategy = await structured_invoke(prompt, ResearchStrategy)

        if not strategy.topics:
            raise ValueError("planning_node: strategy has no topics")

        logger.info(f"planning_node: topics={strategy.topics}")
        return {
            "strategy": strategy,
            "status": "strategy_created",
            "iteration_count": iteration + 1,
        }

    except Exception as e:
        logger.error(f"planning_node failed: {e}")
        return {"status": "error", "last_error": f"planning_node: {e}"}


# ============================================================================
# NODE 2: PAPER_COLLECTION_NODE
# ============================================================================

async def paper_collection_node(state: StateDict) -> dict[str, Any]:
    """Search ArXiv (fallback to Semantic Scholar) per topic, then fetch citations."""
    try:
        strategy: ResearchStrategy = state.get("strategy")
        if not strategy:
            return {"status": "no_results", "last_error": "no strategy"}

        logger.info(f"paper_collection_node: collecting for topics {strategy.topics}")

        topics_text = "\n".join(f"- {t}" for t in strategy.topics)
        query_prompt = f"""Given these research topics:
{topics_text}

Generate 3-5 specific, distinct ArXiv search queries (2-5 words each).
Return ONLY a JSON array of strings, e.g. ["query1", "query2"].
"""

        query_response = await asyncio.to_thread(llm.invoke, query_prompt)
        raw_text = getattr(query_response, "content", str(query_response))

        try:
            match = re.search(r"\[.*\]", raw_text, re.DOTALL)
            search_queries: List[str] = (
                json.loads(match.group()) if match else strategy.topics
            )
            if not isinstance(search_queries, list):
                search_queries = strategy.topics
        except Exception:
            search_queries = strategy.topics

        logger.info(f"paper_collection_node: queries={search_queries}")

        # Sequential searches with ArXiv → Semantic Scholar fallback
        search_queries = search_queries[:3]
        search_results: list = []
        for q in search_queries:
            try:
                res = await arxiv_search_tool.ainvoke({
                    "query": q,
                    "max_results": 15,
                    "date_range_start": strategy.date_range_start,
                    "date_range_end": strategy.date_range_end,
                })
                if not res:
                    logger.info(
                        f"paper_collection_node: ArXiv empty for '{q}', "
                        f"falling back to Semantic Scholar"
                    )
                    res = await semantic_scholar_search_tool.ainvoke({
                        "query": q,
                        "max_results": 15,
                    })
                search_results.append(res)
            except Exception as e:
                logger.warning(f"paper_collection_node: search '{q}' failed: {e}")
                search_results.append(e)

        all_papers: List[PaperMetadata] = []
        failed_queries: List[str] = []
        for q, res in zip(search_queries, search_results):
            if isinstance(res, Exception) or not res:
                failed_queries.append(q)
                continue
            all_papers.extend(res)

        if not all_papers:
            return {
                "status": "no_results",
                "last_error": f"no papers for queries: {search_queries}",
                "search_queries_tried": search_queries,
                "failed_searches": failed_queries,
            }

        # Deduplicate by arxiv_id
        seen: set[str] = set()
        deduped: List[PaperMetadata] = []
        for p in all_papers:
            if p.arxiv_id and p.arxiv_id not in seen:
                seen.add(p.arxiv_id)
                deduped.append(p)

        
        # Throttle citation lookups — Semantic Scholar free tier is strict.
        sem = asyncio.Semaphore(2)

        async def _cited(pid: str):
            async with sem:
                await asyncio.sleep(0.5)
                return await semantic_scholar_tool.ainvoke({"arxiv_id": pid})

        cit_results = await asyncio.gather(
            *[_cited(p.arxiv_id) for p in deduped], return_exceptions=True
        )

        ranked_papers: List[RankedPaper] = []
        for paper, cit in zip(deduped, cit_results):
            citation_data: CitationData = (
                cit if isinstance(cit, CitationData) else CitationData()
            )
            ranked_papers.append(
                RankedPaper(
                    arxiv_id=paper.arxiv_id,
                    title=paper.title,
                    authors=paper.authors,
                    abstract=paper.abstract,
                    published_date=paper.published_date,
                    url=paper.url or paper.pdf_url,
                    citation_count=citation_data.citation_count,
                    relevance_score=0.5,
                    recency_score=0.5,
                    composite_rank_score=0.0,
                    rank_position=1,
                )
            )

        return {
            "papers": ranked_papers,
            "search_queries_tried": list(search_queries),
            "failed_searches": failed_queries,
            "status": "papers_collected",
        }

    except Exception as e:
        logger.error(f"paper_collection_node failed: {e}")
        return {"status": "error", "last_error": f"paper_collection_node: {e}"}


# ============================================================================
# NODE 3: RANKING_NODE
# ============================================================================

async def ranking_node(state: StateDict) -> dict[str, Any]:
    """Compute composite scores and write to ranked_papers."""
    try:
        papers: List[RankedPaper] = state.get("papers") or []
        if not papers:
            return {"status": "no_papers_to_rank"}

        logger.info(f"ranking_node: ranking {len(papers)} papers")
        ranked = await asyncio.to_thread(
            paper_ranker_tool.invoke, {"papers": papers}
        )
        return {"ranked_papers": ranked, "status": "papers_ranked"}

    except Exception as e:
        logger.error(f"ranking_node failed: {e}")
        return {"status": "error", "last_error": f"ranking_node: {e}"}


# ============================================================================
# NODE 3.5: CONTEXT_BUDGETING_NODE
# ============================================================================

async def context_budgeting_node(state: StateDict) -> dict[str, Any]:
    """Prune state before gap_analysis sees it."""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        updates: dict[str, Any] = {}

        ranked = state.get("ranked_papers") or []
        if len(ranked) > 20:
            updates["ranked_papers"] = sorted(
                ranked, key=lambda p: p.composite_rank_score, reverse=True
            )[:20]
            logger.info(f"context_budgeting_node: papers {len(ranked)} → 20")

        history = state.get("conversation_history") or []
        history_text = " ".join(m.get("content", "") for m in history)
        history_tokens = len(enc.encode(history_text))

        if history_tokens > HISTORY_TOKEN_THRESHOLD and len(history) > 4:
            old, recent = history[:-4], history[-4:]
            old_text = "\n".join(
                f"{m.get('role','user')}: {m.get('content','')}" for m in old
            )
            summary_prompt = (
                "Summarize this research conversation history concisely (3-5 sentences).\n"
                "Preserve: user preferences, key clarifications, ruled-out topics.\n\n"
                f"History:\n{old_text}\n\nReturn ONLY the summary."
            )
            summary_resp = await asyncio.to_thread(llm.invoke, summary_prompt)
            summary_text = getattr(summary_resp, "content", str(summary_resp))

            existing = state.get("summarized_history") or ""
            updates["summarized_history"] = (
                f"{existing}\n\n[Archived turns]: {summary_text}".strip()
            )
            updates["conversation_history"] = recent
            logger.info(
                f"context_budgeting_node: history tokens {history_tokens} → "
                f"~{len(enc.encode(summary_text))}"
            )

        gaps = state.get("gaps") or []
        if len(gaps) > 5:
            unresolved = [g for g in gaps if not g.resolved]
            resolved = [g for g in gaps if g.resolved]
            updates["gaps"] = (unresolved + resolved)[:5]
            logger.info(f"context_budgeting_node: gaps {len(gaps)} → 5")

        updates["status"] = "context_budgeted"
        return updates

    except Exception as e:
        logger.error(f"context_budgeting_node failed: {e}")
        return {"status": "error", "last_error": f"context_budgeting_node: {e}"}


# ============================================================================
# NODE 4: GAP_ANALYSIS_NODE
# ============================================================================

async def gap_analysis_node(state: StateDict) -> dict[str, Any]:
    """Identify knowledge gaps. Graph PAUSES after this node."""
    try:
        papers_to_analyze = state.get("ranked_papers") or state.get("papers") or []
        if not papers_to_analyze:
            return {"gaps": [], "status": "no_papers_to_analyze"}

        logger.info(f"gap_analysis_node: analyzing {len(papers_to_analyze)} papers")

        gaps: List[KnowledgeGap] = await gap_analyzer_tool.ainvoke({
            "papers": papers_to_analyze[: settings.max_papers_per_iteration],
            "goal": state.get("goal", ""),
            "conversation_history": state.get("conversation_history", []),
        })

        logger.info(f"gap_analysis_node: identified {len(gaps)} gaps → will pause")
        return {"gaps": gaps, "status": "gaps_identified"}

    except Exception as e:
        logger.error(f"gap_analysis_node failed: {e}")
        return {"gaps": [], "status": "error", "last_error": f"gap_analysis_node: {e}"}


# ============================================================================
# NODE 5: CLARIFICATION_NODE
# ============================================================================

async def clarification_node(state: StateDict) -> dict[str, Any]:
    """Generate typed ClarifyingQuestion objects from identified gaps."""
    try:
        gaps: List[KnowledgeGap] = state.get("gaps") or []
        if not gaps:
            return {"status": "no_gaps_to_clarify"}

        logger.info(f"clarification_node: {len(gaps)} gaps → questions")

        gaps_text = "\n".join(
            f"- [gap_id={g.gap_id}] {g.description}" for g in gaps
        )

        prompt = f"""The user is researching: {state.get('goal', '')}

Identified knowledge gaps:
{gaps_text}

Generate 2-3 targeted clarifying questions. For each question include:
- question         : the question text
- gap_id           : which gap_id it addresses
- question_type    : "preference" | "constraint" | "clarification"
- required         : true if the agent cannot continue without an answer
"""

        result: ClarifyingQuestionList = await structured_invoke(
            prompt, ClarifyingQuestionList
        )
        questions = (
            result.questions if isinstance(result, ClarifyingQuestionList) else []
        )

        logger.info(f"clarification_node: generated {len(questions)} questions")

        return {
            "clarifying_questions": questions,
            "conversation_history": [
                {
                    "role": "agent",
                    "content": q.question,
                    "metadata": {
                        "gap_id": q.gap_id,
                        "question_type": q.question_type,
                        "required": q.required,
                    },
                }
                for q in questions
            ],
            "status": "awaiting_user_input",
        }

    except Exception as e:
        logger.error(f"clarification_node failed: {e}")
        return {"status": "error", "last_error": f"clarification_node: {e}"}


# ============================================================================
# NODE 5.5: HUMAN_INPUT_NODE
# ============================================================================

async def human_input_node(state: StateDict) -> dict[str, Any]:
    """Merge injected user_answers into conversation_history + preferences."""
    try:
        user_answers = state.get("user_answers") or []
        if not user_answers:
            return {"status": "no_user_input"}

        logger.info(f"human_input_node: merging {len(user_answers)} answers")

        new_entries: List[dict] = []
        pref_updates: dict = {}

        for a in user_answers:
            question = a.get("question", "")
            answer = a.get("answer", "")
            qtype = a.get("question_type", "clarification")

            new_entries.append({
                "role": "user",
                "content": answer,
                "metadata": {"in_response_to": question, "question_type": qtype},
            })

            if qtype in ("preference", "constraint"):
                pref_updates[question] = answer

        merged_prefs = {**(state.get("user_preferences") or {}), **pref_updates}

        return {
            "conversation_history": new_entries,
            "user_preferences": merged_prefs,
            "user_answers": [],
            "status": "user_input_merged",
        }

    except Exception as e:
        logger.error(f"human_input_node failed: {e}")
        return {"status": "error", "last_error": f"human_input_node: {e}"}


# ============================================================================
# NODE 6: SYNTHESIS_NODE
# ============================================================================

async def synthesis_node(state: StateDict) -> dict[str, Any]:
    """Generate the final ResearchBrief."""
    try:
        papers: List[RankedPaper] = (
            state.get("ranked_papers") or state.get("papers") or []
        )
        gaps: List[KnowledgeGap] = state.get("gaps") or []

        logger.info(f"synthesis_node: synthesizing from {len(papers)} papers")

        papers_text = "\n".join(
            f"{i+1}. {p.title}  (cit={p.citation_count}, score={p.composite_rank_score:.2f})"
            for i, p in enumerate(papers[:10])
        )
        gaps_text = "\n".join(f"- {g.description}" for g in gaps[:5])

        prompt = f"""You are a research synthesizer.

Goal: {state.get('goal', '')}

Top Papers ({len(papers)} collected):
{papers_text}

Knowledge Gaps Identified:
{gaps_text}

Produce a ResearchBrief containing:
- executive_summary  (2-3 sentences)
- key_findings       (3-5 bullet items)
- remaining_gaps     (what we still don't know)
- next_steps         (concrete follow-up searches)
"""

        brief: ResearchBrief = await structured_invoke(prompt, ResearchBrief)

        brief.iterations_taken = state.get("iteration_count", 0)
        brief.total_papers_found = len(papers)
        brief.top_papers = papers[:20]

        logger.info(
            f"synthesis_node: brief done — {len(brief.key_findings)} findings"
        )

        return {"research_brief": brief, "status": "complete"}

    except Exception as e:
        logger.error(f"synthesis_node failed: {e}")
        return {"status": "error", "last_error": f"synthesis_node: {e}"}
