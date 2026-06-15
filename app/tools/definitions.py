# app/tools/definitions.py

"""
Tool definitions for the Self-Initiated Research Agent.

Four tools:
1. arxiv_search_tool       — search ArXiv for papers
2. semantic_scholar_tool   — fetch citation metrics
3. paper_ranker_tool       — composite rank papers
4. gap_analyzer_tool       — identify knowledge gaps via LLM

Each tool:
- Has Pydantic-typed args (no raw dicts)
- Returns structured data, never raises (returns empty/default on error)
- Is async where it does I/O
"""

import asyncio
import aiohttp
import logging
#import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import List, Optional

from langchain_core.tools import tool

from app.config import settings
from app.schemas.models import (
    PaperMetadata,
    CitationData,
    RankedPaper,
    KnowledgeGap,
    KnowledgeGapList,
    RankingWeights,
)
from app.services.llm import llm
from app.services.structured import structured_invoke

logger = logging.getLogger(__name__)


# ============================================================================
# TOOL 1: ARXIV_SEARCH_TOOL
# ============================================================================

@tool
async def arxiv_search_tool(
    query: str,
    max_results: int = 20,
    date_range_start: Optional[str] = None,
    date_range_end: Optional[str] = None,
) -> List[PaperMetadata]:
    """
    Search ArXiv for academic papers by keyword using the official arxiv SDK.

    Use to DISCOVER new papers by topic. Do not use for citation counts.
    Returns up to max_results papers ordered by relevance.
    On error or empty results, returns an empty list (never raises).
    Date filtering (YYYY-MM-DD) is applied client-side on published date.
    """
    import arxiv

    def _search_sync() -> List[PaperMetadata]:
        # Shared client with built-in 3s page delay + 3 retries — respects
        # ArXiv rate limits so we don't get 429'd.
        client = arxiv.Client(
            page_size=min(max_results, 50),
            delay_seconds=3.0,
            num_retries=3,
        )
        search = arxiv.Search(
            query=query,
            max_results=min(max_results, 50),
            sort_by=arxiv.SortCriterion.Relevance,
        )

        # Optional client-side date filtering
        start_dt = None
        end_dt = None
        try:
            if date_range_start:
                start_dt = datetime.fromisoformat(date_range_start).replace(
                    tzinfo=timezone.utc
                )
            if date_range_end:
                end_dt = datetime.fromisoformat(date_range_end).replace(
                    tzinfo=timezone.utc
                )
        except Exception:
            start_dt = end_dt = None

        papers: List[PaperMetadata] = []
        for r in client.results(search):
            published = r.published  # tz-aware datetime
            if start_dt and published < start_dt:
                continue
            if end_dt and published > end_dt:
                continue

            arxiv_id = r.get_short_id()
            papers.append(
                PaperMetadata(
                    arxiv_id=arxiv_id,
                    title=(r.title or "").strip(),
                    abstract=(r.summary or "").strip(),
                    authors=[a.name for a in r.authors],
                    published_date=published.isoformat(),
                    pdf_url=r.pdf_url or f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    url=r.entry_id or f"https://arxiv.org/abs/{arxiv_id}",
                    categories=list(r.categories or []),
                    source="arxiv",
                )
            )
        return papers

    try:
        # arxiv SDK is sync + blocking — run off the event loop
        papers = await asyncio.to_thread(_search_sync)
        logger.info(f"arxiv_search_tool: found {len(papers)} papers for '{query}'")
        return papers
    except Exception as e:
        logger.error(f"arxiv_search_tool: error for '{query}': {e}")
        return []

# ===========================================================================
# TOOL 1.2: Semantic scholar seah tool
#===========================================================================

@tool
async def semantic_scholar_search_tool(
    query: str,
    max_results: int = 15,
) -> List[PaperMetadata]:
    """
    Search Semantic Scholar for papers by keyword. Fallback when ArXiv is
    rate-limited or returns nothing. Returns PaperMetadata; never raises.
    """
    try:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": min(max_results, 50),
            "fields": "title,abstract,authors,year,externalIds,url,publicationDate",
        }

        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=False)
        ) as session:
            async with session.get(
                url, params=params, timeout=aiohttp.ClientTimeout(total=20)
            ) as response:
                if response.status != 200:
                    logger.warning(
                        f"semantic_scholar_search_tool: HTTP {response.status} "
                        f"for '{query}'"
                    )
                    return []
                data = await response.json()

        papers: List[PaperMetadata] = []
        for item in data.get("data", []) or []:
            ext = item.get("externalIds") or {}
            arxiv_id = ext.get("ArXiv") or item.get("paperId", "")
            pub_date = item.get("publicationDate") or (
                f"{item.get('year')}-01-01" if item.get("year") else ""
            )
            papers.append(
                PaperMetadata(
                    arxiv_id=arxiv_id,
                    title=(item.get("title") or "").strip(),
                    abstract=(item.get("abstract") or "").strip(),
                    authors=[a.get("name", "") for a in item.get("authors") or []],
                    published_date=pub_date,
                    pdf_url=item.get("url") or "",
                    url=item.get("url") or "",
                    source="semantic_scholar",
                )
            )

        logger.info(
            f"semantic_scholar_search_tool: found {len(papers)} papers for '{query}'"
        )
        return papers

    except Exception as e:
        logger.error(f"semantic_scholar_search_tool: error for '{query}': {e}")
        return []


# ============================================================================
# TOOL 2: SEMANTIC_SCHOLAR_TOOL
# ============================================================================

@tool
async def semantic_scholar_tool(arxiv_id: str) -> CitationData:
    """
    Fetch citation metrics for a paper from Semantic Scholar.

    Returns CitationData with zeros if the paper is not found or API fails.
    Never raises.
    """
    try:
        url = f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{arxiv_id}"
        params = {"fields": "citationCount,influentialCitationCount"}

        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=False)
        ) as session:
            async with session.get(
                url,
                params=params,
                timeout=aiohttp.ClientTimeout(total=8),
            ) as response:
                if response.status != 200:
                    logger.info(
                        f"semantic_scholar_tool: HTTP {response.status} for {arxiv_id}"
                    )
                    return CitationData()
                data = await response.json()

        return CitationData(
            citation_count=int(data.get("citationCount") or 0),
            influential_citation_count=int(data.get("influentialCitationCount") or 0),
            h_index=0,  # not exposed by this endpoint
        )

    except asyncio.TimeoutError:
        logger.warning(f"semantic_scholar_tool: timeout for {arxiv_id}")
        return CitationData()
    except Exception as e:
        logger.error(f"semantic_scholar_tool: error for {arxiv_id}: {e}")
        return CitationData()


# ============================================================================
# TOOL 3: PAPER_RANKER_TOOL  (sync — pure computation)
# ============================================================================

@tool
def paper_ranker_tool(
    papers: List[RankedPaper],
    weights: Optional[RankingWeights] = None,
) -> List[RankedPaper]:
    """
    Rank papers by composite weighted score (citation + relevance + recency).
    Returns the same papers sorted by composite_rank_score descending.
    Never raises.
    """
    try:
        if not papers:
            return []

        if weights is None:
            weights = RankingWeights()

        max_citations = max((p.citation_count for p in papers), default=1) or 1
        now = datetime.now(timezone.utc)

        for paper in papers:
            # Recency
            try:
                published = datetime.fromisoformat(
                    paper.published_date.replace("Z", "+00:00")
                )
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
                days_old = (now - published).days
                recency = max(0.0, 1.0 - (days_old / 730.0))
            except Exception:
                recency = 0.0
            paper.recency_score = recency

            # Citations normalised
            citation_norm = min(1.0, paper.citation_count / max_citations)

            # Composite — scaled 0–3 to match existing semantics
            composite = (
                (citation_norm * weights.citation_weight)
                + ((paper.relevance_score or 0.5) * weights.relevance_weight)
                + (recency * weights.recency_weight)
            ) * 3.0
            paper.composite_rank_score = round(composite, 4)

        ranked = sorted(papers, key=lambda p: p.composite_rank_score, reverse=True)
        for i, p in enumerate(ranked, start=1):
            p.rank_position = i

        logger.info(f"paper_ranker_tool: ranked {len(ranked)} papers")
        return ranked

    except Exception as e:
        logger.error(f"paper_ranker_tool: error: {e}")
        return papers


# ============================================================================
# TOOL 4: GAP_ANALYZER_TOOL
# ============================================================================

@tool
async def gap_analyzer_tool(
    papers: List[RankedPaper],
    goal: str,
    conversation_history: Optional[List[dict]] = None,
) -> List[KnowledgeGap]:
    """
    Identify 3–5 knowledge gaps from the collected papers given the goal.
    Returns a list of typed KnowledgeGap objects. Never raises.
    """
    try:
        if not papers:
            return []

        papers_text = "\n".join(
            f"{i+1}. {p.title}\n   Authors: {', '.join(p.authors[:3])}\n"
            f"   Abstract: {(p.abstract or '')[:300]}..."
            for i, p in enumerate(papers[: settings.max_papers_per_iteration])
        )

        history_text = ""
        if conversation_history:
            history_text = "Prior conversation context:\n" + "\n".join(
                f"  {m.get('role', 'unknown')}: {(m.get('content') or '')[:200]}"
                for m in conversation_history[-5:]
            )

        prompt = f"""You are a research gap analyzer. Identify what is MISSING
from the collected papers relative to the research goal.

Research Goal: {goal}

Collected Papers ({len(papers)} total):
{papers_text}

{history_text}

Identify 3–5 specific knowledge gaps. For each gap return:
- gap_id   (e.g. "gap_1", "gap_2", ...)
- description (1–2 sentences describing what is missing)
- priority (1=highest, 5=lowest)
- resolved (always false at this stage)

Return them as the `gaps` field of a JSON object.
"""

        result: KnowledgeGapList = await structured_invoke(prompt, KnowledgeGapList)

        gaps = result.gaps if isinstance(result, KnowledgeGapList) else []
        logger.info(f"gap_analyzer_tool: identified {len(gaps)} gaps")
        return gaps

    except Exception as e:
        logger.error(f"gap_analyzer_tool: error: {e}")
        return []


# ============================================================================
# EXPORT
# ============================================================================

ALL_TOOLS = [
    arxiv_search_tool,
    semantic_scholar_search_tool,
    semantic_scholar_tool,
    paper_ranker_tool,
    gap_analyzer_tool,
]
