import pytest

from app.schemas.models import AgentState
from eval.harness import run_eval


@pytest.mark.asyncio
async def test_run_eval_handles_empty_state_without_llm_calls():
    state = AgentState(
        goal="test goal",
        iteration_count=2,
        search_queries_tried=["query one"],
        failed_searches=[],
    )

    report = await run_eval(state, "test goal")

    assert report.research_quality_score == 0.0
    assert report.question_quality_score == 0.0
    assert report.efficiency_score == 1.0
    assert report.overall_score == 0.3
