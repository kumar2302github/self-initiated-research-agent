# eval/harness.py

"""
Evaluation harness for the Self-Initiated Research Agent.
"""

import argparse
import asyncio
from dataclasses import dataclass, field

from app.schemas.models import AgentState
from eval.evaluators import (
    efficiency_evaluator,
    question_quality_evaluator,
    research_quality_evaluator,
)


@dataclass
class EvalReport:
    goal: str
    research_quality_score: float = 0.0
    research_quality_breakdown: dict = field(default_factory=dict)
    question_quality_score: float = 0.0
    question_quality_breakdown: dict = field(default_factory=dict)
    efficiency_score: float = 0.0
    iterations_taken: int = 0
    repeated_failures: list = field(default_factory=list)
    loop_detected: bool = False
    overall_score: float = 0.0


async def _zero_result() -> dict:
    return {"score": 0.0, "raw_score": 0, "breakdown": {}}


async def run_eval(state: AgentState, goal: str) -> EvalReport:
    report = EvalReport(goal=goal)

    # Layer 2 — pure heuristic
    eff = efficiency_evaluator(
        iteration_count=state.iteration_count,
        search_queries_tried=state.search_queries_tried,
        failed_searches=state.failed_searches,
    )
    report.efficiency_score = eff["score"]
    report.iterations_taken = eff["iterations"]
    report.repeated_failures = eff["repeated_failures"]
    report.loop_detected = eff["penalty_applied"]

    # Layer 1 — LLM-as-judge (concurrent)
    rq_task = (
        research_quality_evaluator(brief=state.research_brief, goal=goal)
        if state.research_brief
        else _zero_result()
    )
    qq_task = (
        question_quality_evaluator(
            questions=state.clarifying_questions, gaps=state.gaps
        )
        if state.clarifying_questions and state.gaps
        else _zero_result()
    )

    rq, qq = await asyncio.gather(rq_task, qq_task)

    report.research_quality_score = rq["score"]
    report.research_quality_breakdown = rq.get("breakdown", {})
    report.question_quality_score = qq["score"]
    report.question_quality_breakdown = qq.get("breakdown", {})

    report.overall_score = round(
        report.research_quality_score * 0.50
        + report.efficiency_score * 0.30
        + report.question_quality_score * 0.20,
        3,
    )
    return report


def print_report(report: EvalReport) -> None:
    bar = "─" * 52
    print(f"\n{bar}\n  EVAL REPORT\n  Goal: {report.goal[:48]}\n{bar}")
    print("  LAYER 1 — Output Quality")
    print(f"    Research Quality : {report.research_quality_score:.2f} / 1.0")
    for k, v in report.research_quality_breakdown.items():
        print(f"      {k:<22} {v} / 3")
    print(f"    Question Quality : {report.question_quality_score:.2f} / 1.0")
    for k, v in report.question_quality_breakdown.items():
        print(f"      {k:<22} {v} / 3")
    print("\n  LAYER 2 — Trajectory Efficiency")
    print(f"    Efficiency Score : {report.efficiency_score:.2f} / 1.0")
    print(f"    Iterations taken : {report.iterations_taken}")
    print(f"    Loop detected    : {'YES' if report.loop_detected else 'No'}")
    if report.repeated_failures:
        print(f"    Repeated queries : {report.repeated_failures}")
    print(bar)
    print(f"  OVERALL SCORE      {report.overall_score:.2f} / 1.0")
    print(f"{bar}\n")


async def _cli_main(goal: str) -> None:
    from app.schemas.models import (
        ClarifyingQuestion,
        KnowledgeGap,
        ResearchBrief,
    )

    mock = AgentState(
        goal=goal,
        iteration_count=3,
        search_queries_tried=["transformers drug discovery", "protein folding LLM"],
        failed_searches=["quantum biology 2024"],
        gaps=[
            KnowledgeGap(gap_id="gap_1", description="Limited multi-modal work", priority=1),
            KnowledgeGap(gap_id="gap_2", description="No LLM vs QSAR benchmark", priority=2),
        ],
        clarifying_questions=[
            ClarifyingQuestion(
                question="Small molecule or biologics?",
                gap_id="gap_1",
                question_type="constraint",
            ),
            ClarifyingQuestion(
                question="Which disease area to prioritize?",
                gap_id="gap_2",
                question_type="preference",
            ),
        ],
        research_brief=ResearchBrief(
            executive_summary="Transformers are increasingly used in drug discovery.",
            key_findings=[
                "BERT models beat LSTM on SMILES property prediction",
                "AlphaFold 2 changed structure-based design",
                "Multi-modal models show promise",
            ],
            remaining_gaps=[
                "No LLM vs QSAR benchmark",
                "Limited multi-modal drug-protein work",
            ],
            next_steps=["Search QSAR benchmarks", "Find post-2023 multi-modal"],
            iterations_taken=3,
            total_papers_found=14,
        ),
    )

    report = await run_eval(mock, goal)
    print_report(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", type=str, default="transformers in drug discovery")
    args = parser.parse_args()
    asyncio.run(_cli_main(args.goal))
