from types import SimpleNamespace

from app.graph.hitl import (
    build_questions_from_gaps,
    get_pending_questions,
    inject_answers,
    normalize_user_answers,
)
from app.schemas.models import KnowledgeGap


def test_build_questions_from_gaps_returns_typed_payloads():
    gaps = [
        KnowledgeGap(gap_id="gap_1", description="Missing benchmark coverage", priority=1)
    ]

    questions = build_questions_from_gaps(gaps)

    assert len(questions) == 1
    assert questions[0].gap_id == "gap_1"
    assert questions[0].question_type == "preference"
    assert "Missing benchmark coverage" in questions[0].question


def test_normalize_user_answers_maps_ordered_strings_to_questions():
    gaps = [
        KnowledgeGap(gap_id="gap_1", description="Missing benchmark coverage", priority=1)
    ]
    questions = build_questions_from_gaps(gaps)

    answers = normalize_user_answers(["Focus on 2024 benchmarks"], questions)

    assert answers == [
        {
            "question": questions[0].question,
            "answer": "Focus on 2024 benchmarks",
            "question_type": "preference",
            "gap_id": "gap_1",
        }
    ]


def test_get_pending_questions_accepts_graph_and_config():
    class FakeGraph:
        def get_state(self, config):
            return SimpleNamespace(
                values={
                    "gaps": [
                        KnowledgeGap(
                            gap_id="gap_1",
                            description="Missing benchmark coverage",
                            priority=1,
                        )
                    ],
                    "papers": [],
                    "status": "awaiting_user_input",
                    "iteration_count": 1,
                }
            )

    payload = get_pending_questions(
        FakeGraph(),
        {"configurable": {"thread_id": "thread-test"}},
    )

    assert payload["status"] == "awaiting_user_input"
    assert payload["question_payloads"][0]["gap_id"] == "gap_1"


def test_inject_answers_patches_checkpoint_as_gap_analysis():
    class FakeGraph:
        def __init__(self):
            self.updated = None

        def get_state(self, config):
            return SimpleNamespace(
                values={
                    "clarifying_questions": build_questions_from_gaps(
                        [
                            KnowledgeGap(
                                gap_id="gap_1",
                                description="Missing benchmark coverage",
                                priority=1,
                            )
                        ]
                    ),
                    "gaps": [],
                    "papers": [],
                    "status": "awaiting_user_input",
                    "iteration_count": 1,
                }
            )

        def update_state(self, config, values, as_node=None):
            self.updated = (config, values, as_node)

    graph = FakeGraph()
    config = {"configurable": {"thread_id": "thread-test"}}

    normalized = inject_answers(graph, config, ["Focus on 2024 benchmarks"])

    assert normalized[0]["answer"] == "Focus on 2024 benchmarks"
    assert graph.updated[1]["user_answers"] == normalized
    assert graph.updated[2] == "gap_analysis"
