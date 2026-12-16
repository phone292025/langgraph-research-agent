"""The graph state that LangGraph checkpoints after every node.

Two kinds of fields live here:

* Thread memory that grows across turns: ``messages``, ``sources``, ``topic``, ``subject``,
  and ``turn``, the number of questions asked so far, which the planner sets.
* Per-turn scratch fields that ``new_turn_input`` resets for every new question:
  ``question``, ``route``, ``rationale``, ``plan``, ``iteration``,
  ``turn_source_ids``, ``turn_passages``, ``gaps``, ``errors``, ``tool_log``, ``evaluation``,
  ``comparison``, ``semantic_source_id``, ``citation_checks``, ``answer``.

Only ``messages`` has a reducer (``operator.add``), so nodes append to it.
Every other field is overwritten by whatever a node returns.
"""

from __future__ import annotations

import operator
from typing import Annotated, NotRequired, TypedDict


class Message(TypedDict):
    role: str  # "user" or "assistant"
    content: str


class PlanStep(TypedDict):
    tool: str  # a name registered in ToolRegistry
    query: str


class Source(TypedDict):
    id: int  # stable citation number inside one thread: [1], [2], ...
    title: str
    url: str
    document_id: NotRequired[str]  # stable across changes to the displayed local path
    snippet: str
    tool: str
    query: str
    turn: int


class ToolCall(TypedDict, total=False):
    tool: str
    query: str
    ok: bool
    results: int
    error: str
    fallback_for: str  # set when this call replaced a failed tool
    round: int  # which research round of the turn made the call
    seconds: float  # how long the call took


class ResearchState(TypedDict, total=False):
    # Thread memory
    messages: Annotated[list[Message], operator.add]
    sources: list[Source]
    topic: str
    subject: str  # the name "it" stands for, which a model's descriptive topic can blur
    turn: int

    # Per-turn fields
    question: str
    route: str  # "research" or "answer"
    rationale: str
    plan: list[PlanStep]
    iteration: int
    comparison: list[str]  # subjects resolved once, before the planner changes the topic
    semantic_source_id: int | None  # best local embedding match for this question only
    turn_source_ids: list[int]
    turn_passages: dict[str, str]  # source id -> the passage this turn's searches returned
    gaps: list[str]
    errors: list[str]
    tool_log: list[ToolCall]
    evaluation: str  # "replan" or "respond"
    citation_checks: list[dict]  # citations the responder moved or removed, see grounding.py
    answer: str


def new_turn_input(question: str) -> ResearchState:
    """The input for one user turn. It appends the question and clears per-turn fields."""
    return {
        "messages": [{"role": "user", "content": question}],
        "question": question,
        "route": "",
        "rationale": "",
        "plan": [],
        "iteration": 0,
        "comparison": [],
        "semantic_source_id": None,
        "turn_source_ids": [],
        "turn_passages": {},
        "gaps": [],
        "errors": [],
        "tool_log": [],
        "evaluation": "",
        "citation_checks": [],
        "answer": "",
    }
