"""Builds the LangGraph StateGraph and wraps it in a small ``ResearchAgent`` API."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Callable, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import Settings, load_settings
from .nodes import build_nodes, route_after_evaluator, route_after_planner
from .reasoners import HeuristicReasoner, OllamaReasoner, Reasoner
from .state import ResearchState, new_turn_input
from .tools import ToolRegistry


def build_graph(reasoner: Reasoner, registry: ToolRegistry, settings: Settings, checkpointer=None):
    nodes = build_nodes(reasoner, registry, settings)

    g = StateGraph(ResearchState)
    g.add_node("planner", nodes.planner)
    g.add_node("researcher", nodes.researcher)
    g.add_node("evaluator", nodes.evaluator)
    g.add_node("responder", nodes.responder)

    g.add_edge(START, "planner")
    # Conditional edge 1: research, or answer straight from conversation memory.
    g.add_conditional_edges("planner", route_after_planner, {"researcher": "researcher", "responder": "responder"})
    g.add_edge("researcher", "evaluator")
    # Conditional edge 2: loop back for another research round, or write the answer.
    g.add_conditional_edges("evaluator", route_after_evaluator, {"planner": "planner", "responder": "responder"})
    g.add_edge("responder", END)

    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path: str) -> SqliteSaver:
    """A SQLite checkpointer, so conversation state survives restarts."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def make_reasoner(settings: Settings) -> tuple[Reasoner, str]:
    """Pick the reasoner for these settings. Returns it with a one-line description of why."""
    if settings.llm_mode in {"auto", "ollama"}:
        ok, reason = OllamaReasoner.available(settings.ollama_model, settings.ollama_url)
        if ok:
            return OllamaReasoner(settings.ollama_model, settings.ollama_url), f"local Ollama ({settings.ollama_model})"
        if settings.llm_mode == "ollama":
            return HeuristicReasoner(), f"offline heuristic, because {reason}"
        return HeuristicReasoner(), f"offline heuristic ({reason})"
    return HeuristicReasoner(), "offline heuristic"


class ResearchAgent:
    """Owns the compiled graph and the checkpointer. One instance serves many threads."""

    def __init__(self, settings: Settings | None = None, reasoner: Reasoner | None = None, checkpointer=None):
        self.settings = settings or load_settings()
        self.registry = ToolRegistry(self.settings)
        if reasoner is None:
            reasoner, self.reasoner_label = make_reasoner(self.settings)
        else:
            self.reasoner_label = reasoner.name
        self.reasoner = reasoner
        if self.settings.verify == "auto":
            # The model check costs a model call per sentence. Worth it when a model wrote the
            # answer; the heuristic only copies source sentences, so the free check is enough.
            resolved = "model" if isinstance(reasoner, OllamaReasoner) else "lexical"
            self.settings = self.settings.with_overrides(verify=resolved)
        self.checkpointer = checkpointer or open_checkpointer(self.settings.db_path)
        self.graph = build_graph(self.reasoner, self.registry, self.settings, self.checkpointer)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    def stream(self, thread_id: str, question: str) -> Iterator[tuple[str, dict]]:
        """Run one turn and yield ``(node_name, state_update)`` as each node finishes."""
        for chunk in self.graph.stream(new_turn_input(question), self._config(thread_id), stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}

    def ask(self, thread_id: str, question: str, on_event: Callable[[str, dict], None] | None = None) -> ResearchState:
        for node, update in self.stream(thread_id, question):
            if on_event:
                on_event(node, update)
        return self.state(thread_id)

    def state(self, thread_id: str) -> ResearchState:
        return self.graph.get_state(self._config(thread_id)).values or {}

    def threads(self) -> list[str]:
        seen: dict[str, None] = {}
        for cp in self.checkpointer.list(None):
            seen.setdefault(cp.config["configurable"]["thread_id"], None)
        return list(seen)
