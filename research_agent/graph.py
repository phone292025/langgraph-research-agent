"""Builds the LangGraph StateGraph and wraps it in a small ``ResearchAgent`` API."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import Settings, load_settings
from .nodes import build_nodes, route_after_evaluator, route_after_planner
from .reasoners import HeuristicReasoner, OllamaReasoner, Reasoner
from .state import ResearchState, new_turn_input
from .tools import ToolRegistry


# How long a turn waits for another process to finish its turn on the same thread.
LOCK_TIMEOUT_SECONDS = 600


@contextmanager
def thread_lock(db_path: str, thread_id: str, timeout: float = LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Let one turn at a time run on a thread, across processes.

    Two turns that start from the same checkpoint each write a new one, and the later
    write hides the earlier turn's exchange. Two CLI windows on the default thread can
    do that. The lock is a file next to the database, locked with the OS file lock, so
    the OS releases it if the process dies.
    """
    folder = Path(f"{db_path}.locks")
    folder.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(thread_id.encode("utf-8")).hexdigest()[:16]
    with open(folder / f"{name}.lock", "a+b") as f:
        deadline = time.monotonic() + timeout
        while True:
            try:
                _lock_file(f)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"another session is still answering on thread '{thread_id}'") from None
                time.sleep(0.05)
        try:
            yield
        finally:
            _unlock_file(f)


if os.name == "nt":
    import msvcrt

    def _lock_file(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock_file(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_file(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def resolve_verify(settings: Settings, reasoner: Reasoner) -> Settings:
    """Turn RA_VERIFY=auto into the check that fits the reasoner."""
    if settings.verify != "auto":
        return settings
    # The model check costs a model call per sentence. Worth it when a model wrote the
    # answer; the heuristic only copies source sentences, so the free check is enough.
    return settings.with_overrides(verify="model" if isinstance(reasoner, OllamaReasoner) else "lexical")


def _database_file(checkpointer) -> str:
    """The file behind a SQLite checkpointer, so every agent on one database shares one lock."""
    conn = getattr(checkpointer, "conn", None)
    if conn is None:
        return ""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except Exception:
        return ""
    path = next((row[2] for row in rows if row[1] == "main"), "")
    return str(Path(path).resolve()) if path else ""


def build_graph(reasoner: Reasoner, registry: ToolRegistry, settings: Settings, checkpointer=None):
    nodes = build_nodes(reasoner, registry, resolve_verify(settings, reasoner))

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
        self.settings = resolve_verify(self.settings, reasoner)
        self._owns_checkpointer = checkpointer is None
        self.checkpointer = open_checkpointer(self.settings.db_path) if self._owns_checkpointer else checkpointer
        self._lock_path = _database_file(self.checkpointer) or self.settings.db_path
        self.graph = build_graph(self.reasoner, self.registry, self.settings, self.checkpointer)

    def __enter__(self) -> ResearchAgent:
        return self

    def __exit__(self, *_):
        if self._owns_checkpointer:
            self.checkpointer.conn.close()

    def _config(self, thread_id: str) -> dict:
        # Each research round runs three nodes (planner, researcher, evaluator), then the
        # responder runs once. A fixed limit crashed turns that were allowed more rounds.
        limit = 3 * self.settings.max_iterations + 5
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": limit}

    def _run(self, thread_id: str, question: str) -> Iterator[tuple[str, dict]]:
        for chunk in self.graph.stream(new_turn_input(question), self._config(thread_id), stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}

    def stream(self, thread_id: str, question: str) -> Iterator[tuple[str, dict]]:
        """Run one turn and yield ``(node_name, state_update)`` as each node finishes."""
        with thread_lock(self._lock_path, thread_id):
            yield from self._run(thread_id, question)

    def ask(self, thread_id: str, question: str, on_event: Callable[[str, dict], None] | None = None) -> ResearchState:
        """Run one turn and return the state it produced."""
        # The state is read before the lock is released, so it is this turn's, not a later one's.
        with thread_lock(self._lock_path, thread_id):
            for node, update in self._run(thread_id, question):
                if on_event:
                    on_event(node, update)
            return self.state(thread_id)

    def state(self, thread_id: str) -> ResearchState:
        return self.graph.get_state(self._config(thread_id)).values or {}

    def threads(self) -> list[str]:
        if isinstance(self.checkpointer, SqliteSaver):
            # Avoid decoding every snapshot of every conversation just to list IDs.
            with self.checkpointer.lock:
                self.checkpointer.setup()
                return [row[0] for row in self.checkpointer.conn.execute(
                    "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
                )]
        return list(dict.fromkeys(cp.config["configurable"]["thread_id"] for cp in self.checkpointer.list(None)))
