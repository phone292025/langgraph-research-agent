"""Scripted demo for the video: a multi-step query, follow-ups, a restart and a tool outage.

    python demo.py            # uses a local Ollama model if one is running, otherwise offline heuristic

What it shows, in order:
1. A multi-step research question (planner -> several tools -> evaluator -> responder).
2. A follow-up that only makes sense with the previous turn ("it").
3. A simulated restart: a brand-new agent object reloads the thread from SQLite.
4. A web_search outage, handled by falling back to another tool.
5. A recap answered from memory without calling any tool.
"""

from __future__ import annotations

import sys
import uuid

from research_agent.cli import print_answer, print_event, show_sources
from research_agent.config import load_settings
from research_agent.graph import ResearchAgent


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def ask(agent: ResearchAgent, thread: str, question: str) -> None:
    print(f"\nyou> {question}")
    print_answer(agent.ask(thread, question, print_event))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    thread = f"demo-{uuid.uuid4().hex[:6]}"
    settings = load_settings()

    banner(f"1. Multi-step research question  (thread '{thread}')")
    with ResearchAgent(settings) as agent:
        ask(agent, thread, "What is LangGraph and how does it keep state between steps?")

        banner("2. Follow-up that depends on the previous turn")
        ask(agent, thread, "How does it compare to a plain ReAct loop?")

    banner("3. Restart: a new agent object loads the same thread from SQLite")
    with ResearchAgent(settings.with_overrides(fail_tools=frozenset({"web_search"}))) as outage:
        restored = outage.state(thread)
        print(f"restored {len(restored['messages'])} messages and {len(restored['sources'])} sources; topic = '{restored['topic']}'")

        banner("4. Local search" if settings.offline else "4. Simulated web_search outage with fallback")
        ask(outage, thread, "What are its main limitations?")

        banner("5. Source list from memory (no tool calls)")
        ask(outage, thread, "Which sources have you used so far?")

        banner("All sources in this thread")
        show_sources(outage.state(thread))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
