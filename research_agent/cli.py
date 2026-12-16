"""Command-line chat for the research agent.

    python main.py                       # interactive chat on thread "default"
    python main.py --thread demo         # resume (or start) the thread named "demo"
    python main.py --thread demo --ask "What is LangGraph?"   # one question, then exit

Inside the chat: /sources, /evidence [number], /history, /state, /threads, /thread <name>, /help, /quit
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import textwrap

from .citations import cited_ids
from .config import load_settings
from .evidence import turn_evidence
from .graph import ResearchAgent

DIM, BOLD, CYAN, YELLOW, RED, GREEN, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[31m", "\033[32m", "\033[0m"
if not sys.stdout.isatty() or "NO_COLOR" in os.environ:
    DIM = BOLD = CYAN = YELLOW = RED = GREEN = RESET = ""


def _short(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def print_event(node: str, update: dict) -> None:
    """Show what each node did, so the graph's path is visible during a demo."""
    tag = f"{CYAN}[{node}]{RESET}"
    if node == "planner":
        steps = update.get("plan", [])
        print(f"{tag} route={BOLD}{update.get('route')}{RESET}  topic='{update.get('topic', '')}'")
        count = f" Planned {len(steps)} tool calls." if steps else ""
        print(f"{DIM}         {_short(update.get('rationale', ''), 110)}{count}{RESET}")
        for s in steps:
            print(f"{DIM}         -> {s['tool']}('{_short(s['query'], 60)}'){RESET}")
    elif node == "researcher":
        log = update.get("tool_log", [])
        latest = max((c.get("round", 1) for c in log), default=1)
        for call in (c for c in log if c.get("round", 1) == latest):  # only this round's calls
            prefix = f"fallback for {call['fallback_for']}: " if call.get("fallback_for") else ""
            if call.get("ok"):
                print(f"{tag} {GREEN}ok{RESET}   {prefix}{call['tool']}('{_short(call['query'], 50)}') -> {call['results']} results {DIM}({call.get('seconds', 0):.1f}s){RESET}")
            else:
                print(f"{tag} {RED}fail{RESET} {prefix}{call['tool']}('{_short(call['query'], 50)}'): {_short(call.get('error', ''), 80)}")
        print(f"{DIM}         sources this turn: {len(update.get('turn_source_ids', []))}, gaps: {update.get('gaps', [])}{RESET}")
    elif node == "evaluator":
        decision = update.get("evaluation")
        color = YELLOW if decision == "replan" else GREEN
        gaps = update.get("gaps", [])
        missing = f"  gaps: {gaps}" if gaps else ""
        print(f"{tag} round {update.get('iteration')} -> {color}{decision}{RESET}{missing}")
    elif node == "responder":
        checks = update.get("citation_checks", [])
        if not checks:
            print(f"{tag} answer written")
            return
        counts = {a: sum(1 for c in checks if c["action"] == a) for a in ("added", "moved", "dropped", "removed", "deleted")}
        summary = ", ".join(f"{n} {a}" for a, n in counts.items() if n)
        print(f"{tag} answer written; citation check: {summary}")
        for c in checks:
            cited = c["cited"] + c.get("invented", [])
            print(f"{DIM}         {c['action']} {cited} -> {c['kept']}: {_short(c['claim'], 70)}{RESET}")


def print_answer(state: dict) -> None:
    print()
    print(state.get("answer", "(no answer)"))
    print()


_warned: set[str] = set()


def warn_retrieval(agent) -> None:
    """Say once if the embedding model failed and doc_search fell back to BM25."""
    warning = agent.registry.retrieval_warning
    if warning and warning not in _warned:
        _warned.add(warning)
        print(f"{YELLOW}warning: {warning}{RESET}")


def show_sources(state: dict) -> None:
    sources = state.get("sources", [])
    if not sources:
        print("No sources collected in this thread yet.")
    for s in sources:
        print(f"[{s['id']}] (turn {s['turn']}, {s['tool']}) {s['title']}\n     {s['url']}")


def show_evidence(state: dict, arg: str = "") -> None:
    """Show the passages behind the last answer, without starting another turn."""
    arg = arg.strip()
    if arg and (not arg.isascii() or not arg.isdigit() or len(arg) > 10 or int(arg) < 1):
        print("Usage: /evidence or /evidence 2")
        return
    if state.get("route") != "research":
        print("The last turn has no research passages. Use /sources for the thread's source list.")
        return
    cited = cited_ids(state.get("answer", ""))
    current = {s["id"]: s for s in turn_evidence(state)}
    visible = {s["id"]: s for s in state.get("sources", []) if s["id"] in cited}
    visible.update(current)
    selected = int(arg) if arg else None
    if selected is not None and selected not in visible:
        print(f"Source [{arg}] was neither retrieved nor cited on the last turn.")
        return
    if not visible:
        print("No passages found on the last turn.")
        return
    numbers = [selected] if selected is not None else sorted(visible)
    for number in numbers:
        source = visible[number]
        label = "cited" if number in cited else "retrieved, uncited"
        if number not in current:
            label += ", earlier turn"
        print(f"[{number}] {source['title']} ({label})\n    {source['url']}\n    {source['snippet']}")


def show_history(state: dict) -> None:
    msgs = state.get("messages", [])
    if not msgs:
        print("This thread has no messages yet.")
    for m in msgs:
        who = f"{BOLD}you{RESET}" if m["role"] == "user" else f"{BOLD}agent{RESET}"
        print(f"{who}: {textwrap.shorten(m['content'], 300)}")


def show_state(state: dict) -> None:
    keys = ["topic", "turn", "route", "iteration", "evaluation", "turn_source_ids", "gaps", "errors"]
    for k in keys:
        print(f"{k:16} {state.get(k)}")
    print(f"{'messages':16} {len(state.get('messages', []))}")
    print(f"{'sources':16} {len(state.get('sources', []))}")


HELP = """Commands:
  /sources        every source collected in this thread, with citation numbers
  /evidence [n]   passages retrieved or cited last turn, optionally just source n
  /history        the conversation stored for this thread
  /state          the raw graph state fields (topic, iteration, errors, ...)
  /threads        thread ids saved in the checkpoint database
  /thread <name>  switch to another thread (new or existing)
  /quit           exit (state is already saved after every node)"""


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="LangGraph research assistant")
    parser.add_argument("--thread", default="default", help="conversation id; reuse it to continue a conversation")
    parser.add_argument("--ask", help="ask one question and exit")
    parser.add_argument("--offline", action="store_true", default=None, help="disable web_search and wikipedia")
    parser.add_argument("--llm", choices=["auto", "ollama", "heuristic"], help="which reasoner to use")
    parser.add_argument("--quiet", action="store_true", help="hide the per-node trace")
    args = parser.parse_args(argv)
    for option in ("thread", "ask"):
        value = getattr(args, option)
        if value is not None and not value.strip():
            print(f"--{option} cannot be blank", file=sys.stderr)
            return 2

    try:
        settings = load_settings(offline=args.offline, llm_mode=args.llm)
    except ValueError as exc:
        print(f"settings error: {exc}", file=sys.stderr)
        return 2
    try:
        with ResearchAgent(settings) as agent:
            return _chat(agent, args)
    except (OSError, sqlite3.Error) as exc:
        print(f"Unable to run session: {exc}", file=sys.stderr)
        return 1


def _chat(agent: ResearchAgent, args: argparse.Namespace) -> int:
    thread = args.thread
    on_event = None if args.quiet else print_event

    print(f"{DIM}reasoner: {agent.reasoner_label} | tools: {', '.join(n for n in agent.registry.names if agent.registry.usable(n))} | docs: {agent.registry.docs_summary}{RESET}")
    print(f"{DIM}doc_search: {agent.registry.retrieval_note} | citation check: {agent.settings.verify}{RESET}")
    for err in agent.registry.load_errors:
        print(f"{YELLOW}warning: {err}{RESET}")

    if args.ask:
        print_answer(agent.ask(thread, args.ask, on_event))
        warn_retrieval(agent)
        return 0

    existing = agent.state(thread)
    turns = sum(1 for m in existing.get("messages", []) if m["role"] == "user")
    print(f"thread '{thread}'" + (f" resumed with {turns} earlier turns" if turns else " (new)") + ". Type /help for commands.")

    while True:
        try:
            question = input(f"\n{BOLD}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.startswith("/"):
            cmd, _, arg = question.partition(" ")
            state = agent.state(thread)
            if cmd in {"/quit", "/exit"}:
                return 0
            elif cmd == "/sources":
                show_sources(state)
            elif cmd == "/evidence":
                show_evidence(state, arg)
            elif cmd == "/history":
                show_history(state)
            elif cmd == "/state":
                show_state(state)
            elif cmd == "/threads":
                print(", ".join(agent.threads()) or "no saved threads")
            elif cmd == "/thread" and arg.strip():
                thread = arg.strip()
                print(f"switched to thread '{thread}'")
            else:
                print(HELP)
            continue
        try:
            print_answer(agent.ask(thread, question, on_event))
            warn_retrieval(agent)
        except Exception as exc:  # keep the chat alive even if a turn blows up
            print(f"{RED}This turn failed: {type(exc).__name__}: {exc}{RESET}")
            print("The conversation so far is still saved. Try again or rephrase.")


if __name__ == "__main__":
    raise SystemExit(main())
