"""Graph nodes and the functions that pick conditional edges.

    START -> planner --research--> researcher -> evaluator --replan--> planner
             planner --answer----> responder
                                                 evaluator --respond--> responder -> END

Each node is a plain function ``state -> partial state update``. ``build_nodes`` closes
over the reasoner and the tool registry so the nodes stay easy to unit test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import Settings
from .reasoners import META_PATTERN, SMALL_TALK_PATTERN, AnswerContext, HeuristicReasoner, PlanContext, Reasoner
from .state import ResearchState, Source, ToolCall
from .tools import FALLBACKS, ToolRegistry

# Stop the evaluator from looping once a turn has at least this many sources.
ENOUGH_EVIDENCE = 3
# "Which sources have you used?" and similar: answered by listing, not by a model.
SOURCE_LIST_PATTERN = re.compile(r"\b(which|what|list|show)\b.*\bsources?\b", re.I)


def _source_label(source: Source) -> str:
    """One line for the Sources list. Book pages show only the title, which already names
    the book, page and chapter; the file name would repeat it."""
    if ".pdf#page=" in source["url"]:
        return source["title"]
    return f"{source['title']} - {source['url']}"


@dataclass
class Nodes:
    planner: callable
    researcher: callable
    evaluator: callable
    responder: callable


def _with_fallback(primary: Reasoner, backup: Reasoner, method: str, ctx):
    """Call primary.method(ctx). If it raises, use the heuristic and report why."""
    if primary is backup:
        return getattr(primary, method)(ctx), None
    try:
        return getattr(primary, method)(ctx), None
    except Exception as exc:  # API errors, refusals, malformed output
        detail = str(exc)
        detail = detail if len(detail) <= 160 else detail[:157] + "..."
        note = f"{primary.name} {method} step failed ({type(exc).__name__}: {detail}); used the offline heuristic instead"
        return getattr(backup, method)(ctx), note


def build_nodes(reasoner: Reasoner, registry: ToolRegistry, settings: Settings) -> Nodes:
    heuristic = reasoner if isinstance(reasoner, HeuristicReasoner) else HeuristicReasoner()

    # ------------------------------------------------------------------ planner
    def planner(state: ResearchState) -> ResearchState:
        history = state.get("messages", [])[:-1]  # everything before the current question
        errors = list(state.get("errors", []))
        failed_tools = sorted({c["tool"] for c in state.get("tool_log", []) if not c.get("ok")})
        ctx = PlanContext(
            question=state["question"],
            history=history,
            topic=state.get("topic", ""),
            known_sources=state.get("sources", []),
            iteration=state.get("iteration", 0),
            gaps=state.get("gaps", []),
            failed_tools=failed_tools,
            tool_descriptions=registry.describe(),
        )
        decision, note = _with_fallback(reasoner, heuristic, "plan", ctx)
        if note:
            errors.append(note)

        # Guard against a plan that names tools we don't have.
        steps = []
        for step in decision.steps:
            if step.tool in registry.tools:
                steps.append({"tool": step.tool, "query": step.query.strip()})
            else:
                errors.append(f"planner asked for unknown tool '{step.tool}', skipped")
        route, rationale = decision.action, decision.rationale
        # Small models sometimes say "answer" while still listing searches. Unless the question
        # is about the conversation itself (a recap), the searches win: researching costs a few
        # seconds, while answering without evidence produces "I don't know".
        if route == "answer" and steps and not META_PATTERN.search(state["question"]):
            route = "research"
            rationale += " (planner said 'answer' but listed searches; researching to be safe)"
        if route == "research" and not steps:
            route = "answer"
        # Greetings and thanks never need tools, whatever the model planned.
        if SMALL_TALK_PATTERN.match(state["question"]):
            route, rationale = "answer", "Small talk, so there is nothing to research."
        if route == "answer":
            steps = []

        return {
            "route": route,
            "rationale": rationale,
            "topic": decision.topic or state.get("topic", ""),
            "plan": steps,
            "errors": errors,
            "turn": sum(1 for m in state.get("messages", []) if m["role"] == "user"),
        }

    # ------------------------------------------------------------------ researcher
    def researcher(state: ResearchState) -> ResearchState:
        sources: list[Source] = [dict(s) for s in state.get("sources", [])]
        by_url = {s["url"]: s for s in sources}
        next_id = max((s["id"] for s in sources), default=0) + 1
        turn_ids: list[int] = list(state.get("turn_source_ids", []))
        tool_log: list[ToolCall] = list(state.get("tool_log", []))
        errors: list[str] = list(state.get("errors", []))
        gaps: list[str] = []
        turn = state.get("turn", 1)
        round_no = state.get("iteration", 0) + 1

        for step in state.get("plan", []):
            result = registry.run(step["tool"], step["query"])
            tool_log.append(
                {
                    "tool": result.tool,
                    "query": result.query,
                    "ok": result.ok,
                    "results": len(result.items),
                    "error": result.error or "",
                    "round": round_no,
                }
            )
            # Error case: the tool failed, so try its fallbacks in order.
            if not result.ok:
                errors.append(f"{result.tool}('{result.query}') failed: {result.error}")
                for alt in FALLBACKS.get(result.tool, []):
                    alt_result = registry.run(alt, step["query"])
                    tool_log.append(
                        {
                            "tool": alt,
                            "query": step["query"],
                            "ok": alt_result.ok,
                            "results": len(alt_result.items),
                            "error": alt_result.error or "",
                            "fallback_for": result.tool,
                            "round": round_no,
                        }
                    )
                    if alt_result.ok:
                        result = alt_result
                        break
            if not result.items:
                if step["query"] not in gaps:
                    gaps.append(step["query"])
                continue

            for item in result.items:
                url = item["url"] or f"{result.tool}:{item['title']}"
                existing = by_url.get(url)
                if existing is None:
                    existing = {
                        "id": next_id,
                        "title": item["title"] or url,
                        "url": url,
                        "snippet": item["snippet"],
                        "tool": result.tool,
                        "query": result.query,
                        "turn": turn,
                    }
                    next_id += 1
                    sources.append(existing)
                    by_url[url] = existing
                if existing["id"] not in turn_ids:
                    turn_ids.append(existing["id"])

        return {"sources": sources, "turn_source_ids": turn_ids, "tool_log": tool_log, "errors": errors, "gaps": gaps}

    # ------------------------------------------------------------------ evaluator
    def evaluator(state: ResearchState) -> ResearchState:
        iteration = state.get("iteration", 0) + 1
        found = len(state.get("turn_source_ids", []))
        gaps = state.get("gaps", [])
        needs_more = found == 0 or (gaps and found < ENOUGH_EVIDENCE)
        decision = "replan" if needs_more and iteration < settings.max_iterations else "respond"
        return {"iteration": iteration, "evaluation": decision}

    # ------------------------------------------------------------------ responder
    def responder(state: ResearchState) -> ResearchState:
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        route = state.get("route", "research")
        if route == "answer":
            evidence = sources  # answering from memory: everything this thread has collected
        else:
            wanted = set(state.get("turn_source_ids", []))
            evidence = [s for s in sources if s["id"] in wanted]

        ctx = AnswerContext(
            question=state["question"],
            history=state.get("messages", [])[:-1],
            topic=state.get("topic", ""),
            route=route,
            evidence=evidence,
            errors=errors,
        )
        if route == "answer" and (
            SMALL_TALK_PATTERN.match(state["question"])
            or (sources and SOURCE_LIST_PATTERN.search(state["question"]))
        ):
            # A greeting reply and a list of sources need no model: code answers instantly.
            text = heuristic.answer(ctx)
            return {"answer": text, "errors": errors, "messages": [{"role": "assistant", "content": text}]}
        text, note = _with_fallback(reasoner, heuristic, "answer", ctx)
        if note:
            errors.append(note)

        # Citations may point at any source this thread retrieved, including earlier turns',
        # because the model sees earlier answers in the history. Numbers that match no
        # retrieved source are made up, so they are removed from the text.
        valid = {s["id"]: s for s in sources}
        text = re.sub(r"\s*\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
        # Only sources the answer cites are listed. An answer with no citations gets no list,
        # because listing retrieved-but-unused pages would suggest they support the answer.
        listed = [valid[n] for n in sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})]
        # Report tool failures in code, because models (small local ones especially) often
        # skip the prompt's request to mention them. The heuristic reasoner already adds a note.
        tool_failures = [e for e in errors if " failed: " in e]
        if tool_failures and "worked around" not in text:
            text += "\n\nNote: some lookups failed and were replaced by other tools:\n" + "\n".join(f"- {e}" for e in tool_failures)
        if listed:
            text += "\n\nSources:\n" + "\n".join(f"[{s['id']}] {_source_label(s)}" for s in listed)

        return {"answer": text, "errors": errors, "messages": [{"role": "assistant", "content": text}]}

    return Nodes(planner=planner, researcher=researcher, evaluator=evaluator, responder=responder)


# ---------------------------------------------------------------------- edge routers


def route_after_planner(state: ResearchState) -> str:
    return "researcher" if state.get("route") == "research" and state.get("plan") else "responder"


def route_after_evaluator(state: ResearchState) -> str:
    return "planner" if state.get("evaluation") == "replan" else "responder"
