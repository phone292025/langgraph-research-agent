"""Graph nodes and the functions that pick conditional edges.

    START -> planner --research--> researcher -> evaluator --replan--> planner
             planner --answer----> responder
                                                 evaluator --respond--> responder -> END

Each node is a plain function ``state -> partial state update``. ``build_nodes`` closes
over the reasoner and the tool registry so the nodes stay easy to unit test.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .config import Settings
from .grounding import OllamaJudge, check_citations
from .reasoners import META_PATTERN, SMALL_TALK_PATTERN, AnswerContext, HeuristicReasoner, PlanContext, Reasoner, _keywords
from .state import ResearchState, Source, ToolCall
from .tools import FALLBACKS, ToolRegistry, ToolResult, tokenize

# Stop the evaluator from looping once a turn has at least this many sources.
ENOUGH_EVIDENCE = 3
# "Which sources have you used?" and similar: answered by listing, not by a model.
SOURCE_LIST_PATTERN = re.compile(r"\b(which|what|list|show)\b.*\bsources?\b", re.I)


def _subject_terms(topic: str, question: str) -> set[str]:
    """Stemmed words that a source must contain at least one of to count as on topic."""
    return set(tokenize(f"{topic} {question}"))


def _mentions_subject(source: Source, terms: set[str]) -> bool:
    """True if the source's title or snippet shares a word with the topic or question.

    It is a cheap relevance check. It rejects pages that share no word at all with the
    subject, like the LangChain page a search returned for "What is LangGraph?".
    """
    if not terms:
        return True
    return bool(terms & set(tokenize(f"{source['title']} {source['snippet']}")))


def _turn_evidence(state: ResearchState) -> list[Source]:
    """This turn's sources, each with the passage this turn's searches returned.

    A source keeps one citation number for the whole thread, but a later question can
    pull a different passage from the same section or page. The stored snippet is the
    first one found, so the evidence for this turn uses this turn's passage instead.
    """
    wanted = set(state.get("turn_source_ids", []))
    passages = state.get("turn_passages", {})
    return [
        {**s, "snippet": passages.get(str(s["id"]), s["snippet"])}
        for s in state.get("sources", [])
        if s["id"] in wanted
    ]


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
    judge = OllamaJudge(settings.ollama_model, settings.ollama_url) if settings.verify == "model" else None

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
            if registry.usable(step.tool):
                steps.append({"tool": step.tool, "query": step.query.strip()})
            elif step.tool not in registry.tools:
                errors.append(f"planner asked for unknown tool '{step.tool}', skipped")
            # A known tool that offline mode turns off is dropped without an error.
        route, rationale = decision.action, decision.rationale
        # Small models sometimes say "answer" while still listing searches. Unless the question
        # is about the conversation itself (a recap), the searches win: researching costs a few
        # seconds, while answering without evidence produces "I don't know".
        if route == "answer" and steps and not META_PATTERN.search(state["question"]):
            route = "research"
            rationale += " (planner said 'answer' but listed searches; researching to be safe)"
        small_talk = bool(SMALL_TALK_PATTERN.match(state["question"]))
        about_conversation = bool(META_PATTERN.search(state["question"]) or SOURCE_LIST_PATTERN.search(state["question"]))
        # A small model also says "answer" for new questions it thinks the earlier sources cover,
        # then cites those sources for claims they don't make. Only small talk and questions about
        # the conversation itself skip research. Anything else gets the offline planner's steps.
        if not steps and not small_talk and not about_conversation and state.get("iteration", 0) == 0:
            fallback = heuristic.plan(ctx)
            steps = [{"tool": s.tool, "query": s.query} for s in fallback.steps if registry.usable(s.tool)]
            if steps:
                route = "research"
                rationale += " (a new question needs evidence; used the offline planner's searches)"
        if route == "research" and not steps and state.get("iteration", 0) == 0:
            route = "answer"
        # On a retry round with nothing left to try (every tool failed or was skipped), the
        # route stays "research" with an empty plan. The responder then says the research
        # found nothing, instead of answering from memory about an earlier topic.
        # Greetings and thanks never need tools, whatever the model planned.
        if small_talk:
            route, rationale = "answer", "Small talk, so there is nothing to research."
        if route == "answer":
            steps = []
        # Always search the local documents on the first round. A model sometimes plans one web
        # or Wikipedia search, and when that finds nothing relevant the local notes were never tried.
        topic = decision.topic or state.get("topic", "")
        if (
            route == "research"
            and state.get("iteration", 0) == 0
            and registry.usable("doc_search")
            and not any(s["tool"] == "doc_search" for s in steps)
        ):
            query = _keywords(f"{topic} {state['question']}", limit=6) or state["question"]
            steps.append({"tool": "doc_search", "query": query})
            rationale += " (added a local document search)"

        return {
            "route": route,
            "rationale": rationale,
            "topic": topic,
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
        passages: dict[str, str] = dict(state.get("turn_passages", {}))
        tool_log: list[ToolCall] = list(state.get("tool_log", []))
        errors: list[str] = list(state.get("errors", []))
        gaps: list[str] = []
        turn = state.get("turn", 1)
        round_no = state.get("iteration", 0) + 1
        plan = state.get("plan", [])

        def run_step(step: dict) -> tuple[ToolResult, list[ToolCall], list[str]]:
            """One plan step: the tool, then its fallbacks in order if it fails."""
            calls: list[ToolCall] = []
            failures: list[str] = []

            def call(tool: str, fallback_for: str = "") -> ToolResult:
                start = time.perf_counter()
                result = registry.run(tool, step["query"])
                entry: ToolCall = {
                    "tool": tool,
                    "query": step["query"],
                    "ok": result.ok,
                    "results": len(result.items),
                    "error": result.error or "",
                    "round": round_no,
                    "seconds": round(time.perf_counter() - start, 2),
                }
                if fallback_for:
                    entry["fallback_for"] = fallback_for
                calls.append(entry)
                return result

            result = call(step["tool"])
            # Error case: the tool failed, so try its fallbacks in order.
            if not result.ok:
                failures.append(f"{result.tool}('{result.query}') failed: {result.error}")
                for alt in (a for a in FALLBACKS.get(result.tool, []) if registry.usable(a)):
                    alt_result = call(alt, fallback_for=result.tool)
                    if alt_result.ok:
                        result = alt_result
                        break
            return result, calls, failures

        # The steps don't depend on each other, so they run at the same time. A turn takes
        # as long as its slowest search instead of the sum of all of them. Results are
        # merged in plan order, so citation numbers don't depend on which search finished first.
        if len(plan) > 1:
            with ThreadPoolExecutor(max_workers=len(plan)) as pool:
                outcomes = list(pool.map(run_step, plan))
        else:
            outcomes = [run_step(step) for step in plan]

        for step, (result, calls, failures) in zip(plan, outcomes):
            tool_log.extend(calls)
            errors.extend(failures)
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
                key, passage = str(existing["id"]), item["snippet"]
                if key not in passages:
                    passages[key] = passage
                elif passage and passage not in passages[key]:
                    passages[key] += " ... " + passage

        return {
            "sources": sources,
            "turn_source_ids": turn_ids,
            "turn_passages": passages,
            "tool_log": tool_log,
            "errors": errors,
            "gaps": gaps,
        }

    # ------------------------------------------------------------------ evaluator
    def evaluator(state: ResearchState) -> ResearchState:
        iteration = state.get("iteration", 0) + 1
        topic = state.get("topic", "")
        terms = _subject_terms(topic, state["question"])
        turn_sources = _turn_evidence(state)
        # Count only sources that mention the subject. A search can return pages about
        # something else, and counting those let the agent answer from unrelated evidence.
        found = sum(1 for s in turn_sources if _mentions_subject(s, terms))
        gaps = list(state.get("gaps", []))
        if turn_sources and not found:
            # Tell the next round what is missing: nothing so far is about the subject itself.
            subject = topic or _keywords(state["question"], limit=4)
            if subject and subject not in gaps:
                gaps.append(subject)
        needs_more = found == 0 or (gaps and found < ENOUGH_EVIDENCE)
        decision = "replan" if needs_more and iteration < settings.max_iterations else "respond"
        return {"iteration": iteration, "evaluation": decision, "gaps": gaps}

    # ------------------------------------------------------------------ responder
    def responder(state: ResearchState) -> ResearchState:
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        route = state.get("route", "research")
        if route == "answer":
            evidence = sources  # answering from memory: everything this thread has collected
        else:
            # Leave out sources that never mention the subject, so no reasoner answers from them.
            terms = _subject_terms(state.get("topic", ""), state["question"])
            evidence = [s for s in _turn_evidence(state) if _mentions_subject(s, terms)]

        ctx = AnswerContext(
            question=state["question"],
            history=state.get("messages", [])[:-1],
            topic=state.get("topic", ""),
            route=route,
            evidence=evidence,
            errors=errors,
        )
        if (route == "research" and not evidence) or (
            route == "answer"
            and (SMALL_TALK_PATTERN.match(state["question"]) or (sources and SOURCE_LIST_PATTERN.search(state["question"])))
        ):
            # A greeting, a list of sources and "I couldn't find anything" need no model: code
            # answers instantly, and a model can't fill an empty evidence list from memory.
            text = heuristic.answer(ctx)
            return {"answer": text, "errors": errors, "messages": [{"role": "assistant", "content": text}]}
        text, note = _with_fallback(reasoner, heuristic, "answer", ctx)
        if note:
            errors.append(note)

        # Citations may point at any source this thread retrieved, including earlier turns',
        # because the model sees earlier answers in the history.
        valid = {s["id"]: s for s in sources}
        valid.update({s["id"]: s for s in evidence})  # this turn's passages, for the check below
        # A citation can point at a source that doesn't say what the sentence says, or at a
        # number no source has. Move each such citation to a source that does, or remove it.
        checks: list[dict] = []
        if settings.verify in {"lexical", "model"}:
            try:
                text, checks = check_citations(text, valid, evidence, judge=judge)
            except Exception as exc:  # a judge outage must not lose the answer
                errors.append(f"citation check skipped ({type(exc).__name__}: {exc})")
        # Numbers that match no retrieved source are made up. The check above already handled
        # them; this covers the check being off or failing.
        text = re.sub(r"\s*\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
        removed = sum(1 for c in checks if c["action"] == "removed")
        deleted = sum(1 for c in checks if c["action"] == "deleted")
        if deleted and not text.strip():
            text = f"I couldn't find sources that support an answer to \"{state['question']}\"."
        # Only sources the answer cites are listed. An answer with no citations gets no list,
        # because listing retrieved-but-unused pages would suggest they support the answer.
        listed = [valid[n] for n in sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})]
        # Report tool failures in code, because models (small local ones especially) often
        # skip the prompt's request to mention them. The heuristic reasoner already adds a note.
        tool_failures = [e for e in errors if " failed: " in e]
        if tool_failures and "worked around" not in text:
            text += "\n\nNote: some lookups failed and were replaced by other tools:\n" + "\n".join(f"- {e}" for e in tool_failures)
        if removed:
            text += (
                f"\n\nNote: {removed} sentence{'s' if removed > 1 else ''} cited a source that doesn't support "
                f"{'them' if removed > 1 else 'it'}, so I removed those citations. Treat uncited sentences with care."
            )
        if deleted:
            text += (
                f"\n\nNote: I left out {deleted} sentence{'s' if deleted > 1 else ''} that the sources "
                f"don't support."
            )
        if listed:
            text += "\n\nSources:\n" + "\n".join(f"[{s['id']}] {_source_label(s)}" for s in listed)

        return {
            "answer": text,
            "errors": errors,
            "citation_checks": checks,
            "messages": [{"role": "assistant", "content": text}],
        }

    return Nodes(planner=planner, researcher=researcher, evaluator=evaluator, responder=responder)


# ---------------------------------------------------------------------- edge routers


def route_after_planner(state: ResearchState) -> str:
    return "researcher" if state.get("route") == "research" and state.get("plan") else "responder"


def route_after_evaluator(state: ResearchState) -> str:
    return "planner" if state.get("evaluation") == "replan" else "responder"
