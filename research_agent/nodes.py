"""Graph nodes and the functions that pick conditional edges.

    START -> planner --research--> researcher -> evaluator --replan--> planner
             planner --answer----> responder
                                                 evaluator --respond--> responder -> END

Each node is a plain function ``state -> partial state update``. ``build_nodes`` closes
over the reasoner and the tool registry so the nodes stay easy to unit test.
"""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from .citations import answer_body, cited_ids, normalize_citations, split_sentences
from .config import Settings
from .evidence import distinct_passages, source_key, turn_evidence
from .grounding import OllamaJudge, check_citations, is_assertion
from .reasoners import (
    META_PATTERN, PRONOUN_PATTERN, SMALL_TALK_PATTERN, SMALL_TALK_REPLY, SOURCE_LIST_PATTERN,
    AnswerContext, HeuristicReasoner, PlanContext,
    Reasoner, _keywords, subject_sources,
)
from .state import PlanStep, ResearchState, Source, ToolCall
from .tools import FALLBACKS, ToolRegistry, ToolResult, tokenize

# Stop the evaluator from looping once a turn has at least this many sources.
ENOUGH_EVIDENCE = 3


def _relevant_evidence(state: ResearchState, sources: list[Source]) -> list[Source]:
    """Use the same evidence for the stop decision and the answer."""
    terms = set(tokenize(f"{state.get('topic', '')} {state['question']}"))
    matches = [
        s for s in sources
        if s["snippet"].strip() and (
            s["id"] == state.get("semantic_source_id")
            or not terms
            or terms.intersection(tokenize(f"{s['title']} {s['snippet']}"))
        )
    ]
    return distinct_passages(matches)


def _comparison_retry(ctx: PlanContext, state: ResearchState, registry: ToolRegistry) -> list[PlanStep]:
    """Try the missing names on their own, then in context. Never repeat a lookup."""
    tried = {(c["tool"], c["query"].casefold()) for c in state["tool_log"]}
    steps = []
    for tool in ("doc_search", "web_search", "wikipedia"):
        if not registry.usable(tool) or tool in ctx.failed_tools:
            continue
        for gap in ctx.gaps:
            other = next((s for s in state["comparison"] if s != gap), "")
            for query in (gap, f"{gap} vs {other}", f"{gap} overview"):
                key = tool, query.casefold()
                if key not in tried:
                    steps.append(PlanStep(tool=tool, query=query))
                    tried.add(key)
                    break
    return steps[:ctx.max_steps]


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


FALLBACK_NOTE = "used the offline heuristic instead"
VERIFY_FAILED_NOTE = "citation verification failed"


def fallback_notes(errors: list[str]) -> list[str]:
    """The notes that say a turn didn't use the configured model or citation check."""
    return [e for e in errors if FALLBACK_NOTE in e or e.startswith(VERIFY_FAILED_NOTE)]


def _with_fallback(primary: Reasoner, backup: Reasoner, method: str, ctx):
    """Call primary.method(ctx). If it raises, use the heuristic and report why."""
    if primary is backup:
        return getattr(primary, method)(ctx), None
    try:
        return getattr(primary, method)(ctx), None
    except Exception as exc:  # API errors, refusals, malformed output
        detail = str(exc)
        detail = detail if len(detail) <= 160 else detail[:157] + "..."
        note = f"{primary.name} {method} step failed ({type(exc).__name__}: {detail}); {FALLBACK_NOTE}"
        return getattr(backup, method)(ctx), note


def build_nodes(reasoner: Reasoner, registry: ToolRegistry, settings: Settings) -> Nodes:
    heuristic = reasoner if isinstance(reasoner, HeuristicReasoner) else HeuristicReasoner()
    # The plain extractive summary, even when the main reasoner subclasses the heuristic.
    extractive = HeuristicReasoner()
    judge = OllamaJudge(settings.ollama_model, settings.ollama_url) if settings.verify == "model" else None

    # ------------------------------------------------------------------ planner
    def planner(state: ResearchState) -> ResearchState:
        turn = sum(1 for m in state.get("messages", []) if m["role"] == "user")
        listing = SOURCE_LIST_PATTERN.fullmatch(state["question"])
        if listing or SMALL_TALK_PATTERN.match(state["question"]):
            return {
                "route": "answer",
                "rationale": "List saved sources." if listing else "Small talk, so there is nothing to research.",
                "topic": state.get("topic", ""),
                "plan": [],
                "turn": turn,
            }
        history = state.get("messages", [])[:-1]  # everything before the current question
        errors = list(state.get("errors", []))
        failed_tools = sorted({c["tool"] for c in state.get("tool_log", []) if not c.get("ok")})
        ctx = PlanContext(
            question=state["question"],
            history=history,
            topic=state.get("topic", ""),
            previous_subject=state.get("subject", ""),
            known_sources=state.get("sources", []),
            iteration=state.get("iteration", 0),
            gaps=state.get("gaps", []),
            failed_tools=failed_tools,
            tool_descriptions=registry.describe(),
            hybrid_search=registry.hybrid_search,
        )
        comparison = state.get("comparison", []) if ctx.iteration else ctx.comparison
        if comparison and ctx.iteration:
            return {
                "route": "research",
                "plan": _comparison_retry(ctx, state, registry),
                "rationale": "Look for evidence on " + ", ".join(ctx.gaps) + ".",
            }
        decision, note = _with_fallback(reasoner, heuristic, "plan", ctx)
        if note:
            errors.append(note)

        # Guard against a plan that names tools we don't have.
        steps = []
        for step in decision.steps:
            if registry.usable(step.tool):
                request = PlanStep(tool=step.tool, query=step.query.strip())
                if request["query"] and request not in steps:
                    steps.append(request)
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
        about_conversation = bool(META_PATTERN.search(state["question"]))
        # A small model also says "answer" for new questions it thinks the earlier sources cover,
        # then cites those sources for claims they don't make. Only small talk and questions about
        # the conversation itself skip research. Anything else gets the offline planner's steps.
        if not steps and not about_conversation and state.get("iteration", 0) == 0:
            fallback = heuristic.plan(ctx)
            steps = [{"tool": s.tool, "query": s.query} for s in fallback.steps if registry.usable(s.tool)]
            if steps:
                route = "research"
                rationale += " (a new question needs evidence; used the offline planner's searches)"
        if ctx.iteration:
            route = "research"
        elif not steps and about_conversation:
            route = "answer"
        # On a retry round with nothing left to try (every tool failed or was skipped), the
        # route stays "research" with an empty plan. The responder then says the research
        # found nothing, instead of answering from memory about an earlier topic.
        if route == "answer":
            steps = []
        # Always search the local documents on the first round. A model sometimes plans one web
        # or Wikipedia search, and when that finds nothing relevant the local notes were never tried.
        topic = decision.topic or state.get("topic", "")
        if route == "research" and not ctx.iteration and registry.usable("doc_search"):
            local = [s["query"] for s in steps if s["tool"] == "doc_search"]
            question = ctx.question.strip()
            direct = ctx.hybrid_search and not comparison and not (ctx.topic and PRONOUN_PATTERN.search(question))
            if not local or (direct and question not in local and len(steps) < ctx.max_steps):
                query = question if direct else _keywords(f"{topic} {question}", limit=6) or question
                steps.append({"tool": "doc_search", "query": query})
                rationale += " (added a local document search)"

        return {
            "route": route,
            "rationale": rationale,
            "topic": topic,
            "subject": ctx.subject if not ctx.iteration and route == "research" else ctx.previous_subject,
            "comparison": comparison,
            "plan": steps,
            "errors": errors,
            "turn": turn,
        }

    # ------------------------------------------------------------------ researcher
    def researcher(state: ResearchState) -> ResearchState:
        sources: list[Source] = [dict(s) for s in state.get("sources", [])]
        by_url = {}
        for source in sources:
            # A saved thread may already have multiple IDs for one page. Older
            # answers keep their numbers, and new searches reuse the first ID.
            by_url.setdefault(source_key(source["url"], source.get("document_id")), source)
        next_id = max((s["id"] for s in sources), default=0) + 1
        turn_ids: list[int] = list(state.get("turn_source_ids", []))
        semantic_id = state.get("semantic_source_id")
        passages: dict[str, str] = dict(state.get("turn_passages", {}))
        tool_log: list[ToolCall] = list(state.get("tool_log", []))
        errors: list[str] = list(state.get("errors", []))
        gaps: list[str] = []
        turn = state.get("turn", 1)
        round_no = state.get("iteration", 0) + 1
        plan = state.get("plan", [])
        lookups: dict[tuple[str, str], Future[ToolResult]] = {}
        lock = threading.Lock()

        def lookup(tool: str, query: str) -> ToolResult:
            # Fallbacks can converge on another step already in flight. Share only
            # this round's call, leaving the next round free to retry a failure.
            key = tool, query
            with lock:
                existing = lookups.get(key)
                if existing is None:
                    pending = lookups[key] = Future()
            if existing is not None:
                return existing.result()
            try:
                result = registry.run(tool, query)
            except BaseException as exc:
                pending.set_exception(exc)
                raise
            pending.set_result(result)
            return result

        def run_step(step: dict) -> tuple[ToolResult, list[ToolCall], list[str]]:
            """One plan step: the tool, then its fallbacks in order if it fails."""
            calls: list[ToolCall] = []
            failures: list[str] = []

            def call(tool: str, fallback_for: str = "") -> ToolResult:
                start = time.perf_counter()
                result = lookup(tool, step["query"])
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
                    if alt_result.ok and alt_result.items:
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
                identity = source_key(url, item.get("document_id"))
                existing = by_url.get(identity)
                if existing is None and "document_id" in item:
                    # Before document IDs, the short URL alone could name two files.
                    # Upgrade an old checkpoint only when the saved passage also matches.
                    old = by_url.get(url)
                    if (old and old["tool"] == "doc_search" and old["title"] == item["title"]
                            and old["snippet"] == item["snippet"]):
                        old["document_id"] = item["document_id"]
                        existing = by_url.pop(url)
                        by_url[identity] = existing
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
                    if "document_id" in item:
                        existing["document_id"] = item["document_id"]
                    next_id += 1
                    sources.append(existing)
                    by_url[identity] = existing
                if existing["id"] not in turn_ids:
                    turn_ids.append(existing["id"])
                # A close match to an unrelated model-generated query says nothing
                # about the user's question. Only trust a direct local search.
                if (
                    result.tool == "doc_search"
                    and result.query == state["question"].strip()
                    and item.get("best_semantic_match")
                ):
                    semantic_id = existing["id"]
                key, passage = str(existing["id"]), item["snippet"]
                if key not in passages or passages[key] in passage:
                    passages[key] = passage
                elif passage and passage not in passages[key]:
                    passages[key] += " ... " + passage

        return {
            "sources": sources,
            "turn_source_ids": turn_ids,
            "semantic_source_id": semantic_id,
            "turn_passages": passages,
            "tool_log": tool_log,
            "errors": errors,
            "gaps": gaps,
        }

    # ------------------------------------------------------------------ evaluator
    def evaluator(state: ResearchState) -> ResearchState:
        iteration = state.get("iteration", 0) + 1
        turn_sources = turn_evidence(state)
        if state.get("comparison"):
            gaps = [s for s in state["comparison"] if not subject_sources(s, turn_sources)]
            needs_more = bool(gaps)
        else:
            found = len(_relevant_evidence(state, turn_sources))
            gaps = list(state.get("gaps", []))
            if turn_sources and not found:
                subject = state.get("topic") or _keywords(state["question"], limit=4)
                if subject and subject not in gaps:
                    gaps.append(subject)
            needs_more = found == 0 or (gaps and found < ENOUGH_EVIDENCE)
        decision = "replan" if needs_more and iteration < settings.max_iterations else "respond"
        return {"iteration": iteration, "evaluation": decision, "gaps": gaps}

    # ------------------------------------------------------------------ responder
    def responder(state: ResearchState) -> ResearchState:
        if SMALL_TALK_PATTERN.match(state["question"]):
            return {"answer": SMALL_TALK_REPLY, "messages": [{"role": "assistant", "content": SMALL_TALK_REPLY}]}
        sources = state.get("sources", [])
        errors = list(state.get("errors", []))
        route = state.get("route", "research")
        comparison = state.get("comparison", []) if route == "research" else []
        if route == "answer":
            evidence = sources  # answering from memory: everything this thread has collected
        elif comparison:
            turn_sources = turn_evidence(state)
            ids = {s["id"] for subject in comparison for s in subject_sources(subject, turn_sources)}
            evidence = [s for s in turn_sources if s["id"] in ids]
        else:
            evidence = _relevant_evidence(state, turn_evidence(state))

        ctx = AnswerContext(
            question=state["question"],
            history=state.get("messages", [])[:-1],
            topic=state.get("topic", ""),
            route=route,
            evidence=evidence,
            errors=errors,
            comparison=comparison,
            semantic_source_id=state.get("semantic_source_id"),
        )
        if (route == "answer" and SOURCE_LIST_PATTERN.fullmatch(state["question"])) or (
            route == "research" and not evidence
        ):
            text = extractive.answer(ctx)
            return {"answer": text, "errors": errors, "messages": [{"role": "assistant", "content": text}]}
        missing = state.get("gaps", []) if comparison else []
        # With only one side, quote the evidence directly so a model cannot fill in the other.
        if missing:
            text, note = extractive.answer(ctx), None
        else:
            text, note = _with_fallback(reasoner, heuristic, "answer", ctx)
        if note:
            errors.append(note)
        elif not missing and type(reasoner) is not HeuristicReasoner:
            # Only the application may append an unchecked footer to a model draft.
            text = normalize_citations(answer_body(text)).strip()
            if not text:
                text = extractive.answer(ctx)
                errors.append(f"empty answer after removing the model's footer; {FALLBACK_NOTE}")

        # Citations may point at any source this thread retrieved, including earlier turns',
        # because the model sees earlier answers in the history.
        valid = {s["id"]: s for s in sources}
        # This turn's passages, for the check below. /evidence and the quality eval use the same mapping.
        valid.update({s["id"]: s for s in turn_evidence(state)})
        # A citation can point at a source that doesn't say what the sentence says, or at a
        # number no source has. Move each such citation to a source that does, or remove it.
        checks: list[dict] = []
        verification_failed = False
        # A recap describes the conversation, which no source covers, and restates answers the
        # check already passed. Citation numbers no source has are still removed below.
        if settings.verify in {"lexical", "model"} and route == "research":
            try:
                text, checks = check_citations(text, valid, evidence, judge=judge)
            except Exception as exc:
                verification_failed = True
                # Discard the entire draft, including any unverified uncited assertions.
                text = extractive.answer(ctx)
                errors.append(f"{VERIFY_FAILED_NOTE} ({type(exc).__name__}: {exc})")
                text, checks = check_citations(text, valid, evidence)
        removed = sum(1 for c in checks if c["action"] == "removed")
        deleted = sum(1 for c in checks if c["action"] == "deleted")
        # A lead-in such as "Key points:" is not an answer on its own.
        if deleted and not any(c.cited or is_assertion(c.text) for c in split_sentences(text)):
            text = "I couldn't find sources that support an answer to this question."
        if missing:
            text = f"I couldn't find evidence for {', '.join(missing)}, so the comparison is incomplete.\n\n" + text
        # Also sanitize text inserted after checking, such as a question quoted in an abstention.
        body = answer_body(text)
        trailer = text[len(body):]
        body = normalize_citations(body)
        text = re.sub(r"[ \t]*\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid else "", body) + trailer
        # A draft of bare citation numbers, such as "[999]" or "[1]", has no sentence to show.
        if not split_sentences(text):
            text = "I couldn't find sources that support an answer to this question."
        # Only sources the answer cites are listed. An answer with no citations gets no list,
        # because listing retrieved-but-unused pages would suggest they support the answer.
        listed = [valid[n] for n in sorted(cited_ids(text))]
        # Report tool failures in code, because models (small local ones especially) often
        # skip the prompt's request to mention them. The heuristic reasoner already adds a note.
        tool_failures = [e for e in errors if " failed: " in e]
        if tool_failures and "worked around" not in text:
            text += "\n\nNote: some lookups failed during research:\n" + "\n".join(f"- {e}" for e in tool_failures)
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
        if verification_failed:
            text += "\n\nNote: citation verification failed. I used the offline summary and checked citations by word and number overlap."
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
