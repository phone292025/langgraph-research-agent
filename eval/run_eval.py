"""Small offline eval: scores retrieval and graph behaviour with exact checks.

    python -m eval.run_eval
    python -m eval.run_eval --end-to-end

It scores two components on their own, so a failure can be traced to a step:

1. Retrieval: does doc_search return the expected section in its top k results?
   Keyword cases share words with their section, paraphrase cases describe it in
   other words, and no-match cases should return nothing at all. With --end-to-end,
   score the final answer's citations and abstentions instead of the raw search.
2. Conversations: does the graph take the expected route, resolve follow-ups,
   cite only sources it actually retrieved, and fail gracefully?

Everything runs offline (web tools disabled) so the numbers are repeatable.
Answer quality (are the sentences supported, is the answer on topic) needs a judge;
eval/quality.py scores it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from research_agent.citations import cited_ids, split_sentences
from research_agent.config import load_settings
from research_agent.graph import ResearchAgent
from research_agent.grounding import is_abstention, is_assertion
from research_agent.nodes import fallback_notes
from research_agent.tools import ToolRegistry

CASES = Path(__file__).with_name("cases.json")


def index_errors(registry: ToolRegistry) -> list[str]:
    """A usable fallback in chat can invalidate an evaluation."""
    problems = list(registry.load_errors)
    if not registry.has_documents:
        problems.append("no local documents indexed")
    if registry.settings.retrieval == "hybrid" and not registry.hybrid_search:
        problems.append(f"hybrid retrieval requested but unavailable: {registry.retrieval_note}")
    return problems


def wanted_docs(case: dict) -> list[str]:
    """The sections that count as a hit. A case may accept more than one."""
    wanted = case["expect_doc"]
    return [wanted] if isinstance(wanted, str) else list(wanted)


def finds_wanted(case: dict, urls: list[str]) -> bool:
    return any(matches_document(url, wanted_docs(case)) for url in urls)


def matches_document(url: str, expected: list[str]) -> bool:
    """Match a file and its full anchor. The optional book cases accept any PDF page."""
    filename, _, anchor = url.rpartition("/")[2].partition("#")
    for target in expected:
        if target == ".pdf#page=":
            if filename.lower().endswith(".pdf") and anchor.startswith("page="):
                return True
        elif target == (f"{filename}#{anchor}" if "#" in target else filename):
            return True
    return False


def eval_retrieval(cases: list[dict], registry: ToolRegistry, has_book: bool) -> tuple[dict, list[str]]:
    """Scores per kind of case: 'keyword' (the original cases), 'paraphrase' and 'none'."""
    scores: dict[str, list[int]] = {}
    failures = []
    for case in cases:
        if case.get("needs_book") and not has_book:
            continue
        kind = "none" if case.get("expect_none") else case.get("kind", "keyword")
        result = registry.run("doc_search", case["query"])
        urls = [item["url"] for item in result.items]
        # A search that failed found nothing too, but that is an error, not a correct "no match".
        found = not urls if case.get("expect_none") else finds_wanted(case, urls)
        ok = result.ok and found
        score = scores.setdefault(kind, [0, 0])
        score[0] += ok
        score[1] += 1
        if not ok:
            wanted = "nothing" if case.get("expect_none") else case["expect_doc"]
            got = urls if result.ok else f"an error ({result.error})"
            failures.append(f"retrieval '{case['query']}': wanted {wanted}, got {got}")
    return scores, failures


def eval_answer_sources(cases: list[dict], agent: ResearchAgent, has_book: bool) -> tuple[dict, list[str]]:
    """Ask each retrieval question in a fresh thread and inspect citations in the answer body."""
    scores: dict[str, list[int]] = {}
    failures = []
    for i, case in enumerate(cases):
        if case.get("needs_book") and not has_book:
            continue
        state = agent.ask(f"citation-{i}", case["query"])
        fallbacks = fallback_notes(state.get("errors", []))
        claims = split_sentences(state["answer"])
        cited = {n for claim in claims for n in claim.cited}
        urls = [s["url"] for s in state.get("sources", []) if s["id"] in cited]
        if case.get("expect_none"):
            kind = "abstention"
            wanted = "an explicit abstention without citations"
            ok = (
                not cited and any(is_abstention(c.text) for c in claims)
                and not any(is_assertion(c.text) for c in claims)
                and any(c["ok"] for c in state["tool_log"])
            )
        else:
            kind = case.get("kind", "keyword")
            wanted = " or ".join(wanted_docs(case))
            ok = finds_wanted(case, urls)
        score = scores.setdefault(kind, [0, 0])
        score[0] += ok and not fallbacks
        score[1] += 1
        if fallbacks:
            failures.append(f"answer '{case['query']}' fell back: {fallbacks}")
        elif not ok:
            failures.append(f"answer '{case['query']}': wanted {wanted}, cited {urls}, errors {state['errors']}")
    return scores, failures


def eval_conversations(cases: list[dict], agent: ResearchAgent) -> tuple[int, int, list[str]]:
    passed, total, failures = 0, 0, []
    for i, conv in enumerate(cases):
        thread = f"eval-{i}"
        for turn in conv["turns"]:
            total += 1
            state = agent.ask(thread, turn["ask"])
            problems = [f"fell back: {note}" for note in fallback_notes(state.get("errors", []))]
            if state.get("route") == "research" and not any(c["ok"] for c in state.get("tool_log", [])):
                problems.append("every lookup failed")
            if "route" in turn and state.get("route") != turn["route"]:
                problems.append(f"route {state.get('route')} != {turn['route']}")
            if "plan_mentions" in turn and not any(turn["plan_mentions"] in s["query"].lower() for s in state.get("plan", [])):
                problems.append(f"no plan query mentions '{turn['plan_mentions']}'")
            plan_text = " ".join(s["query"].lower() for s in state.get("plan", []))
            for word in turn.get("plan_mentions_all", []):
                if word not in plan_text:
                    problems.append(f"plan never mentions '{word}'")
            cited = cited_ids(state.get("answer", ""))
            if turn.get("no_citations") and cited:
                problems.append("answer cites sources for a question that has none")
            if not state.get("answer", "").strip():
                problems.append("empty answer")
            if "answer_contains" in turn and turn["answer_contains"] not in state.get("answer", ""):
                problems.append(f"answer lacks '{turn['answer_contains']}'")
            # Every citation in a research answer must point at a source retrieved in this thread.
            known = {s["id"] for s in state.get("sources", [])}
            if cited - known:
                problems.append(f"cites unknown sources {sorted(cited - known)}")
            if problems:
                failures.append(f"{conv['name']} / '{turn['ask']}': " + "; ".join(problems))
            else:
                passed += 1
    return passed, total, failures


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = json.loads(CASES.read_text(encoding="utf-8"))
    # Offline heuristic by default so runs are free and repeatable.
    # Pass --llm ollama to score the local model instead.
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["heuristic", "ollama"], default="heuristic")
    parser.add_argument("--end-to-end", action="store_true")
    args = parser.parse_args()
    base = load_settings()

    with tempfile.TemporaryDirectory() as tmp:
        settings = base.with_overrides(offline=True, llm_mode=args.llm, db_path=str(Path(tmp) / "eval.sqlite"),
                                       embedding_cache_dir=base.cache_dir)
        with ResearchAgent(settings) as agent:
            print(f"reasoner: {agent.reasoner_label} | citation check: {agent.settings.verify}")
            if agent.reasoner.name != args.llm:
                return 1
            if errors := index_errors(agent.registry):
                print("FAIL: " + "; ".join(errors))
                return 1
            has_book = agent.registry.has_pdf_pages
            end_to_end = args.end_to_end
            if end_to_end:
                r_scores, r_fail = eval_answer_sources(data["retrieval"], agent, has_book)
            else:
                r_scores, r_fail = eval_retrieval(data["retrieval"], agent.registry, has_book)
            c_pass, c_total, c_fail = eval_conversations(data["conversations"], agent)
            if agent.registry.retrieval_warning:
                r_fail.append(agent.registry.retrieval_warning)

    print(f"eval cases v{data['version']} | PDF pages indexed: {has_book} | doc_search: {agent.registry.retrieval_note}")
    for kind, (ok, total) in r_scores.items():
        if end_to_end:
            label = kind if kind == "abstention" else f"{kind} cites expected source"
            print(f"answer {label + ':':34} {ok}/{total}")
            continue
        label = "no match, returns nothing" if kind == "none" else f"{kind} hit@{settings.max_results}"
        print(f"retrieval {label + ':':28} {ok}/{total}")
    print(f"conversation turns:  {c_pass}/{c_total}")
    for f in r_fail + c_fail:
        print(f"  FAIL {f}")
    return 0 if not (r_fail or c_fail) else 1


if __name__ == "__main__":
    raise SystemExit(main())
