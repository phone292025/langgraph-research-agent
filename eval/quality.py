"""Answer-quality eval: are the answers faithful to their sources and on topic?

    python -m eval.quality                    # answers from the local model, judged by it
    python -m eval.quality --llm heuristic    # score the offline reasoner's answers
    python -m eval.quality --judge-only       # only check the judge against hand labels
    python -m eval.quality --limit 5          # first 5 cases, for a quick look
    python -m eval.quality --resume data/eval/quality-....partial.jsonl   # finish a stopped run

It runs in three parts:

1. Judge check. The judge labels the hand-labelled claims in judge_cases.json. Its
   scores are only worth reading if it agrees with those labels.
2. Answers. Each case in quality_cases.json runs in a fresh thread with the web tools
   off, so the knowledge base is the only evidence and runs are repeatable.
3. Scores, per answer:
   * retrieved: an expected section was among the turn's evidence (exact check)
   * cited: the answer cites an expected section (exact check)
   * first citation: the first source cited in the answer is an expected section
   * citation coverage: the share of scored claims carrying a source number (exact check)
   * claim support: each cited sentence is supported by the sources it cites (judge)
   * uncited claims: each sentence that states something without a citation is checked
     against all of the turn's evidence (judge). "The sources don't say" is an
     abstention, not a claim, and is counted separately.
   * faithful: the answer makes at least one claim and the judge supports all of them.
     An answer that only abstains is neither faithful nor unfaithful.
   * relevant: the answer addresses the question, or says the sources don't cover it (judge)
   * changes the judge agrees with: for each citation the responder's check moved or
     removed, the judge says the original source didn't support the sentence

The judge needs Ollama. Without it, only the exact checks run. Every run writes its
answers, verdicts and settings to data/eval/. Each finished case is saved as it
completes, so a run stopped by a timeout can be resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from eval.run_eval import index_errors, matches_document
from research_agent.citations import split_sentences
from research_agent.config import PROJECT_ROOT, load_settings
from research_agent.evidence import turn_evidence
from research_agent.graph import ResearchAgent
from research_agent.grounding import OllamaJudge, is_abstention, is_assertion, lexical_support
from research_agent.nodes import fallback_notes
from research_agent.reasoners import PLANNER_SYSTEM, RESPONDER_SYSTEM, OllamaReasoner

HERE = Path(__file__).parent
QUALITY_CASES = HERE / "quality_cases.json"
JUDGE_CASES = HERE / "judge_cases.json"
RESULTS_DIR = PROJECT_ROOT / "data" / "eval"


def check_judge(judge: OllamaJudge) -> dict:
    data = json.loads(JUDGE_CASES.read_text(encoding="utf-8"))
    rows = []
    for case in data["cases"]:
        source = {"id": 1, "title": "Source", "url": "", "snippet": case["source"], "tool": "", "query": "", "turn": 1}
        verdict = judge.supports(case["claim"], [source])
        rows.append(
            {
                **case,
                "judge": verdict.verdict,
                "reason": verdict.reason,
                "agrees": verdict.verdict == case["label"],
            }
        )
    agree = sum(r["agrees"] for r in rows)
    print(f"judge agreement with hand labels: {agree}/{len(rows)}")
    for r in rows:
        if not r["agrees"]:
            print(f"  DISAGREE ({r['kind']}) label={r['label']} judge={r['judge']}: {r['claim']}")
            print(f"           reason: {r['reason']}")
    return {"agree": agree, "total": len(rows), "cases": rows}


def run_case(agent: ResearchAgent, case: dict, thread: str) -> dict:
    fallbacks, lookups_ok = [], True

    def record(turn: dict) -> None:
        nonlocal lookups_ok
        fallbacks.extend(fallback_notes(turn.get("errors", [])))
        # Every research turn, setup included, needs a lookup that worked.
        if turn.get("route") == "research" and not any(c["ok"] for c in turn.get("tool_log", [])):
            lookups_ok = False

    for q in case.get("setup", []):
        record(agent.ask(thread, q))
    start = time.perf_counter()
    state = agent.ask(thread, case["ask"])
    record(state)
    seconds = time.perf_counter() - start
    by_id = {s["id"]: s for s in state.get("sources", [])}
    # Judge against the passages this turn retrieved, as the responder saw them.
    evidence = turn_evidence(state)
    by_id.update({s["id"]: s for s in evidence})
    answer = state.get("answer", "")
    sentences = split_sentences(answer)
    claims = [c for c in sentences if c.cited or is_assertion(c.text)]
    cited_ids = list(dict.fromkeys(i for c in claims for i in c.cited))
    expect = case["expect_docs"]
    expected_ids = {i for i, s in by_id.items() if matches_document(s["url"], expect)}
    return {
        "id": case["id"],
        "ask": case["ask"],
        "route": state.get("route"),
        "seconds": round(seconds, 1),
        "answer": answer,
        "evidence": [s["url"] for s in evidence],
        "cited": [by_id[i]["url"] for i in cited_ids if i in by_id],
        "retrieved": any(s["id"] in expected_ids for s in evidence) if expect else None,
        "cited_expected": bool(expected_ids.intersection(cited_ids)) if expect else None,
        "first_citation_expected": bool(cited_ids and cited_ids[0] in expected_ids) if expect else None,
        "abstentions": sum(1 for c in sentences if not c.cited and is_abstention(c.text)),
        "claims": [
            {
                "text": c.text,
                "cited": c.cited,
                "lexical": round(lexical_support(c.text, [by_id[i] for i in c.cited if i in by_id]), 2) if c.cited else None,
                # An uncited claim is checked against everything the turn retrieved.
                "_sources": [by_id[i] for i in c.cited if i in by_id] if c.cited else evidence,
            }
            for c in claims
        ],
        "citation_checks": [dict(c) for c in state.get("citation_checks", [])],
        # Turns that used the offline heuristic or skipped the check don't measure the run's settings.
        "fallbacks": fallbacks,
        # Saved with each row, so a resumed run still sees a downgrade from an earlier session.
        "retrieval_warning": agent.registry.retrieval_warning,
        "lookups_ok": lookups_ok,
        "_check_sources": by_id,
    }


def judge_case(judge: OllamaJudge, row: dict) -> None:
    for claim in row["claims"]:
        verdict = judge.supports(claim["text"], claim["_sources"])
        claim["judge"] = verdict.verdict
        claim["reason"] = verdict.reason
    # A removed citation leaves the supported-claims count, so judge each one against the
    # sources it originally cited. Otherwise removing everything would look like a gain.
    for check in row["citation_checks"]:
        if check["action"] in {"removed", "dropped", "moved", "deleted"}:
            dropped = [i for i in check["cited"] if i not in check["kept"] and i in row["_check_sources"]]
            if dropped:
                verdict = judge.supports(check["claim"], [row["_check_sources"][i] for i in dropped])
                check["dropped_source_supported"] = verdict.verdict == "supported"
    rel = judge.relevant(row["ask"], row["answer"])
    row["relevant"] = rel.verdict == "relevant"
    row["relevance_reason"] = rel.reason
    row["faithful"] = faithful(row)


def faithful(row: dict) -> bool | None:
    """All claims supported, with at least one claim. None for an answer that only abstains."""
    if not row["claims"]:
        return None if row["abstentions"] else False
    return all(c["judge"] == "supported" for c in row["claims"])


def rate(values: list) -> str:
    vals = [v for v in values if v is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


def summarize(rows: list[dict], judged: bool) -> dict:
    cited = [c for r in rows for c in r["claims"] if c["cited"]]
    uncited = [c for r in rows for c in r["claims"] if not c["cited"]]
    summary = {
        "cases": len(rows),
        "retrieved": rate([r["retrieved"] for r in rows]),
        "cited_expected": rate([r["cited_expected"] for r in rows]),
        "claims": len(cited),
        "uncited_claims": len(uncited),
        "citation_coverage": f"{len(cited)}/{len(cited) + len(uncited)}" if cited or uncited else "-",
        "only_abstained": sum(1 for r in rows if not r["claims"] and r["abstentions"]),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1),
    }
    # Older partial runs did not save this metric. Avoid reporting a subset on resume.
    if all("first_citation_expected" in r for r in rows):
        summary["first_citation_expected"] = rate([r["first_citation_expected"] for r in rows])
    if judged:
        summary["claims_supported"] = rate([c["judge"] == "supported" for c in cited])
        summary["uncited_supported"] = rate([c["judge"] == "supported" for c in uncited])
        summary["answers_faithful"] = rate([r["faithful"] for r in rows])
        summary["answers_relevant"] = rate([r["relevant"] for r in rows])
        checks = [c for r in rows for c in r["citation_checks"] if "dropped_source_supported" in c]
        if checks:
            summary["citations_changed"] = len(checks)
            summary["changes_judge_agrees"] = rate([not c["dropped_source_supported"] for c in checks])
    return summary


def finish_row(row: dict) -> dict:
    """Swap the full source dicts the judge needed for their URLs, so the row is saveable."""
    row.pop("_check_sources", None)
    for c in row["claims"]:
        c["sources"] = [s["url"] for s in c.pop("_sources")]
    return row


def load_partial(path: Path) -> tuple[dict, list[dict]]:
    if not path.name.endswith(".partial.jsonl") or path.is_symlink():
        raise ValueError("expected a .partial.jsonl results file")
    if result_path(path).exists():
        raise ValueError(f"completed results already exist at {result_path(path)}")
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or not all(isinstance(row, dict) for row in lines):
        raise ValueError("empty or invalid partial results")
    if not {"llm", "verify_arg", "label", "limit", "judge_check", "run_settings"} <= lines[0].keys():
        raise ValueError("missing run settings")
    if not isinstance(lines[0]["limit"], int) or lines[0]["limit"] < 0:
        raise ValueError("invalid case limit")
    return lines[0], lines[1:]


def result_path(partial: Path) -> Path:
    return partial.with_name(partial.name.removesuffix(".partial.jsonl") + ".json")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="ollama", choices=["ollama", "heuristic"])
    ap.add_argument("--verify", choices=["auto", "off", "lexical", "model"])
    mode = ap.add_mutually_exclusive_group()
    # A resumed run reuses its saved judge check, so it can't stand in for a fresh one.
    mode.add_argument("--judge-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label", default="", help="added to the results file name")
    mode.add_argument("--resume", type=Path, help="a .partial.jsonl file from a stopped run")
    args = ap.parse_args(argv)

    if args.limit < 0 or any(c in args.label for c in "/\\"):
        ap.error("use a nonnegative limit and a label without path separators")
    try:
        header, rows = load_partial(args.resume) if args.resume else ({}, [])
    except (ValueError, OSError) as exc:
        ap.error(f"cannot resume: {exc}")
    if header:  # a resumed run keeps the settings it started with
        args.llm, args.verify, args.label, args.limit = header["llm"], header["verify_arg"], header["label"], header["limit"]

    base = load_settings()
    ok, reason = OllamaReasoner.available(base.ollama_model, base.ollama_url)
    judge = OllamaJudge(base.ollama_model, base.ollama_url) if ok else None
    print(f"judge: {judge.version if judge else 'none (' + reason + ')'}")
    if header and bool(header["judge_check"]) != bool(judge):
        ap.error("cannot mix judged and unjudged rows on resume")
    if judge is None and (args.judge_only or args.llm == "ollama" or (args.verify or base.verify) == "model"):
        print("This run requires the requested Ollama model.")
        return 1

    judge_report = header.get("judge_check") if header else (check_judge(judge) if judge else None)
    if args.judge_only:
        return int(judge_report["agree"] != judge_report["total"])

    data = json.loads(QUALITY_CASES.read_text(encoding="utf-8"))
    cases = data["cases"][: args.limit or None]
    done = [r.get("id") for r in rows]
    if done != [c["id"] for c in cases[:len(rows)]]:
        ap.error("partial results do not match the current cases")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, ResearchAgent(base.with_overrides(
        offline=True, llm_mode=args.llm, verify=args.verify, db_path=str(Path(tmp) / "quality.sqlite"),
        embedding_cache_dir=base.cache_dir,
    )) as agent:
        settings = agent.settings
        verify = agent.settings.verify
        print(f"reasoner: {agent.reasoner_label} | verify: {verify}")
        if agent.reasoner.name != args.llm:
            return 1
        if errors := index_errors(agent.registry):
            print("FAIL: " + "; ".join(errors))
            return 1
        run_settings = {
            "judge": judge.version if judge else None, "verify": verify,
            "retrieval": agent.registry.retrieval_note, "min_similarity": settings.min_similarity,
            "max_results": settings.max_results, "max_iterations": settings.max_iterations,
            "cases": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
            "documents": agent.registry.corpus_digest,
            "prompts": hashlib.sha256((PLANNER_SYSTEM + RESPONDER_SYSTEM).encode()).hexdigest(),
            "judge_cases": hashlib.sha256(JUDGE_CASES.read_bytes()).hexdigest() if judge else None,
        }
        if args.resume:
            if header["run_settings"] != run_settings:
                ap.error("cases, evidence, prompts, judge or retrieval settings changed since this run started")
            partial = args.resume
            print(f"resuming: {len(done)} of {len(cases)} cases already done")
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            partial = RESULTS_DIR / f"quality-{args.llm}-{verify}{'-' + args.label if args.label else ''}-{stamp}.partial.jsonl"
            header = {
                "llm": args.llm,
                "verify_arg": args.verify,
                "label": args.label,
                "limit": args.limit,
                "run_settings": run_settings,
                "judge_check": judge_report and {k: judge_report[k] for k in ("agree", "total")},
            }
            with partial.open("x", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
        try:
            for i, case in enumerate(cases):
                if case["id"] in done:
                    continue
                row = run_case(agent, case, f"quality-{i}")
                if judge:
                    judge_case(judge, row)
                flag = ""
                if judge:
                    flag = {True: "ok", False: "FAIL", None: "abst"}[row["faithful"] if row["relevant"] else False]
                print(f"  [{i + 1:2}/{len(cases)}] {flag:4} {row['id']:16} claims={len(row['claims'])} {row['seconds']}s")
                finished = finish_row(row)
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(finished) + "\n")
                rows.append(finished)
        except BaseException:
            print(f"\nstopped; {len(rows)} finished cases are saved. Resume with: python -m eval.quality --resume {partial}")
            raise

    summary = summarize(rows, judged=judge is not None)
    print(f"\nquality cases v{data['version']} | reasoner: {agent.reasoner_label} | verify: {verify}")
    for key, value in summary.items():
        print(f"  {key:18} {value}")
    if judge:
        for r in rows:
            for c in r["claims"]:
                if c["judge"] != "supported":
                    where = f"cites {c['cited']}, lexical {c['lexical']}" if c["cited"] else "uncited"
                    print(f"  UNSUPPORTED {r['id']}: {c['text']}  ({where})")
            if not r["relevant"]:
                print(f"  NOT RELEVANT {r['id']}: {r['relevance_reason']}")

    out = result_path(partial)
    with out.open("x", encoding="utf-8") as f:
        json.dump(
            {
                "cases_version": data["version"],
                "run_settings": run_settings,
                "reasoner": agent.reasoner_label,
                "model": settings.ollama_model if args.llm == "ollama" else None,
                "verify": verify,
                "judge": judge.version if judge else None,
                "judge_check": header.get("judge_check"),
                "summary": summary,
                "rows": rows,
            },
            f, indent=2,
        )
    partial.unlink()
    print(f"\nresults: {out}")
    problems = {
        "fell back from the configured model or check": [r["id"] for r in rows if r.get("fallbacks")],
        "lost embeddings and used BM25": [r["id"] for r in rows if r.get("retrieval_warning")],
        "had no successful lookup": [r["id"] for r in rows if not r.get("lookups_ok", True)],
    }
    for what, ids in problems.items():
        if ids:
            print(f"FAIL: {len(ids)} cases {what}: {', '.join(ids)}")
    if agent.registry.retrieval_warning and not problems["lost embeddings and used BM25"]:
        print(f"FAIL: {agent.registry.retrieval_warning}")
        return 1
    return 1 if any(problems.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
