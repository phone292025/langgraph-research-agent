"""Answer-quality eval: are the answers faithful to their citations and on topic?

    python -m eval.quality                    # answers from the local model, judged by it
    python -m eval.quality --llm heuristic    # score the offline reasoner's answers
    python -m eval.quality --judge-only       # only check the judge against hand labels
    python -m eval.quality --limit 5          # first 5 cases, for a quick look

It runs in three parts:

1. Judge check. The judge labels the hand-labelled claims in judge_cases.json. Its
   scores are only worth reading if it agrees with those labels.
2. Answers. Each case in quality_cases.json runs in a fresh thread with the web tools
   off, so the knowledge base is the only evidence and runs are repeatable.
3. Scores, per answer:
   * retrieved: an expected section was among the turn's evidence (exact check)
   * cited: the answer cites an expected section (exact check)
   * claim support: each cited sentence is supported by the sources it cites (judge)
   * relevant: the answer addresses the question, or says the sources don't cover it (judge)
   * changes the judge agrees with: for each citation the responder's check moved or
     removed, the judge says the original source didn't support the sentence

The judge needs Ollama. Without it, only the exact checks run. Every run writes its
answers, verdicts and settings to data/eval/ so two runs can be compared case by case.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from research_agent.config import PROJECT_ROOT, load_settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.grounding import OllamaJudge, lexical_support, split_claims
from research_agent.reasoners import OllamaReasoner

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
                "lexical": round(lexical_support(case["claim"], [source]), 2),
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
    for q in case.get("setup", []):
        agent.ask(thread, q)
    start = time.perf_counter()
    state = agent.ask(thread, case["ask"])
    seconds = time.perf_counter() - start
    by_id = {s["id"]: s for s in state.get("sources", [])}
    evidence_ids = state.get("turn_source_ids", [])
    answer = state.get("answer", "")
    claims = split_claims(answer)
    cited_ids = sorted({i for c in claims for i in c.cited})
    expect = case["expect_docs"]
    return {
        "id": case["id"],
        "ask": case["ask"],
        "route": state.get("route"),
        "seconds": round(seconds, 1),
        "answer": answer,
        "evidence": [by_id[i]["url"] for i in evidence_ids if i in by_id],
        "cited": [by_id[i]["url"] for i in cited_ids if i in by_id],
        "retrieved": any(e in by_id[i]["url"] for i in evidence_ids if i in by_id for e in expect) if expect else None,
        "cited_expected": any(e in by_id[i]["url"] for i in cited_ids if i in by_id for e in expect) if expect else None,
        "claims": [
            {
                "text": c.text,
                "cited": c.cited,
                "lexical": round(lexical_support(c.text, [by_id[i] for i in c.cited if i in by_id]), 2),
                "_sources": [by_id[i] for i in c.cited if i in by_id],
            }
            for c in claims
        ],
        "citation_checks": [dict(c) for c in state.get("citation_checks", [])],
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
        if check["action"] in {"removed", "dropped", "moved"}:
            dropped = [i for i in check["cited"] if i not in check["kept"]]
            verdict = judge.supports(check["claim"], [row["_check_sources"][i] for i in dropped])
            check["dropped_source_supported"] = verdict.verdict == "supported"
    rel = judge.relevant(row["ask"], row["answer"])
    row["relevant"] = rel.verdict == "relevant"
    row["relevance_reason"] = rel.reason
    row["faithful"] = all(c["judge"] == "supported" for c in row["claims"])


def rate(values: list) -> str:
    vals = [v for v in values if v is not None]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


def summarize(rows: list[dict], judged: bool) -> dict:
    claims = [c for r in rows for c in r["claims"]]
    summary = {
        "cases": len(rows),
        "retrieved": rate([r["retrieved"] for r in rows]),
        "cited_expected": rate([r["cited_expected"] for r in rows]),
        "claims": len(claims),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1),
    }
    if judged:
        summary["claims_supported"] = rate([c["judge"] == "supported" for c in claims])
        summary["answers_faithful"] = rate([r["faithful"] for r in rows])
        summary["answers_relevant"] = rate([r["relevant"] for r in rows])
        checks = [c for r in rows for c in r["citation_checks"] if "dropped_source_supported" in c]
        if checks:
            summary["citations_changed"] = len(checks)
            summary["changes_judge_agrees"] = rate([not c["dropped_source_supported"] for c in checks])
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="ollama", choices=["ollama", "heuristic"])
    ap.add_argument("--verify", default=None, help="responder citation check: off, lexical or model")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label", default="", help="added to the results file name")
    args = ap.parse_args()

    base = load_settings()
    ok, reason = OllamaReasoner.available(base.ollama_model, base.ollama_url)
    judge = OllamaJudge(base.ollama_model, base.ollama_url) if ok else None
    print(f"judge: {judge.version if judge else 'none (' + reason + ')'}")

    judge_report = check_judge(judge) if judge else None
    if args.judge_only:
        return 0

    data = json.loads(QUALITY_CASES.read_text(encoding="utf-8"))
    cases = data["cases"][: args.limit or None]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        overrides = {"offline": True, "llm_mode": args.llm, "db_path": str(Path(tmp) / "quality.sqlite")}
        if args.verify:
            overrides["verify"] = args.verify
        settings = load_settings(**overrides)
        agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
        print(f"reasoner: {agent.reasoner_label} | verify: {getattr(settings, 'verify', 'off')}")
        for i, case in enumerate(cases):
            row = run_case(agent, case, f"quality-{i}")
            if judge:
                judge_case(judge, row)
            flag = ""
            if judge:
                flag = "ok" if row["faithful"] and row["relevant"] else "FAIL"
            print(f"  [{i + 1:2}/{len(cases)}] {flag:4} {row['id']:16} claims={len(row['claims'])} {row['seconds']}s")
            rows.append(row)
        agent.checkpointer.conn.close()

    summary = summarize(rows, judged=judge is not None)
    print(f"\nquality cases v{data['version']} | reasoner: {agent.reasoner_label} | verify: {getattr(settings, 'verify', 'off')}")
    for key, value in summary.items():
        print(f"  {key:18} {value}")
    if judge:
        for r in rows:
            for c in r["claims"]:
                if c["judge"] != "supported":
                    print(f"  UNSUPPORTED {r['id']}: {c['text']}  (cites {c['cited']}, lexical {c['lexical']})")
            if not r["relevant"]:
                print(f"  NOT RELEVANT {r['id']}: {r['relevance_reason']}")

    for r in rows:
        r.pop("_check_sources", None)
        for c in r["claims"]:
            c["sources"] = [s["url"] for s in c.pop("_sources")]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"quality-{args.llm}-{getattr(settings, 'verify', 'off')}{'-' + args.label if args.label else ''}-{stamp}.json"
    out = RESULTS_DIR / name
    out.write_text(
        json.dumps(
            {
                "cases_version": data["version"],
                "reasoner": agent.reasoner_label,
                "model": settings.ollama_model if args.llm == "ollama" else None,
                "verify": getattr(settings, "verify", "off"),
                "judge": judge.version if judge else None,
                "judge_check": judge_report and {k: judge_report[k] for k in ("agree", "total")},
                "summary": summary,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
