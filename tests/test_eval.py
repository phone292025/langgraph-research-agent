"""The eval scripts' own scoring, checked offline with scripted answers and a fake judge."""

from __future__ import annotations

import json

import pytest

from eval import quality
from eval.run_eval import eval_answer_sources, eval_retrieval
from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.grounding import SupportVerdict, RelevanceVerdict
from research_agent.tools import ToolRegistry
from tests.test_agent import ScriptedReasoner


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(llm_mode="heuristic", offline=True, retrieval="bm25", verify="off", db_path=str(tmp_path / "cp.sqlite"))


class KeywordJudge:
    """Rejects claims about wind turbines; everything else is supported and relevant."""

    version = "test"

    def supports(self, claim, sources):
        return SupportVerdict(reason="test", verdict="not_supported" if "wind" in claim else "supported")

    def relevant(self, question, answer):
        return RelevanceVerdict(reason="test", verdict="relevant")


def scored(settings: Settings, answer: str) -> dict:
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], [answer]), checkpointer=open_checkpointer(settings.db_path))
    row = quality.run_case(agent, {"id": "x", "ask": "What is LangGraph?", "expect_docs": ["langgraph.md"]}, "t")
    quality.judge_case(KeywordJudge(), row)
    return row


def test_an_uncited_false_sentence_makes_the_answer_unfaithful(settings):
    # The responder strips the invented [999]; the sentence must still be scored.
    row = scored(settings, "LangGraph runs exclusively on wind turbines [999].")
    assert [c["text"] for c in row["claims"]] == ["LangGraph runs exclusively on wind turbines."]
    assert row["faithful"] is False
    assert quality.summarize([row], judged=False)["citation_coverage"] == "0/1"


def test_an_answer_that_only_abstains_is_not_counted_as_faithful(settings):
    row = scored(settings, "The sources don't say how LangGraph is licensed.")
    assert row["claims"] == [] and row["abstentions"] == 1
    assert row["faithful"] is None
    assert quality.summarize([row], judged=False)["citation_coverage"] == "-"


def test_responder_notes_are_not_scored_as_claims(settings):
    row = scored(settings, "A checkpointer saves state after every node [1].")
    assert len(row["claims"]) == 1 and row["faithful"] is True


def test_first_citation_metric_uses_reading_order_and_counts_missing_citations(settings):
    answers = [
        "More detail [2]. The definition [1].",
        "The definition [1]. More detail [2].",
        "No citation.",
    ]
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], answers))
    case = {"id": "x", "ask": "What is LangGraph?", "expect_docs": ["langgraph.md#what-langgraph-is"]}
    try:
        rows = [quality.run_case(agent, case, str(i)) for i in range(3)]
        summary = quality.summarize(rows, judged=False)
        assert summary["cited_expected"] == "2/3"
        assert summary["first_citation_expected"] == "1/3"
    finally:
        agent.checkpointer.conn.close()


def test_a_failed_search_never_passes_a_no_match_case(tmp_path):
    broken = Settings(offline=True, retrieval="bm25", fail_tools=("doc_search",), db_path=str(tmp_path / "cp.sqlite"))
    scores, failures = eval_retrieval([{"query": "sourdough starter", "expect_none": True}], ToolRegistry(broken), False)
    assert scores["none"] == [0, 1]
    assert "error" in failures[0]


def test_answer_eval_requires_a_citation_in_the_body(settings):
    cases = [{"query": "What is LangGraph?", "expect_doc": "langgraph.md#what-langgraph-is"}] * 2
    answers = ["LangGraph is a library.\n\nSources:\n[1] Notes", "LangGraph is a library [1]."]
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], answers))
    try:
        scores, failures = eval_answer_sources(cases, agent, False)
        assert scores == {"keyword": [1, 2]}
        assert len(failures) == 1
    finally:
        agent.checkpointer.conn.close()


def test_answer_eval_does_not_credit_an_outage_as_abstention(settings):
    agent = ResearchAgent(settings.with_overrides(fail_tools=frozenset({"doc_search"})))
    try:
        scores, failures = eval_answer_sources([{"query": "sourdough bread", "expect_none": True}], agent, False)
        assert scores == {"abstention": [0, 1]}
        assert "unavailable" in failures[0]
    finally:
        agent.checkpointer.conn.close()


def test_judge_only_fails_without_a_judge(monkeypatch):
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "test: no server")))
    assert quality.main(["--judge-only"]) == 1


def test_a_stopped_run_saves_finished_cases_and_resumes(monkeypatch, tmp_path):
    # main() reads RA_* settings; keep this machine's .env (an extra PDF, embeddings) out of it.
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_VERIFY", "auto")  # a model check here would call a real Ollama server
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "test: no server")))
    real_run_case = quality.run_case
    calls = []

    def flaky(agent, case, thread):
        calls.append(case["id"])
        if len(calls) == 2:
            raise TimeoutError("judge timed out")
        return real_run_case(agent, case, thread)

    monkeypatch.setattr(quality, "run_case", flaky)
    with pytest.raises(TimeoutError):
        quality.main(["--llm", "heuristic", "--limit", "3"])
    [partial] = tmp_path.glob("*.partial.jsonl")
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 2, "header plus the one finished case"

    assert quality.main(["--resume", str(partial)]) == 0
    first, failed, *resumed = calls
    assert resumed[0] == failed and len(resumed) == 2, "the resumed run starts at the case that failed"
    [result] = tmp_path.glob("*.json")
    assert [r["id"] for r in json.loads(result.read_text(encoding="utf-8"))["rows"]] == [first, *resumed]
    assert not partial.exists()


def test_resume_rejects_wrong_filename_without_changing_input(tmp_path, monkeypatch):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    source = tmp_path / "important.json"
    data = json.dumps({"llm": "heuristic", "verify_arg": "off", "limit": 1, "label": ""})
    source.write_text(data)
    with pytest.raises(SystemExit) as exc:
        quality.main(["--resume", str(source)])
    assert exc.value.code == 2
    assert source.read_text() == data


def test_resume_rejects_existing_final_output(tmp_path):
    partial = tmp_path / "run.partial.jsonl"
    partial.write_text('{"llm": "heuristic"}')
    final = tmp_path / "run.json"
    final.write_text("keep")
    with pytest.raises(ValueError, match="already exist"):
        quality.load_partial(partial)
    assert final.read_text() == "keep"


def test_eval_does_not_pass_a_requested_model_run_on_a_fallback(tmp_path, monkeypatch):
    from eval import run_eval
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr("sys.argv", ["run_eval", "--llm", "ollama"])
    monkeypatch.setattr(run_eval, "CASES", tmp_path / "cases.json")
    run_eval.CASES.write_text(json.dumps({"version": 1, "retrieval": [], "conversations": []}))
    assert run_eval.main() != 0


def test_quality_model_run_refuses_silent_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    assert quality.main(["--llm", "ollama", "--limit", "1"]) != 0
    assert not list(tmp_path.glob("*.json"))


def test_judge_only_signals_disagreement(monkeypatch):
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (True, "ok")))
    monkeypatch.setattr(quality, "check_judge", lambda judge: {"agree": 19, "total": 20})
    assert quality.main(["--judge-only"]) != 0
