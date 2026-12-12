"""Tests for the citation check in research_agent/grounding.py and the responder."""

from __future__ import annotations

import json

import pytest

from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.grounding import (
    SUPPORT_SCHEMA,
    OllamaJudge,
    SupportVerdict,
    check_citations,
    is_assertion,
    lexical_support,
    split_claims,
    split_sentences,
    unsupported_numbers,
)
from research_agent.ollama_http import SESSION
from research_agent.reasoners import AnswerContext, HeuristicReasoner
from tests.test_agent import ScriptedReasoner
from tests.test_ollama import FakeOllama, chat_reply


def src(i: int, snippet: str, title: str = "Notes") -> dict:
    return {"id": i, "title": title, "url": f"kb.md#{i}", "snippet": snippet, "tool": "doc_search", "query": "q", "turn": 1}


CHECKPOINTS = src(1, "A checkpointer saves a snapshot of the state after every node. SqliteSaver writes them to a SQLite file.")
RECURSION = src(2, "Each run has a recursion limit, 25 by default, that stops runaway loops by raising GraphRecursionError.")
MES = src(3, "A manufacturing execution system records scrap, downtime and quality checks on the shop floor.")
SOURCES = {s["id"]: s for s in (CHECKPOINTS, RECURSION, MES)}


def test_hybrid_summary_leads_with_top_result_and_skips_redundant_sections():
    overview = src(1, "Orchid is a library for recording temperature.", "Orchid: Introduction")
    setup = src(2, "The installer is used for the desktop version.", "Orchid: Setup")
    history = src(3, "A group of students started the project.", "Orchid: History")
    ctx = AnswerContext(
        question="What is Orchid used for?", history=[], topic="Orchid", route="research",
        evidence=[overview, setup, history], semantic_source_id=1,
    )
    claims = split_claims(HeuristicReasoner().answer(ctx))
    assert [c.cited for c in claims] == [[1]]


def test_hybrid_summary_keeps_a_second_section_that_answers_another_part():
    overview = src(1, "Orchid is a library for recording temperature.", "Orchid: Overview")
    storage = src(2, "Readings are saved to a CSV file.", "Orchid: Storage")
    ctx = AnswerContext(
        question="Explain Orchid and its storage", history=[], topic="Orchid", route="research",
        evidence=[overview, storage], semantic_source_id=1,
    )
    claims = split_claims(HeuristicReasoner().answer(ctx))
    assert [c.cited for c in claims] == [[1], [2]]


def test_a_lowercase_word_after_a_full_stop_continues_the_sentence():
    # "et al." ends in a full stop, and a model wrote the citation at the end of the sentence.
    [claim] = split_sentences("The algorithm was developed by Robertson et al. in the 1980s [3].")
    assert claim.text == "The algorithm was developed by Robertson et al. in the 1980s."
    assert claim.cited == [3]
    # A closing quote still ends a sentence when a capital letter follows.
    first, second = split_sentences('It offers three modes: "updates," "values," and "messages." The graph streams [1].')
    assert first.text.endswith('"messages."') and second.cited == [1]

def test_split_claims_keeps_citations_with_their_sentence():
    answer = (
        "LangGraph saves state after every node [1]. It stops loops after 25 steps. [2]\n"
        "- **Reducers** append to lists [1][3].\n"
        "- This line cites nothing.\n\n"
        "Sources:\n[1] Notes - kb.md#1"
    )
    claims = split_claims(answer)
    assert [c.cited for c in claims] == [[1], [2], [1, 3]]
    assert claims[1].text == "It stops loops after 25 steps."
    assert claims[2].text == "Reducers append to lists."


def test_wrapped_citation_stays_with_its_claim_and_next_line_keeps_its_own():
    text = "The graph runs on wind turbines.\n[1]\n[3] An MES records scrap."
    checked, changes = check_citations(text, SOURCES, list(SOURCES.values()), judge=WindJudge())
    assert checked == "[3] An MES records scrap."
    assert changes[0]["cited"] == [1]


def test_abstentions_and_retry_hints_are_not_claims():
    assert not is_assertion("I couldn't find sources that answer the question.")
    assert not is_assertion("Try rephrasing the question or check your network connection.")
    assert not is_assertion("What does the checkpointer store?")
    assert is_assertion("Try-except blocks catch the error inside the tool.")
    assert is_assertion("SqliteSaver writes snapshots to a SQLite file.")


def test_lexical_support_counts_shared_content_words():
    assert lexical_support("SqliteSaver writes snapshots to a SQLite file", [CHECKPOINTS]) > 0.8
    assert lexical_support("An MES handles payroll for factory workers", [CHECKPOINTS]) == 0.0


def test_supported_citation_is_kept():
    text = "A checkpointer saves a snapshot of the state after every node [1]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == text
    assert checks == []


def test_citation_to_the_wrong_source_moves_to_the_right_one():
    # The model cited [1] for a fact that is in [2].
    text = "Each run stops runaway loops by raising GraphRecursionError [1]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "Each run stops runaway loops by raising GraphRecursionError [2]."
    assert checks[0]["action"] == "moved"


def test_claim_no_source_supports_loses_its_citation():
    text = "LangGraph has a steep learning curve and limited documentation [1]. The MES records scrap [3]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "LangGraph has a steep learning curve and limited documentation. The MES records scrap [3]."
    assert [c["action"] for c in checks] == ["removed"]


def test_one_bad_citation_of_two_is_dropped():
    text = "SqliteSaver writes each snapshot to a SQLite file [1][3]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "SqliteSaver writes each snapshot to a SQLite file [1]."
    assert checks[0]["action"] == "dropped"


class ContradictionJudge:
    """Says 'not supported' for any claim containing 50, like the default-limit contradiction."""

    def supports(self, claim, sources):
        verdict = "not_supported" if "50" in claim else "supported"
        return SupportVerdict(reason="test", verdict=verdict)


def test_a_changed_number_fails_the_word_overlap_test():
    # Every word but the number matches the source, which says 25.
    text = "Each run has a recursion limit, 50 by default, that stops runaway loops [2]."
    assert lexical_support(text, [RECURSION]) >= 0.4
    assert unsupported_numbers(text, [RECURSION]) == {"50"}
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert "[2]" not in new
    assert checks[0]["action"] == "removed"


def test_numbers_spelled_out_or_inside_names_are_not_mismatches():
    three = src(4, "The graph has three nodes and runs on qwen3:8b.")
    assert unsupported_numbers("The graph has 3 nodes.", [three]) == set()
    assert unsupported_numbers("It runs on qwen3:8b.", [three]) == set()
    assert unsupported_numbers("The graph has 4 nodes.", [three]) == {"4"}


def test_judge_deletes_a_contradiction_that_shares_the_sources_words():
    text = "Each run has a recursion limit, 50 by default, that stops runaway loops [2]. The MES records scrap [3]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=ContradictionJudge())
    assert new == "The MES records scrap [3]."
    assert checks[0]["action"] == "deleted"


class WindJudge:
    """Rejects anything about wind turbines, accepts the rest."""

    def __init__(self):
        self.claims = []

    def supports(self, claim, sources):
        self.claims.append(claim)
        return SupportVerdict(reason="test", verdict="not_supported" if "wind" in claim else "supported")


def test_judge_checks_uncited_sentences_and_deletes_unsupported_ones():
    text = (
        "Here is what the sources say:\n"
        "- LangGraph runs exclusively on wind turbines.\n"
        "- A checkpointer saves state after every node [1].\n"
        "The sources don't say how fast SqliteSaver is."
    )
    judge = WindJudge()
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=judge)
    assert new == (
        "Here is what the sources say:\n"
        "- A checkpointer saves state after every node [1].\n"
        "The sources don't say how fast SqliteSaver is."
    )
    assert [c["action"] for c in checks] == ["deleted"]
    assert not any("sources say" in c or "don't say" in c for c in judge.claims), "lead-ins and abstentions aren't judged"


def test_lexical_mode_leaves_uncited_sentences_alone():
    text = "LangGraph runs exclusively on wind turbines."
    assert check_citations(text, SOURCES, list(SOURCES.values())) == (text, [])


def test_model_restores_missing_citation_only_after_checking_that_source():
    text = "SqliteSaver writes snapshots to a SQLite file."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=WindJudge())
    assert new == "SqliteSaver writes snapshots to a SQLite file [1]."
    assert checks[0]["action"] == "added" and checks[0]["kept"] == [1]

    class JointSupport:
        def supports(self, claim, sources):
            return SupportVerdict(reason="needs both", verdict="supported" if len(sources) > 1 else "not_supported")

    assert check_citations(text, SOURCES, list(SOURCES.values()), judge=JointSupport()) == (text, [])


def test_model_can_cite_two_complementary_passages_for_a_comparison():
    erp = src(1, "ERP covers finance and purchasing.")
    mes = src(2, "MES records production and downtime.")
    other = src(3, "WMS handles shipping.")
    evidence = [other, erp, mes]
    text = "ERP covers finance while MES records production and downtime."
    new, checks = check_citations(text, {s["id"]: s for s in evidence}, evidence, judge=WindJudge())
    assert new == "ERP covers finance while MES records production and downtime [1][2]."
    assert checks[0]["kept"] == [1, 2]


def test_judge_checks_sentences_in_parallel_and_keeps_their_order():
    import threading
    import time

    class SlowJudge(WindJudge):
        def __init__(self):
            super().__init__()
            self.active = self.peak = 0
            self.lock = threading.Lock()

        def supports(self, claim, sources):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            # The first sentence answers last, so the output order can't come from finish order.
            time.sleep(0.2 if "SqliteSaver" in claim else 0.05)
            with self.lock:
                self.active -= 1
            return super().supports(claim, sources)

    judge = SlowJudge()
    text = (
        "SqliteSaver writes snapshots to a SQLite file [1]. "
        "LangGraph runs exclusively on wind turbines [1]. "
        "The recursion limit is 25 by default [2]."
    )
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=judge)
    assert judge.peak > 1
    assert new == "SqliteSaver writes snapshots to a SQLite file [1]. The recursion limit is 25 by default [2]."
    assert [c["action"] for c in checks] == ["deleted"]

def test_judge_checks_a_sentence_with_citations_after_an_ellipsis():
    text = "The engine runs on wind turbines... [1] SqliteSaver writes snapshots to a SQLite file [1]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=WindJudge())
    assert new == "SqliteSaver writes snapshots to a SQLite file [1]."
    assert checks[0]["claim"] == "The engine runs on wind turbines..."


def test_judge_checks_a_quoted_sentence_separately_from_the_next_claim():
    text = 'Dr. A. Lee writes “SQLite saves snapshots.” [1] wind turbines power the engine [1].'
    judge = WindJudge()
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=judge)
    assert new == 'Dr. A. Lee writes “SQLite saves snapshots.” [1]'
    assert set(judge.claims) == {'Dr. A. Lee writes “SQLite saves snapshots.”', "wind turbines power the engine."}
    assert checks[0]["action"] == "deleted"

def test_an_invented_citation_number_fails_like_an_unsupported_one():
    new, checks = check_citations("LangGraph runs exclusively on wind turbines [999].", SOURCES, list(SOURCES.values()))
    assert new == "LangGraph runs exclusively on wind turbines."
    assert checks[0]["action"] == "removed" and checks[0]["invented"] == [999]

    new, checks = check_citations("SqliteSaver writes snapshots to a SQLite file [1][999].", SOURCES, list(SOURCES.values()))
    assert new == "SqliteSaver writes snapshots to a SQLite file [1]."
    assert checks[0]["action"] == "dropped"


class ParaphraseJudge:
    """Accepts a rewording of the checkpoint source, as the local model did in the eval."""

    def supports(self, claim, sources):
        ok = "survives" in claim and any(s["id"] == 1 for s in sources)
        return SupportVerdict(reason="test", verdict="supported" if ok else "not_supported")


def test_judge_keeps_a_paraphrase_the_word_count_rejects():
    text = "Progress survives because each step is stored [1]."
    assert "[1]" not in check_citations(text, SOURCES, list(SOURCES.values()))[0], "too few shared words"
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=ParaphraseJudge())
    assert new == text
    assert checks == []


def test_verified_paraphrase_gets_the_only_available_source():
    text = "Progress survives because each step is stored."
    new, checks = check_citations(text, SOURCES, [CHECKPOINTS], judge=ParaphraseJudge())
    assert new == "Progress survives because each step is stored [1]."
    assert checks[0]["action"] == "added"


# ----------------------------------------------------------------------- through the graph


@pytest.fixture
def settings(tmp_path) -> Settings:
    # BM25 only, so results don't depend on whether this machine has an embedding model.
    return Settings(llm_mode="heuristic", offline=True, retrieval="bm25", db_path=str(tmp_path / "cp.sqlite"))


def ask_scripted(settings: Settings, answer: str) -> dict:
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], [answer]), checkpointer=open_checkpointer(settings.db_path))
    return agent.ask("t", "What is LangGraph?")


def test_responder_removes_an_unsupported_citation_and_says_so(settings):
    state = ask_scripted(settings, "LangGraph has a steep learning curve and poor documentation [1].")
    assert "[1]" not in state["answer"]
    assert "removed those citations" in state["answer"]
    assert "Sources:" not in state["answer"], "nothing cited is left, so nothing is listed"
    assert state["citation_checks"][0]["action"] == "removed"


def test_responder_flags_a_sentence_whose_citation_was_invented(settings):
    state = ask_scripted(settings, "LangGraph runs exclusively on wind turbines [999].")
    assert "[999]" not in state["answer"]
    assert "removed those citations" in state["answer"]


def test_responder_check_can_be_turned_off(settings):
    state = ask_scripted(settings.with_overrides(verify="off"), "LangGraph has a steep learning curve [1].")
    assert "[1]" in state["answer"]
    assert state["citation_checks"] == []


def test_heuristic_answers_pass_the_check_unchanged(settings):
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    state = agent.ask("t", "What is LangGraph?")
    assert state["citation_checks"] == []
    assert "Sources:" in state["answer"]


def test_extractive_summary_cites_each_sentence_in_a_semantic_passage():
    source = src(
        7,
        'Dr. A. Lee wrote “A snapshot saves the graph state.”[99] The engine keeps older snapshots, e.g. for recovery. '
        'It resumes from the latest snapshot...',
        title="Persistence",
    )
    ctx = AnswerContext(
        question="How does it resume?", history=[], topic="Persistence",
        route="research", evidence=[source], semantic_source_id=7,
    )
    answer = HeuristicReasoner().answer(ctx)
    assert 'Dr. A. Lee wrote “A snapshot saves the graph state.” [7] The engine keeps older snapshots, e.g. for recovery [7].' in answer
    assert "It resumes from the latest snapshot [7]..." in answer
    assert "[99]" not in answer
    assert [c.cited for c in split_claims(answer)] == [[7], [7], [7]]
    assert check_citations(answer, {7: source}, [source]) == (answer, [])


def test_extractive_comparison_cites_each_subjects_sentences():
    erp = src(5, "ERP records purchasing orders. It tracks the company finances.", "ERP")
    mes = src(8, "MES records production orders. It tracks downtime on the shop floor.", "MES")
    ctx = AnswerContext(
        question="Compare ERP and MES", history=[], topic="", route="research",
        evidence=[erp, mes], comparison=["ERP", "MES"],
    )
    answer = HeuristicReasoner().answer(ctx)
    assert [c.cited for c in split_claims(answer)] == [[5], [5], [8], [8]]
    assert check_citations(answer, {5: erp, 8: mes}, [erp, mes]) == (answer, [])


def test_judge_sends_a_pinned_request_with_the_claim_as_data(monkeypatch):
    server = FakeOllama([chat_reply(json.dumps({"reason": "The source says so.", "verdict": "supported"}))])
    monkeypatch.setattr(SESSION, "post", server.post)
    verdict = OllamaJudge("qwen3:8b", "http://localhost:11434").supports("SqliteSaver writes a file.", [CHECKPOINTS])
    assert verdict.verdict == "supported"
    body = server.posts[0]
    assert body["options"]["temperature"] == 0.0
    assert body["format"] == SUPPORT_SCHEMA
    assert "<claim>\nSqliteSaver writes a file.\n</claim>" in body["messages"][1]["content"]


def test_auto_check_uses_the_model_only_when_a_model_writes_the_answer(settings, monkeypatch):
    from research_agent.reasoners import OllamaReasoner

    auto = settings.with_overrides(verify="auto")
    assert ResearchAgent(auto, checkpointer=open_checkpointer(auto.db_path)).settings.verify == "lexical"
    model = OllamaReasoner("qwen3:8b", "http://localhost:11434")
    assert ResearchAgent(auto, reasoner=model, checkpointer=open_checkpointer(auto.db_path)).settings.verify == "model"


def test_draft_cannot_append_an_unchecked_source_list(settings):
    draft = "LangGraph is a stateful graph library [1].\n\nSources:\n[2] Wind turbines run every graph."
    state = ask_scripted(settings, draft)
    assert "Wind turbines" not in state["answer"]
    assert state["answer"].count("Sources:") == 1


def test_short_factual_claim_and_negative_claim_are_checked():
    assert is_assertion("LangGraph costs $5.")
    assert is_assertion("Storage is free.")
    assert is_assertion("Algolia does not support offline mode.")
    assert is_assertion("The graph does not include persistent memory.")
    assert not is_assertion("The sources do not include this information.")


@pytest.mark.parametrize("text", [
    "The evidence provided does not include specific information about licensing.",
    "The context does not mention the license.",
    "It doesn't say how LangGraph is licensed.",
])
def test_abstentions_about_the_evidence_are_not_claims(text):
    assert not is_assertion(text)


def test_a_two_word_label_is_not_a_claim_but_a_short_sentence_is():
    assert not is_assertion("Thread IDs")
    assert is_assertion("Storage is free.")
    assert is_assertion("It does not include persistent memory.")

def test_code_identifier_keeps_underscores_in_claims():
    claim, = split_claims("Use `add_conditional_edges` in the **graph** [2].")
    assert claim.text == "Use add_conditional_edges in the graph."


def test_grouped_citations_cannot_hide_invented_sources(settings):
    state = ask_scripted(settings.with_overrides(verify="off"),
                         "LangGraph builds stateful applications [1, 999].")
    assert "999" not in state["answer"]
    assert "[1]" in state["answer"] and "Sources:" in state["answer"]


def test_summary_keeps_a_distinct_document_after_two_pages_from_one_book():
    pages = [
        dict(src(1, "Install a monitor to track the current task."), url="book.pdf#page=11"),
        dict(src(2, "The monitor shows the current task id."), url="book.pdf#page=12"),
        dict(src(3, "The task monitor streams live progress updates."), url="guide.md#monitor"),
    ]
    ctx = AnswerContext(question="How can I monitor the current task?", history=[], topic="task",
                        route="research", evidence=pages, semantic_source_id=2)
    assert "live progress updates [3]" in HeuristicReasoner().answer(ctx)


def test_summary_prefers_new_query_terms_and_keeps_short_facts():
    source = src(1, "The budget is reviewed annually. Budget reviews happen every spring. Cost is $80.")
    ctx = AnswerContext(question="Budget and cost?", history=[], topic="budget", route="research", evidence=[source])
    answer = HeuristicReasoner().answer(ctx)
    assert "Cost is $80 [1]." in answer
    assert "budget is reviewed annually" in answer


@pytest.mark.parametrize("heading", ["Sources:", "**Sources:**", "### Sources", "References:"])
def test_model_source_section_is_replaced_even_without_blank_line(settings, heading):
    draft = f"LangGraph builds stateful applications [1].\n{heading}\n[1] Bogus URL"
    state = ask_scripted(settings.with_overrides(verify="off"), draft)
    assert "Bogus URL" not in state["answer"]
    assert state["answer"].count("Sources:") == 1
