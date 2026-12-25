# Research assistant agent: write-up

## Architecture

```mermaid
graph TD
    START([start]) --> planner
    planner -. "route = research" .-> researcher
    planner -. "route = answer<br/>(recap, sources so far)" .-> responder
    researcher --> evaluator
    evaluator -. "no sources, or gaps with < 3 sources<br/>and rounds left" .-> planner
    evaluator -. "enough evidence<br/>or round cap reached" .-> responder
    responder --> END([end])

    researcher --- tools[["ToolRegistry<br/>web_search · wikipedia · doc_search"]]
    planner --- brain[["Reasoner<br/>local Ollama model · offline heuristic"]]
    responder --- brain
    END -. "state saved per thread_id" .- db[("SQLite checkpointer")]
```

Dotted arrows are conditional edges. The diagram matches `graph.get_graph().draw_mermaid()`, plus the tool, reasoner and storage boxes.

| Node | Reads | Writes |
| --- | --- | --- |
| planner | question, history, topic, saved subject, known sources, last round's gaps and failed tools | route, plan (list of `{tool, query}`), topic, subject |
| researcher | plan | runs the steps at the same time; new sources (stable citation ids), tool log with timings, errors, gaps |
| evaluator | sources found this turn, topic, gaps, round number | `replan` or `respond`, and the subject as a gap when no source mentions it |
| responder | question, history, this turn's evidence (or all sources for a recap) | answer with checked sentences and citations, appended to `messages`; what the check moved, removed or left out |

The state has two parts. Thread memory (`messages`, `sources`, `topic`, `subject`) grows across turns. Per-turn fields, such as `plan`, `iteration`, `gaps`, `errors` and `tool_log`, are reset by the input of each new question. Only `messages` uses a reducer (`operator.add`). The researcher returns the full `sources` list, because it has to deduplicate by web URL or local file and section and keep citation numbers stable, and an append-only reducer can't deduplicate.

## Design decisions and trade-offs

**Plan, execute, check, instead of a ReAct loop.** A ReAct agent picks one tool call at a time, which is flexible but hard to predict and test. Here the planner writes a round's tool calls at once, plain code runs them, and an evaluator decides whether to loop. Each node is testable alone and model calls are bounded: one plan per round, one answer, and with the model check up to three judge calls per sentence. The cost: the researcher can't change course mid-round. The evaluator loop recovers some of that.

**A deterministic evaluator.** The evaluator and responder use the same evidence filter. Normally a passage needs a word in common with the question or topic. For a direct local search, the best embedding match above the configured threshold also qualifies. The graph stores its citation number for one turn. That allows a paraphrase to reach the answer without letting a model's unrelated search override the filter. An embedding can still match a related passage that misses the point.

For comparisons the evaluator checks each subject separately. If a subject is missing, the next round tries fresh queries for it. If the search budget runs out, the responder identifies the gap and quotes the available evidence. A shared file title alone cannot establish that a section covers both subjects. The graph saves a named subject separately from the model's description of the topic. That lets the heuristic planner and evaluator agree on what "it" means after a change of subject or a restart.

A local citation stores a hash of the resolved path and uses the section anchor or PDF page to identify the passage. Display paths can grow when filenames collide. Reordering the configured files leaves each citation attached to the original file. Older checkpoints have only short paths, so the agent reuses an old citation when the URL, title and saved passage agree. Otherwise it assigns a new number. Each turn keeps the latest matching text separately from the original snippet.

**Reasoners behind one interface.** `OllamaReasoner` and `HeuristicReasoner` both implement `plan()` and `answer()`, and the graph doesn't know which one it has. The agent uses a local Ollama model when one is running, and the rule-based heuristic otherwise. The heuristic needs nothing installed, keeps the tests deterministic, and is the fallback whenever a model call fails or returns an invalid plan.

**A local model.** The default chat model is `qwen3:8b`. Ollama runs the planner, responder and verifier locally at temperature zero. The [quality results](README.md#answer-quality) measure turns on local documents with the models loaded. A cold start includes loading the model. An online turn also waits for the slowest web search and any fallbacks.

**Structured output for the plan.** The planner returns a Pydantic `PlanDecision`, and Ollama gets its JSON schema in the `format` field, which constrains generation to valid JSON. Tool names are a `Literal`, so the model can't name a tool that doesn't exist, and the planner node still checks every step against the registry.

**Code checks what models get wrong.** The real local model made mistakes no fake server showed. Each fix is a deterministic check with a regression test:

- It returned `action: "answer"` while listing searches, then answered "no information". A plan with searches is now researched unless the question is a recap.
- It planned a web search for "hi". Greetings and thanks now skip the tools and get a fixed reply.
- It reused citation numbers from earlier answers. Citations may now point at any source the thread retrieved, numbers matching none are deleted, and only cited sources are listed.
- It skipped the instruction to mention tool outages, so the responder appends that note itself.
- It listed sources vaguely, so code lists them. The list comes directly from saved citations.
- For "What is LangGraph?" it planned only a Wikipedia search. Wikipedia has no LangGraph page, so it returned LangChain, the DOT language and unsolved maths problems, and the evaluator counted 3 sources and moved on. The first round now always searches local documents, the evaluator counts only sources that mention the subject, and the responder leaves the others out.
- It answered a follow-up ("How do you evaluate it?") from earlier sources that didn't cover it. Only greetings and questions about the conversation now skip research; anything else uses the offline planner's searches if the model planned none.

**Tools return errors as data.** `ToolRegistry.run` never raises. A failed call becomes `ok=False`, the researcher tries the tool's fallbacks in order (a failed web tool tries the other web tool, then local documents), and the error goes into the state. A flaky API never crashes a turn or loses the saved conversation.

**BM25 plus embeddings for local documents.** BM25 needs no model and is easy to debug, but misses paraphrases. For example, "keep the chat going after the program is reopened" never found the checkpointer notes. When `nomic-embed-text` is pulled, `doc_search` also ranks chunks by embedding similarity and merges the two rankings with reciprocal rank fusion, which needs no score scaling because BM25 scores and cosines aren't comparable. NumPy scores the normalized vectors as a matrix. The on-disk JSON cache keeps document vectors across sessions and replaces its file atomically. The index also remembers 128 recent query vectors in memory. A minimum cosine of 0.6 filters weak semantic matches. If none qualifies and a short query contains only known terms, hybrid retrieval requires them to appear in one chunk. Without the embedding model, or if Ollama stops mid-session, `doc_search` falls back to BM25 and says so.

**SQLite** saves state with no server. A turn holds a file lock for its thread, so two windows on the same thread take turns instead of overwriting each other's history; a busier deployment could use Postgres.

**Citations are checked before the answer is shown.** The `lexical` check requires at least 40% of the sentence's content words and every standalone number written in digits to appear in the cited source. A failing citation moves to a source that shares at least half the words and supports the numbers, or the responder removes the citation. The `model` check asks the local model whether the cited sources support each sentence. For uncited claims, it can add citations to one or two passages after verifying them together. If only the broader evidence supports the claim, it stays uncited. Unsupported claims are deleted.

A single parser handles citation groups, ranges, wrapped references and application footers for the verifier, source lists and evals. It ignores citation-only drafts. An unsupported assertion can hide in a sentence such as "The sources don't say, but it's Canberra." The verifier therefore skips only narrowly defined abstentions, recognized lead-ins, application notes and standalone questions. If verification fails, the responder discards the draft and checks an extractive summary lexically. `RA_VERIFY=auto` selects the model check for Ollama and the lexical check for the heuristic.

**The prompt affects what the verifier has to do.** In a run with checking off, the earlier prompt produced 24 faithful answers out of 40 scored. All 16 failures included an unsupported statement about information the sources supposedly lacked. For example, an answer defining RAG went on to deny that the evidence discussed hybrid retrieval, even though a retrieved passage discussed it. The revised prompt tells the model to stop once it has answered and to name missing information only for an explicit unanswered part of a multi-part question. It also explains how to interpret short search phrases. The rerun used temperature zero for the answer as well as the planner, so the change in scores cannot be attributed to the wording alone.

**Parallel searches with a thread pool.** A round's searches don't depend on each other, so the researcher runs them in a thread pool and merges results in plan order, which keeps citation numbers stable. LangGraph's `Send` would show each search as its own node in the trace, but every search would then write into shared state through a reducer, and the citation numbering would need a separate merge node. The thread pool gets the same speed-up inside one node.

**Measure before speeding up.** Profiling exposed a connection delay on Windows when `localhost` tried IPv6 before reaching the IPv4 Ollama listener. The default is now `127.0.0.1` and a shared HTTP session reuses connections. The verifier checks independent sentences concurrently with up to four workers and restores their original order. Each search index can reuse 128 recent query embeddings. The benchmark separates the first pass, including calls to Ollama, from warm ranking.

**Untrusted text.** Web pages and documents can carry instructions. The prompt marks evidence as data, and the tools are read-only. These safeguards cannot guarantee that a model will ignore malicious text. Web searches can also disclose terms from the question or conversation to external providers. Use `--offline` with a local Ollama address for sensitive material.

## Evaluation

There are two evals: one checks behaviour with exact rules, the other judges answer quality with a model.

`eval/run_eval.py` scores retrieval and conversation separately, so a failure points at the step that caused it. Retrieval has 15 keyword cases, 12 paraphrased questions that share few words with the section they need, and 3 questions about nothing in the documents, which must return nothing. Conversation runs 8 turns and checks that each takes the expected route, covers every subject in its plan, cites only sources it retrieved, skips research for small talk and fails gracefully. With BM25 alone, retrieval finds 15 of 15 keyword cases but only 6 of 12 paraphrases. With embeddings added it finds all 12, and still returns nothing for the 3 unrelated questions. Both reasoners pass all 8 conversation turns.

The eval went through four versions. Version 1 failed `qwen3:8b` on 2 turns, and both failures were the eval's fault: it required the heuristic planner's exact step count, and expected a search for a nonsense question that the model rightly called nonsense. Version 2 checks behaviour any reasoner should show. Version 3 adds the "hi" turn, after the model planned a web search for a greeting. Version 4 adds the paraphrase and no-match cases, which BM25 alone fails, so the eval now shows what embeddings are for.

`eval/quality.py` asks 44 questions, including four outside the notes. It checks cited claims against their sources and uncited claims against everything retrieved on that turn. A faithful answer has at least one claim and every claim passes. The timed turn includes verification and excludes both the setup questions and the separate judge calls.

The same model writes, verifies and judges the model responses. The hand labels cover only 20 examples, and the quality cases informed the wording of the prompt. These are regression checks. A high score can still hide a vague answer, an omitted fact or a mistake the model makes consistently.

## What I'd improve with more time

Done since the first version: the answer-quality eval, hybrid retrieval, the citation check with numbers and the model judge, parallel searches, a per-thread lock and a model check fast enough to leave on (above).

1. **A different judge.** The judge is the same 8B model that writes and checks the answers, so the `model` row partly measures self-agreement. A larger model from another family, checked against a few hundred human labels instead of 20, would make the faithfulness score worth more.
2. **More eval questions from real use.** The 44 questions are a small, self-authored sample. A broader set could reveal failure modes the current cases miss.
3. **A reranker** after hybrid retrieval, to reorder the top candidates with a cross-encoder.
4. **A model-based evaluator** that judges relevance and coverage, not counts.
5. **Summarizing old turns** instead of passing the last 8 messages.
6. **Fetching full pages** for the best web results instead of using snippets.
7. **Human in the loop** with `interrupt()` to approve or edit the plan.

## A challenge and how I solved it

I indexed a 535-page AI engineering book for `doc_search`, one chunk per page. Queries the book covers at length, like "retrieval augmented generation", never returned a page from it, only the short knowledge-base sections.

The cause was BM25's length normalization. A book page averages 330 words and a knowledge-base section 53, and BM25 scales term frequency down for longer documents. A short section with one mention outranked a page about the topic.

I split each page into passages of about 180 words (a short last passage joins the one before it) and returned only the best passage per page, so one page can't fill every slot. I also added a small stemmer so "evaluate" matches "evaluation", and skipped contents and index pages, which match every query. The book is outside the repository, so the current results use the bundled notes only. The stemmer caused a bug of its own: retry queries went to the web stemmed ("langgraph compar plain"). Query building now uses whole words, and a test checks it.
