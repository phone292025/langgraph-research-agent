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
| planner | question, history, topic, known sources, last round's gaps and failed tools | route, plan (list of `{tool, query}`), topic |
| researcher | plan | new sources (stable citation ids), tool log, errors, gaps |
| evaluator | sources found this turn, topic, gaps, round number | `replan` or `respond`, and the subject as a gap when no source mentions it |
| responder | question, history, this turn's evidence (or all sources for a recap) | answer with citations, appended to `messages` |

The state has two parts. Thread memory (`messages`, `sources`, `topic`) grows across turns. Per-turn fields, such as `plan`, `iteration`, `gaps`, `errors` and `tool_log`, are reset by the input of each new question. Only `messages` uses a reducer (`operator.add`). The researcher returns the full `sources` list, because it has to deduplicate by URL and keep citation numbers stable, and an append-only reducer can't deduplicate.

## Design decisions and trade-offs

**Plan, execute, check, instead of a ReAct loop.** A ReAct agent picks one tool call at a time, which is flexible but hard to predict and test. Here the planner writes a round's tool calls at once, plain code runs them, and an evaluator decides whether to loop. Each node is testable alone and model calls are bounded (one plan per round plus one answer). The cost: the researcher can't change course mid-round. The evaluator loop recovers some of that.

**A deterministic evaluator.** It counts sources and gaps instead of asking a model "is this enough?", so it is free and testable. It counts only sources that share a word with the topic or question, which rejects pages about something else entirely, but it can't tell a page that covers the subject from one that mentions it in passing.

**Reasoners behind one interface.** `OllamaReasoner` and `HeuristicReasoner` both implement `plan()` and `answer()`, and the graph doesn't know which one it has. The agent uses a local Ollama model when one is running, and the rule-based heuristic otherwise. The heuristic needs nothing installed, keeps the tests deterministic, and is the fallback whenever a model call fails or returns an invalid plan.

**A local model.** I developed against `qwen3:8b` on a laptop RTX 5070 (8 GB, 100% on GPU). It is free and keeps every prompt on the machine. With the model loaded, a plan takes 4 to 6 seconds, an answer 6 to 9, and a research turn 10 to 21 seconds including tool calls. Loading the model the first time took 79 seconds. The trade-off is quality: an 8B model follows instructions less reliably than a large hosted model, so code checks its output (below).

**Structured output for the plan.** The planner returns a Pydantic `PlanDecision`, and Ollama gets its JSON schema in the `format` field, which constrains generation to valid JSON. Tool names are a `Literal`, so the model can't name a tool that doesn't exist, and the planner node still checks every step against the registry.

**Code checks what models get wrong.** The real local model made mistakes no fake server showed. Each fix is a deterministic check with a regression test:

- It returned `action: "answer"` while listing searches, then answered "no information". A plan with searches is now researched unless the question is a recap.
- It planned a web search for "hi". Greetings and thanks now skip the tools and get a fixed reply.
- It reused citation numbers from earlier answers. Citations may now point at any source the thread retrieved, numbers matching none are deleted, and only cited sources are listed.
- It skipped the instruction to mention tool outages, so the responder appends that note itself.
- It listed sources vaguely, so code lists them. That's bookkeeping, not reasoning.
- For "What is LangGraph?" it planned only a Wikipedia search. Wikipedia has no LangGraph page, so it returned LangChain, the DOT language and unsolved maths problems, and the evaluator counted 3 sources and moved on. The first round now always searches local documents, the evaluator counts only sources that mention the subject, and the responder leaves the others out.
- It answered a follow-up ("How do you evaluate it?") from earlier sources that didn't cover it. Only greetings and questions about the conversation now skip research; anything else uses the offline planner's searches if the model planned none.

**Tools return errors as data.** `ToolRegistry.run` never raises. A failed call becomes `ok=False`, the researcher tries the tool's fallbacks in order (a failed web tool tries the other web tool, then local documents), and the error goes into the state. A flaky API never crashes a turn or loses the saved conversation.

**BM25, not embeddings, for local documents.** It needs no model or vector database, indexes a 535-page book in about 3 seconds, and is easy to debug, but misses paraphrases. **SQLite** saves state with no server; Postgres would suit concurrent users.

**Untrusted text.** Web snippets reach the responder prompt and could carry prompt injection. The prompt marks evidence as data inside `<evidence>` tags, and every tool is read-only, so the worst outcome is a misleading answer, not an action.

## Evaluation

`eval/run_eval.py` scores two components separately with exact checks. Retrieval: does `doc_search` return the expected section in its top 3 (15 cases, plus 3 more when the book is indexed). Conversation: does each turn take the expected route, cover every subject in its plan, cite only sources it retrieved, skip research for small talk, and fail gracefully (8 turns). Both the heuristic and `qwen3:8b` score 15/15 on retrieval (18/18 with the book indexed) and 8/8 on conversation. The book isn't in the repo, so a fresh clone runs the 15 knowledge-base cases.

Version 1 failed `qwen3:8b` on 2 turns, and both failures were the eval's fault: it required the heuristic planner's exact step count, and expected a search for a nonsense question that the model rightly called nonsense. Version 2 checks behaviour any reasoner should show. Version 3, the current one, adds a turn that says "hi" and checks that the agent replies without researching or citing, after the model planned a web search for a greeting.

These cases check behaviour and catch regressions. They don't measure answer quality, and the local model has a quality problem they miss: asked for LangGraph's limitations, it wrote plausible general claims and cited a source that doesn't make them. Catching that needs a faithfulness judge.

## What I'd improve with more time

1. **An answer-quality eval**: 50 to 100 real questions, a rubric (faithful, relevant, correctly cited), a pinned AI judge and hand spot checks. The local model's unsupported citation is its first test case.
2. **Hybrid retrieval**: embeddings next to BM25, merged and reranked.
3. **A model-based evaluator** that judges relevance and coverage, not counts.
4. **Parallel tool calls** with LangGraph's `Send`.
5. **Summarizing old turns** instead of passing the last 8 messages.
6. **Fetching full pages** for the best web results instead of using snippets.
7. **Human in the loop** with `interrupt()` to approve or edit the plan.

## A challenge and how I solved it

I indexed a 535-page AI engineering book for `doc_search`, one chunk per page. Queries the book covers at length, like "retrieval augmented generation", never returned a page from it, only the short knowledge-base sections.

The cause was BM25's length normalization. A book page averages 330 words and a knowledge-base section 53, and BM25 scales term frequency down for longer documents. A short section with one mention outranked a page about the topic.

I split each page into passages of at most 180 words and returned only the best passage per page, so one page can't fill every slot. I also added a small stemmer so "evaluate" matches "evaluation", and skipped contents and index pages, which match every query. Now "hallucination" returns pages 131, 134 and 135, "AI judges" returns the "Why AI as a Judge?" and "Limitations of AI as a Judge" pages, and all 15 knowledge-base cases still pass. The stemmer caused a bug of its own: retry queries went to the web stemmed ("langgraph compar plain"). Query building now uses whole words, and a test checks it.
