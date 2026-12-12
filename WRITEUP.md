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
| researcher | plan | runs the steps at the same time; new sources (stable citation ids), tool log with timings, errors, gaps |
| evaluator | sources found this turn, topic, gaps, round number | `replan` or `respond`, and the subject as a gap when no source mentions it |
| responder | question, history, this turn's evidence (or all sources for a recap) | answer with checked sentences and citations, appended to `messages`; what the check moved, removed or left out |

The state has two parts. Thread memory (`messages`, `sources`, `topic`) grows across turns. Per-turn fields, such as `plan`, `iteration`, `gaps`, `errors` and `tool_log`, are reset by the input of each new question. Only `messages` uses a reducer (`operator.add`). The researcher returns the full `sources` list, because it has to deduplicate by URL and keep citation numbers stable, and an append-only reducer can't deduplicate.

## Design decisions and trade-offs

**Plan, execute, check, instead of a ReAct loop.** A ReAct agent picks one tool call at a time, which is flexible but hard to predict and test. Here the planner writes a round's tool calls at once, plain code runs them, and an evaluator decides whether to loop. Each node is testable alone and model calls are bounded (one plan per round plus one answer). The cost: the researcher can't change course mid-round. The evaluator loop recovers some of that.

**A deterministic evaluator.** The evaluator and responder use the same evidence filter. Normally a passage needs a word in common with the question or topic. For a direct local search, the best embedding match above the configured threshold also qualifies. The graph stores its citation number for one turn. That allows a paraphrase to reach the answer without letting a model's unrelated search override the filter. An embedding can still match a related passage that misses the point.

For comparisons the evaluator checks each subject separately. If a subject is missing, the next round tries fresh queries for it. If the search budget runs out, the responder identifies the gap and quotes the available evidence. A shared file title alone cannot establish that a section covers both subjects.

**Reasoners behind one interface.** `OllamaReasoner` and `HeuristicReasoner` both implement `plan()` and `answer()`, and the graph doesn't know which one it has. The agent uses a local Ollama model when one is running, and the rule-based heuristic otherwise. The heuristic needs nothing installed, keeps the tests deterministic, and is the fallback whenever a model call fails or returns an invalid plan.

**A local model.** I developed against `qwen3:8b` on a laptop RTX 5070 (8 GB, 100% on GPU). It is free and keeps every prompt on the machine. With the model loaded, a plan takes about 2 seconds, an answer about 4, and a research turn averages 4.5 seconds, or 8.4 with the citation check. Loading the model the first time took 79 seconds. The trade-off is quality: an 8B model follows instructions less reliably than a large hosted model, so code checks its output (below).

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

**BM25 plus embeddings for local documents.** BM25 needs no model, indexes a 535-page book in about 3 seconds and is easy to debug, but misses paraphrases: "keep the chat going after the program is reopened" never found the checkpointer notes. When `nomic-embed-text` is pulled, `doc_search` also ranks chunks by embedding similarity and merges the two rankings with reciprocal rank fusion, which needs no score scaling because BM25 scores and cosines aren't comparable. NumPy scores the normalized vectors as a matrix. The on-disk JSON cache keeps document vectors across sessions and replaces its file atomically. The index also remembers 128 recent query vectors in memory. A minimum cosine of 0.6 filters weak semantic matches. If none qualifies and a short query contains only known terms, hybrid retrieval requires them to appear in one chunk. Without the embedding model, or if Ollama stops mid-session, `doc_search` falls back to BM25 and says so. **SQLite** saves state with no server. A turn holds a file lock for its thread, so two windows on the same thread take turns instead of overwriting each other's history; many concurrent users would need Postgres.

**Citations are checked before the answer is shown.** The `lexical` check requires at least 40% of the sentence's content words and every number in the cited source. A failing citation moves to a source that shares at least half the words and supports the numbers, or the responder removes the citation. The `model` check asks the local model whether the cited sources support each sentence. For uncited claims, it can add citations to one or two passages after verifying them together. If only the broader evidence supports the claim, it stays uncited. Unsupported claims are deleted. If verification fails, the responder discards the draft and checks an extractive summary lexically. `RA_VERIFY=auto` uses model verification for Ollama and lexical verification for the heuristic.

The quality eval shows why the default differs. On `qwen3:8b` answers the `lexical` check changed 4 citations, and the judge agreed with 3 of the changes. Most of the model's unsupported sentences carry no citation at all, so a citation check can't reach them. Faithful answers went from 35 of 40 with no check to 32 with `lexical` and 40 of 40 with `model`. The cost is time: 8.4 seconds a question instead of 4.5.

The answer prompt matters as much as the check. With the first prompt, the unchecked model answered "What is the capital of Australia?", which the documents don't cover, with "Canberra" from its own knowledge, and 14 of 44 answers had unsupported sentences. The current prompt tells it to end every factual sentence with a citation, to leave out what no source says even when it knows it, and to answer a question the evidence doesn't cover with one fixed sentence. Now it abstains on all four out-of-scope questions by itself, and 5 of 40 answers have an unsupported sentence.

**Parallel searches with a thread pool, not `Send`.** A round's searches don't depend on each other, so the researcher runs them in a thread pool and merges results in plan order, which keeps citation numbers stable. LangGraph's `Send` would show each search as its own node in the trace, but every search would then write into shared state through a reducer, and the citation numbering would need a separate merge node. The thread pool gets the same speed-up inside one node.

**Measure before speeding up.** With the `model` check on, an answer took 35 seconds. A profile that logged every Ollama call showed Ollama itself busy for only a third of that. A tiny request took 0.07 seconds inside Ollama and 2.1 seconds end to end: on Windows, `localhost` resolves to IPv6 first, Ollama listens on IPv4, and each new connection waited 2 seconds before falling back. A turn makes 10 to 15 calls. The default address is now `127.0.0.1`, and one shared HTTP session keeps connections open, which cut a turn from 36 to 19 seconds on 8 questions. The judge then took most of what was left, so the check sends its sentences in parallel, and this Ollama serves about two at once. I also tried a judge prompt that limits its reason to 12 words. It was 2.3 times faster per verdict and agreed with the full prompt on 306 of 314 sentences, but end to end it passed two answers the eval judge rejected (38 of 40 faithful against 40 of 40) to save 2 seconds, so the check keeps the full prompt. The stricter answer prompt did the rest, because shorter answers have fewer sentences to judge.

**Untrusted text.** Web snippets reach the responder prompt and could carry prompt injection. The prompt marks evidence as data inside `<evidence>` tags, and every tool is read-only, so the worst outcome is a misleading answer, not an action.

## Evaluation

There are two evals: one checks behaviour with exact rules, the other judges answer quality with a model.

`eval/run_eval.py` scores retrieval and conversation separately, so a failure points at the step that caused it. Retrieval has 15 keyword cases, 12 paraphrased questions that share few words with the section they need, and 3 questions about nothing in the documents, which must return nothing. Conversation runs 8 turns and checks that each takes the expected route, covers every subject in its plan, cites only sources it retrieved, skips research for small talk and fails gracefully. With BM25 alone, retrieval finds 15 of 15 keyword cases but only 6 of 12 paraphrases. With embeddings added it finds all 12, and still returns nothing for the 3 unrelated questions. Both reasoners pass all 8 conversation turns.

The eval went through four versions. Version 1 failed `qwen3:8b` on 2 turns, and both failures were the eval's fault: it required the heuristic planner's exact step count, and expected a search for a nonsense question that the model rightly called nonsense. Version 2 checks behaviour any reasoner should show. Version 3 adds the "hi" turn, after the model planned a web search for a greeting. Version 4 adds the paraphrase and no-match cases, which BM25 alone fails, so the eval now shows what embeddings are for.

`eval/quality.py` asks 44 questions, 4 of them outside the documents, and has the local model judge every sentence of each answer: cited sentences against their sources, uncited ones against everything the turn retrieved. An answer is faithful when every sentence passes; one that only abstains doesn't count. Before trusting the judge, `--judge-only` scores it against 20 hand-labelled claims, and it agrees with all 20. The results are in the citation-check section above: 35 of 40 answers faithful with no check, 40 of 40 with the `model` check. The heuristic scores 40 of 40 because it copies its sentences from the sources.

The number to distrust is the 40 of 40. The same 8B model writes the answers, deletes the sentences it thinks are unsupported, and then judges what is left, so it is partly grading its own work. The 35 of 40 without a check is the more reliable figure, and it says the model still adds an unsupported sentence to about one answer in eight.

## What I'd improve with more time

Done since the first version: the answer-quality eval, hybrid retrieval, the citation check with numbers and the model judge, parallel searches, a per-thread lock and a model check fast enough to leave on (above).

1. **A different judge.** The judge is the same 8B model that writes and checks the answers, so the `model` row partly measures self-agreement. A larger model from another family, checked against a few hundred human labels instead of 20, would make the faithfulness score worth more.
2. **More eval questions from real use.** 44 questions can show a gap of about 15 points between two versions, not a small one, and I wrote them myself.
3. **A reranker** after hybrid retrieval, to reorder the top candidates with a cross-encoder.
4. **A model-based evaluator** that judges relevance and coverage, not counts.
5. **Summarizing old turns** instead of passing the last 8 messages.
6. **Fetching full pages** for the best web results instead of using snippets.
7. **Human in the loop** with `interrupt()` to approve or edit the plan.

## A challenge and how I solved it

I indexed a 535-page AI engineering book for `doc_search`, one chunk per page. Queries the book covers at length, like "retrieval augmented generation", never returned a page from it, only the short knowledge-base sections.

The cause was BM25's length normalization. A book page averages 330 words and a knowledge-base section 53, and BM25 scales term frequency down for longer documents. A short section with one mention outranked a page about the topic.

I split each page into passages of at most 180 words and returned only the best passage per page, so one page can't fill every slot. I also added a small stemmer so "evaluate" matches "evaluation", and skipped contents and index pages, which match every query. Now "hallucination" returns pages 131, 134 and 135, "AI judges" returns the "Why AI as a Judge?" and "Limitations of AI as a Judge" pages, and all 15 knowledge-base cases still pass. The stemmer caused a bug of its own: retry queries went to the web stemmed ("langgraph compar plain"). Query building now uses whole words, and a test checks it.
