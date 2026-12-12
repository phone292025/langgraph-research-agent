# Research assistant agent (LangGraph)

A research agent built with LangGraph. You ask a question. The agent plans which tools to call, runs them at the same time to gather evidence from the web, Wikipedia and local documents, checks whether it found enough, and answers with numbered citations. Before you see the answer, it checks that the sources support each sentence. It saves the conversation to SQLite after every step, so a follow-up like "what are its limitations?" knows what "its" means, even after a restart.

It runs on a local model through Ollama (`qwen3:8b`), or with no model at all on a rule-based fallback. It needs no API key.

- [Quick start](#quick-start)
- [Example run](#example-run)
- [How it works](#how-it-works)
- [How it maps to the brief](#how-it-maps-to-the-brief)
- [Setup](#setup)
- [Usage](#usage)
- [Tests and eval](#tests-and-eval)
- [Known limitations](#known-limitations)
- [Project layout](#project-layout)

The design write-up, with the trade-offs, what I'd improve and the hardest problem I solved, is in [WRITEUP.md](WRITEUP.md).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

That runs on the offline reasoner. For written answers from a local model, [install Ollama](https://ollama.com/download) and run `ollama pull qwen3:8b` first. The first line of output says which reasoner is in use.

## Example run

The agent prints what each node does, so you can follow the graph as it runs. This is a real trace:

```
you> What is LangGraph and how does it keep state between steps?
[planner] route=research  topic='LangGraph'
         New question, so gather fresh evidence. Planned 3 tool calls.
         -> doc_search('langgraph keep state between steps')
         -> web_search('What is LangGraph and how does it keep state between steps?')
         -> wikipedia('LangGraph')
[researcher] ok   doc_search('langgraph keep state between steps') -> 3 results
[researcher] ok   web_search('What is LangGraph and how does it keep state be...') -> 3 results
[researcher] ok   wikipedia('LangGraph') -> 3 results
         sources this turn: 9, gaps: []
[evaluator] round 1 -> respond
[responder] answer written

(the answer, with citations like [1] and [2])

Sources:
[1] LangGraph Notes: Checkpointers and threads - knowledge_base/langgraph.md#checkpointers-and-threads
[2] LangGraph Notes: What LangGraph is - knowledge_base/langgraph.md#what-langgraph-is
[4] What is LangGraph - GeeksforGeeks - https://www.geeksforgeeks.org/machine-learning/what-is-langgraph/
```

The Sources list shows only the sources the answer cites. Citation numbers stay the same for the whole conversation, so a later answer can cite [1] again.

## How it works

Each question runs through a LangGraph `StateGraph` with four nodes. Dotted arrows are conditional edges.

```mermaid
graph TD
    START([start]) --> planner
    planner -. "needs research" .-> researcher
    planner -. "greeting, recap or<br/>list of sources" .-> responder
    researcher --> evaluator
    evaluator -. "too little evidence<br/>and a round left" .-> planner
    evaluator -. "enough evidence<br/>or 2 rounds done" .-> responder
    responder --> END([end])
```

1. **Planner.** It reads the question, the conversation so far and the sources already found, then plans a round of tool calls. A plan is a list of `{tool, query}` steps. Only greetings and questions about the conversation itself (a recap, which sources were used) skip research. The first round always includes a local document search, even if the model didn't plan one.
2. **Researcher.** It runs the round's searches in parallel and assigns citation numbers in plan order. After a tool failure, it keeps trying fallbacks until one returns a nonempty passage or the options run out. An empty primary search goes to the evaluator as a gap.
3. **Evaluator.** For comparisons it checks each subject separately. For other questions it counts passages that share words with the topic or question, plus the strongest qualifying embedding match from a direct local search. It retries when it has no evidence, or when some searches came up empty and fewer than three sources qualified. The default limit is two rounds.
4. **Responder.** It writes the answer from the sources that mention the subject, then checks it sentence by sentence. With the local model writing answers, the same model judges whether the sources support each sentence, cited or not, and sentences no source supports are left out. With the offline reasoner, a cited source must contain at least 40% of the sentence's content words and every number in it. A citation that fails, or a number that matches no source, moves to a source that passes or is removed. The answer says how many sentences or citations it changed, and lists only the sources it cites.

The planner and responder call a reasoner, not a model directly. `OllamaReasoner` uses a local model, and its plan is checked against a Pydantic schema. `HeuristicReasoner` uses rules and needs nothing installed. If a model call fails or returns an invalid plan, that step falls back to the heuristic.

The tools are:

| Tool | Searches | Falls back to |
| --- | --- | --- |
| `web_search` | web search providers through `ddgs` | `wikipedia`, then `doc_search` |
| `wikipedia` | the Wikipedia search API | `web_search`, then `doc_search` |
| `doc_search` | local Markdown and PDF files, ranked with BM25 plus embeddings when the embedding model is pulled | nothing, since it runs locally |

The state has two parts. Thread memory (`messages`, `sources`, `topic`) grows across turns. Per-turn fields, such as `plan`, `iteration`, `gaps`, `errors` and `tool_log`, start empty for each question. A `SqliteSaver` checkpointer stores the state under a `thread_id` after every node.

## How it maps to the brief

| Requirement | Where |
| --- | --- |
| Takes a research topic as input | `python main.py`, then type a question; or `--ask "..."` |
| At least 2 tools | `web_search`, `wikipedia` and `doc_search` in [research_agent/tools.py](research_agent/tools.py) |
| State across turns | `messages`, `sources` and `topic` in [research_agent/state.py](research_agent/state.py), saved by `SqliteSaver` per `thread_id` |
| Sources for answers | Numbered citations, and a Sources list of the ones the answer cites |
| 3+ distinct nodes | `planner`, `researcher`, `evaluator`, `responder` in [research_agent/nodes.py](research_agent/nodes.py) |
| Conditional edges | After the planner (research or answer) and after the evaluator (another round or answer), in [research_agent/graph.py](research_agent/graph.py) |
| Tool calling mechanism | The planner emits `{tool, query}` steps, and `ToolRegistry.run` dispatches them by name and returns errors as data |
| State persistence | Ask a question, quit, and run again with the same `--thread`. `demo.py` also reloads the thread in a new agent object |
| Graceful error handling | Tool outages fall back to other tools, empty results trigger another round, model errors fall back to the offline reasoner, a plan step naming an unknown tool is skipped, and bad settings stop the CLI with a message naming the setting |

## Setup

You need Python 3.10 or newer. I tested on Python 3.13 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate` and use `cp` instead of `copy`.

### Choosing the model

With `RA_LLM=auto`, the default, the agent uses the first reasoner available:

1. **A local model through Ollama** (`qwen3:8b` by default), when the Ollama app is running and the model is pulled. It's free, and prompts never leave your machine.
2. **The offline heuristic reasoner.** It plans with rules and answers with the most relevant sentences from the sources, with citations. It needs nothing installed.

The first line of output names the reasoner in use and, if the agent fell back, why. The second names how `doc_search` ranks and which citation check runs.

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text   # optional, about 274 MB: doc_search also matches by meaning
python main.py          # prints "reasoner: local Ollama (qwen3:8b)"
```

With `nomic-embed-text` pulled, `doc_search` ranks chunks by BM25 and by embedding similarity, and merges the two rankings with reciprocal rank fusion. The first search embeds every chunk and caches the vectors in `data/embeddings/`. Later searches rebuild damaged entries, and a cache write failure leaves the live results available. The initial embedding pass took about four minutes for a 535-page book. Without the model, `doc_search` uses BM25 alone.

`qwen3:8b` is about 5 GB and fits a GPU with 8 GB of memory. On a laptop RTX 5070, with the model loaded, a research turn averaged 4.5 seconds without the citation check and 8.4 seconds with it, over the 44 quality-eval questions. The first call of a session loads the model, which took 79 seconds. On a smaller machine, try `RA_OLLAMA_MODEL=qwen3:4b` or `llama3.2:3b`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RA_LLM` | `auto` | `auto`, `ollama` or `heuristic` |
| `RA_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `RA_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server address. On Windows, `localhost` tries IPv6 first and each new connection to Ollama waited 2 seconds, so prefer `127.0.0.1` |
| `RA_EXTRA_DOCS` | unset | Extra `.md`, `.txt` or `.pdf` files or folders for `doc_search`, separated by `;` |
| `RA_OFFLINE` | off | `1` turns off `web_search` and `wikipedia` |
| `RA_FAIL_TOOLS` | unset | Comma-separated tool names that fail on purpose, for demos |
| `RA_MAX_ITERATIONS` | `2` | Research rounds per question, at least 1 |
| `RA_MAX_RESULTS` | `3` | Results each tool returns per call, at least 1 |
| `RA_VERIFY` | `auto` | How answers are checked against sources: `model` (the local model judges each sentence, 8.4 instead of 4.5 seconds a question), `lexical` (shared words and numbers), `off`, or `auto` (`model` when the local model writes the answer, else `lexical`) |
| `RA_RETRIEVAL` | `auto` | `doc_search` ranking: `auto` (embeddings when the model is pulled), `hybrid` or `bm25` |
| `RA_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for `doc_search` |
| `RA_MIN_SIMILARITY` | `0.6` | Embedding matches below this cosine similarity are ignored |
| `RA_DB_PATH` | `data/checkpoints.sqlite` | Checkpoint database |

### Adding your own documents

`doc_search` always reads the Markdown, text and PDF files in `knowledge_base/`. Point `RA_EXTRA_DOCS` at more files to search them too. Repeated paths are indexed once. Repeated Markdown headings get distinct anchors, and files with the same short name use extra directory names to distinguish their citations. The agent splits PDFs into passages of about 180 words and labels each with its page number and chapter, taken from the PDF's bookmarks, so a citation reads like `Book title, p. 212 (Chapter 6)`. It reads files in place. Don't copy books or other copyrighted PDFs into the repo; `.gitignore` excludes `*.pdf`.

## Usage

```powershell
python main.py                          # chat on thread "default"
python main.py --thread rag-study       # start or resume a named thread
python main.py --thread rag-study --ask "How do you evaluate it?"
python main.py --offline                # local documents only
python main.py --llm heuristic          # skip the model, even if Ollama is running
python demo.py                          # scripted demo
```

Chat commands include `/sources`, `/evidence`, `/history`, `/state`, `/threads`, `/thread <name>` and `/quit`. You can also ask "List your sources" or "Which sources did you cite in that answer?" The agent reads the thread directly, skips both model calls and preserves your topic.

### Checking a citation

After a research answer, type `/evidence 1` to read the passage behind [1]. Type `/evidence` to see everything retrieved or cited on the last turn, including unused results. These commands read the saved thread without running another search. You can quit, reopen the same thread and inspect its last answer.

Tracking parameters and simple web page anchors share a citation number with the original page. The displayed link stays as first retrieved. Distinct article IDs, local headings and PDF pages keep separate numbers. For ordinary research questions, identical web snippets count once even when several sites publish them. You can still inspect each URL with `/evidence`. This check catches exact copies after normalizing case and whitespace. It cannot establish that two differently worded articles are independent.

### Asking in your own words

With hybrid retrieval, try "How can I keep the chat going after the program is closed and reopened?" The offline planner sends the full question to local search. The best embedding match above the similarity threshold can reach the answer even if it shares no keywords with the question. For that match the index keeps sections of up to 1,000 characters intact, so the sentence about resuming a thread survives passage selection.

This exception applies only to a search for the actual question. A model's rewritten query can drift to another topic, so its results still need a word match. The graph clears the semantic match on every new turn.

### Comparing two subjects

Try these questions with the bundled documents. The second uses a made-up name to show what happens when a search covers only one side.

```powershell
python main.py --offline --llm heuristic --ask "Compare ERP and MES"
python main.py --offline --llm heuristic --ask "Compare ERP and Zorblax"
```

For a two-way comparison, the evaluator checks each subject separately. Three ERP results still leave a gap if none mentions the other subject. The planner tries a new search for the missing side within the existing round limit. If a gap remains, the answer names it and quotes the side it could find. If neither side has evidence, the agent says so.

This check recognizes common forms such as "A vs B", "compare A and B" and "the difference between A and B". It drops openers such as "When should I use", so "When should I use RAG versus finetuning?" compares RAG and finetuning. Each subject must be a name of at most four words, without commas, "and" or "or". Anything else gets an ordinary answer instead: "Compare the pros and cons of BM25" is a question about BM25, not about "pros" and "cons". The check looks for the subject's words in a passage or section heading. Alternate names can be missed, and a passing mention can still count.

### When a model leaves out a citation

With model verification enabled, the agent selects one or two passages that match the claim's words and numbers. It adds citations only if the verifier confirms that those passages support the claim on their own. A sentence can stay uncited if only the broader evidence passes the check. If the verifier fails, the agent discards the draft, gives an offline summary with word and number checks, and reports the fallback.

### Things to try

| To see | Do this |
| --- | --- |
| A multi-step query | Ask "What is LangGraph and how does it keep state between steps?". The planner plans 3 tool calls, and the trace shows each one |
| State across turns | Then ask "How does it compare to a plain ReAct loop?". The planner works out what "it" means from the conversation |
| Persistence after a restart | Type `/quit`, run `python main.py` again with the same `--thread`, and type `/history` |
| Error handling | Run `$env:RA_FAIL_TOOLS="web_search"; python main.py`. The trace shows `web_search` failing and a fallback tool running, and the answer notes the outage |
| Small talk | Type "hi". The agent replies without searching or listing sources |

`python demo.py` runs all of these in order: a question, a follow-up, a restart, a `web_search` outage and a recap from memory.

## Tests and eval

```powershell
python -m pytest -q                              # 188 tests
python -m eval.benchmark                         # index build, first pass and warm search
python -m eval.run_eval                          # behaviour eval: retrieval and conversation
python -m eval.run_eval --end-to-end             # check the sources cited in final answers
python -m eval.run_eval --llm ollama             # the same checks against the local model
python -m eval.quality --llm ollama --verify off # answer-quality eval, judged by the local model
python -m eval.quality --judge-only              # check the judge against 20 hand labels
```

The tests cover routing, persistence across a restart, two windows on one thread, tool fallbacks and outages, offline mode, the round limit, off-topic sources, bad settings, the citation check, both evals and the Ollama client. They need no network access. The Ollama tests use a fake HTTP server, so they pass without Ollama installed.

The evals use temporary conversation databases and reuse the document embedding cache. A requested Ollama run fails if the agent starts with the offline fallback. `--judge-only` exits with a failure if any hand label disagrees. To continue an interrupted quality run, use `python -m eval.quality --resume <file.partial.jsonl>`. The runner checks the case order, judge and recorded settings before resuming and refuses to overwrite a completed report.

The `--end-to-end` option asks each retrieval question in a separate conversation. It checks whether the answer body cites the expected section. For unrelated questions it checks for an explicit abstention after a successful search. With the bundled notes, the heuristic reasoner and `nomic-embed-text`, answers cited the expected section for 15/15 keyword queries and 12/12 paraphrases, and abstained on 3/3 unrelated questions. This measures citation coverage. The separate quality eval checks whether sources support the claims.

The behaviour eval in `eval/cases.json` scores retrieval and conversation separately, so a failure points at the step that caused it. Retrieval doesn't depend on the reasoner, so the table compares the two ranking modes:

| Part | What it checks | BM25 only | BM25 + embeddings |
| --- | --- | --- | --- |
| Keyword retrieval | `doc_search` returns the expected section in its top 3 | 15/15 | 15/15 |
| Paraphrase retrieval | The same, for questions that share few words with the section | 6/12 | 12/12 |
| No match | A question about nothing in the documents returns nothing | 3/3 | 3/3 |
| Conversation | Each turn takes the expected route, cites only sources it retrieved and skips research for small talk | 8/8 | 8/8 |

The heuristic and `qwen3:8b` both score 8/8 on conversation. Three more retrieval cases need the book PDF, which isn't in the repo, and run only when `RA_EXTRA_DOCS` indexes it.

With the notes and the 535-page PDF indexed (1,193 passages), warm hybrid search took **1.28 ms per query**, compared with 1.31 ms at `e39f17a` in the same run. The comparison alternated seven passes over the same 33 queries on Python 3.13 with identical document and query vectors in memory. These medians exclude indexing, embedding requests and answer generation. The earlier switch to vectorized scoring reduced warm search from 15.22 ms to 0.85 ms in a separate run.

On that larger collection, retrieval passed 33/33 checks, up from 31/33. The offline answers passed 33/33 citation and abstention checks, up from 29/33. When one file occupies all 20 semantic candidates, another file can still earn a slot if its vector passes the threshold and it matches at least two query terms. This recovered the section about embedding retrieval. When no vector qualifies for a short query of up to three known terms, hybrid search requires the terms to appear together in one chunk. This stopped unrelated pages about other capitals and travel to Australia from answering the capital question. The stricter rule may miss valid partial matches. These cases informed the changes, so the scores measure regression coverage on this collection.

BM25 stores each term's scoring weights at indexing time. Hybrid search uses NumPy to score normalized document vectors together and keeps the last 128 query embeddings in memory per index. Repeating a question reuses the embedding and runs ranking again. The benchmark reports the first pass separately because contacting Ollama can dominate the time for new questions.

The quality eval in `eval/quality_cases.json` asks 44 questions, 4 of them about things the documents don't cover. The local model then judges every sentence of each answer against the sources it cites, or against everything the turn retrieved if it cites none. An answer is faithful when every sentence passes. Answers that only say "I couldn't find sources" don't count either way. Results without the book, with hybrid retrieval:

| Reasoner and citation check | Cited sentences supported | Uncited sentences supported | Faithful answers | Mean time per question |
| --- | --- | --- | --- | --- |
| Offline heuristic, `lexical` | 164/164 | none | 40/40 | under 0.1 s |
| `qwen3:8b`, `off` | 92/95 | 46/48 | 35/40 | 4.5 s |
| `qwen3:8b`, `lexical` | 91/95 | 40/45 | 32/40 | 4.5 s |
| `qwen3:8b`, `model` (the `auto` default) | 126/126 | 9/9 | 40/40 | 8.4 s |

For direct hybrid searches over local documents, the offline summary leads with the top retrieved passage. It keeps the strongest semantic match and favors additional passages that cover new terms or provide another document matching multiple terms. On the 39 questions with labeled sources, the first citation matched an expected section 39 times. Across all 44 questions, the summaries contained 164 scored claims. The local judge found support for all 164 and rated all 44 responses relevant, including four abstentions. These checks do not measure whether the shorter summaries retained every useful detail.

The model-generated rows are from the earlier quality run. The latest live `qwen3:8b` run checked final citations and abstentions on the bundled notes and passed all 30 cases plus 8 conversation turns. The same 8B model writes the model-generated answers, runs the `model` check and judges the result, so the last row partly measures the model agreeing with itself. That row has fewer uncited sentences because the check adds citations where one or two passages support the claim. The judge agrees with all 20 hand labels in `eval/judge_cases.json`, but those are few and I wrote them.

## Known limitations

- The `model` citation check nearly doubles answer time, from 4.5 to 8.4 seconds a question. `lexical` is free but catches little in model answers: it changed 4 citations in the quality eval, and the judge agreed with 3. Most unsupported sentences carry no citation for it to check.
- The faithfulness numbers come from an 8B judge that also wrote the answers. A larger judge, checked against more human labels, would make them worth more.
- Without `nomic-embed-text`, `doc_search` uses BM25 alone and finds half the paraphrased questions.
- A passing mention can satisfy the word check. An embedding match can also be related to the question without answering it.
- Web evidence comes from search snippets. The agent skips relative redirects and malformed URLs. When a provider returns hits without usable links and snippets, it tries another provider pool once. It does not fetch full pages or check whether each link still opens.
- The SQLite checkpointer suits one user. Concurrent users would need Postgres.

## Project layout

```
research_agent/
  config.py      settings from RA_* environment variables
  state.py       the graph state: thread memory and per-turn fields
  tools.py       web_search, wikipedia, doc_search and the ToolRegistry
  evidence.py    source identity, current passages and duplicate web snippets
  reasoners.py   prompts, OllamaReasoner (local model) and HeuristicReasoner (offline)
  grounding.py   claim splitting, the citation check and the model judge
  embeddings.py  Ollama embeddings with an on-disk cache, for doc_search
  nodes.py       planner, researcher, evaluator, responder and the edge routers
  graph.py       StateGraph wiring, SQLite checkpointer, ResearchAgent wrapper
  cli.py         interactive chat with a per-node trace
knowledge_base/  Markdown notes searched by doc_search
eval/            behaviour eval (run_eval.py) and answer-quality eval (quality.py)
tests/           pytest suite
demo.py          scripted demo
WRITEUP.md       architecture, design decisions, improvements, one challenge
```
