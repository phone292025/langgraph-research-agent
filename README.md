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
2. **Researcher.** It runs the round's steps through the tool registry at the same time, so a round takes as long as its slowest search. If a tool fails, it tries the next one in that tool's fallback order. Each new source gets a citation number, in plan order.
3. **Evaluator.** It counts the sources this turn found that mention the subject, meaning they share at least one word with the topic or question. With none, or with fewer than 3 and some searches empty, it sends the question back to the planner and names the subject as a gap. It allows at most 2 rounds.
4. **Responder.** It writes the answer from the sources that mention the subject, then checks it sentence by sentence. With the local model writing answers, the same model judges whether the sources support each sentence, cited or not, and sentences no source supports are left out. With the offline reasoner, a cited source must contain at least 40% of the sentence's content words and every number in it. A citation that fails, or a number that matches no source, moves to a source that passes or is removed. The answer says how many sentences or citations it changed, and lists only the sources it cites.

The planner and responder call a reasoner, not a model directly. `OllamaReasoner` uses a local model, and its plan is checked against a Pydantic schema. `HeuristicReasoner` uses rules and needs nothing installed. If a model call fails or returns an invalid plan, that step falls back to the heuristic.

The tools are:

| Tool | Searches | Falls back to |
| --- | --- | --- |
| `web_search` | DuckDuckGo | `wikipedia`, then `doc_search` |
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

With `nomic-embed-text` pulled, `doc_search` ranks chunks by BM25 and by embedding similarity, and merges the two rankings with reciprocal rank fusion. The first search embeds every chunk and caches the vectors in `data/embeddings/`; for the 535-page book that took about 4 minutes once. Without the model, `doc_search` uses BM25 alone.

`qwen3:8b` is about 5 GB and fits a GPU with 8 GB of memory. On a laptop RTX 5070, a research turn takes 10 to 21 seconds once the model is loaded. The first call of a session loads the model, which took 79 seconds. On a smaller machine, try `RA_OLLAMA_MODEL=qwen3:4b` or `llama3.2:3b`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RA_LLM` | `auto` | `auto`, `ollama` or `heuristic` |
| `RA_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `RA_OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `RA_EXTRA_DOCS` | unset | Extra `.md`, `.txt` or `.pdf` files or folders for `doc_search`, separated by `;` |
| `RA_OFFLINE` | off | `1` turns off `web_search` and `wikipedia` |
| `RA_FAIL_TOOLS` | unset | Comma-separated tool names that fail on purpose, for demos |
| `RA_MAX_ITERATIONS` | `2` | Research rounds per question, at least 1 |
| `RA_MAX_RESULTS` | `3` | Results each tool returns per call, at least 1 |
| `RA_VERIFY` | `auto` | How answers are checked against sources: `model` (the local model judges each sentence, about three times the answer time), `lexical` (shared words and numbers), `off`, or `auto` (`model` when the local model writes the answer, else `lexical`) |
| `RA_RETRIEVAL` | `auto` | `doc_search` ranking: `auto` (embeddings when the model is pulled), `hybrid` or `bm25` |
| `RA_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for `doc_search` |
| `RA_MIN_SIMILARITY` | `0.6` | Embedding matches below this cosine similarity are ignored |
| `RA_DB_PATH` | `data/checkpoints.sqlite` | Checkpoint database |

### Adding your own documents

`doc_search` always reads the Markdown, text and PDF files in `knowledge_base/`. Point `RA_EXTRA_DOCS` at more files to search them too. The agent splits PDFs into passages of about 180 words and labels each with its page number and chapter, taken from the PDF's bookmarks, so a citation reads like `Book title, p. 212 (Chapter 6)`. It reads files in place. Don't copy books or other copyrighted PDFs into the repo; `.gitignore` excludes `*.pdf`.

## Usage

```powershell
python main.py                          # chat on thread "default"
python main.py --thread rag-study       # start or resume a named thread
python main.py --thread rag-study --ask "How do you evaluate it?"
python main.py --offline                # local documents only
python main.py --llm heuristic          # skip the model, even if Ollama is running
python demo.py                          # scripted demo
```

Chat commands: `/sources`, `/history`, `/state`, `/threads`, `/thread <name>`, `/quit`.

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
python -m pytest -q                              # 91 tests, about 4 seconds
python -m eval.run_eval                          # behaviour eval: retrieval and conversation
python -m eval.run_eval --llm ollama             # the same checks against the local model
python -m eval.quality --llm ollama --verify off # answer-quality eval, judged by the local model
python -m eval.quality --judge-only              # check the judge against 20 hand labels
```

The tests cover routing, persistence across a restart, two windows on one thread, tool fallbacks and outages, offline mode, the round limit, off-topic sources, bad settings, the citation check, both evals and the Ollama client. They need no network access. The Ollama tests use a fake HTTP server, so they pass without Ollama installed.

The behaviour eval in `eval/cases.json` scores retrieval and conversation separately, so a failure points at the step that caused it. Retrieval doesn't depend on the reasoner, so the table compares the two ranking modes:

| Part | What it checks | BM25 only | BM25 + embeddings |
| --- | --- | --- | --- |
| Keyword retrieval | `doc_search` returns the expected section in its top 3 | 15/15 | 15/15 |
| Paraphrase retrieval | The same, for questions that share few words with the section | 6/12 | 12/12 |
| No match | A question about nothing in the documents returns nothing | 3/3 | 3/3 |
| Conversation | Each turn takes the expected route, cites only sources it retrieved and skips research for small talk | 8/8 | 8/8 |

The heuristic and `qwen3:8b` both score 8/8 on conversation. Three more retrieval cases need the book PDF, which isn't in the repo, and run only when `RA_EXTRA_DOCS` indexes it.

The quality eval in `eval/quality_cases.json` asks 44 questions, 4 of them about things the documents don't cover. The local model then judges every sentence of each answer against the sources it cites, or against everything the turn retrieved if it cites none. An answer is faithful when every sentence passes. Answers that only say "I couldn't find sources" don't count either way. Results without the book, with hybrid retrieval:

| Reasoner and citation check | Cited sentences supported | Uncited sentences supported | Faithful answers | Mean time per question |
| --- | --- | --- | --- | --- |
| Offline heuristic, `lexical` | 111/111 | 111/111 | 40/40 | 2.3 s |
| `qwen3:8b`, `off` | 146/155 | 124/138 | 26/41 | 12.0 s |
| `qwen3:8b`, `lexical` | 135/140 | 146/166 | 27/41 | 12.2 s |
| `qwen3:8b`, `model` (the `auto` default) | 145/145 | 134/134 | 40/40 | 35.2 s |

The same 8B model writes the answers, runs the `model` check and judges the result, so the last row partly measures the model agreeing with itself. The judge agrees with all 20 hand labels in `eval/judge_cases.json`, but those are few and I wrote them.

## Known limitations

- The `model` citation check triples answer time, from about 12 to 35 seconds a question. `lexical` is free but catches little in model answers: it changed 33 citations in the quality eval, and the judge agreed with 9 of the changes.
- The faithfulness numbers come from an 8B judge that also wrote the answers. A larger judge, checked against more human labels, would make them worth more.
- Without `nomic-embed-text`, `doc_search` uses BM25 alone and finds half the paraphrased questions.
- The evaluator's relevance check only looks for a shared word. It rejects a page about LangChain for a LangGraph question, but a page that mentions the subject in passing still counts.
- Web results are search snippets, not full pages.
- The SQLite checkpointer suits one user. Concurrent users would need Postgres.

## Project layout

```
research_agent/
  config.py      settings from RA_* environment variables
  state.py       the graph state: thread memory and per-turn fields
  tools.py       web_search, wikipedia, doc_search and the ToolRegistry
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
