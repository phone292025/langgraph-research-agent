# Research assistant agent (LangGraph)

A research agent built with LangGraph. You ask a question. The agent plans which tools to call, gathers evidence from the web, Wikipedia and local documents, checks whether it found enough, and answers with numbered citations. It saves the conversation to SQLite after every step, so a follow-up like "what are its limitations?" knows what "its" means, even after a restart.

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
2. **Researcher.** It runs each step through the tool registry. If a tool fails, it tries the next one in that tool's fallback order. Each new source gets a citation number.
3. **Evaluator.** It counts the sources this turn found that mention the subject, meaning they share at least one word with the topic or question. With none, or with fewer than 3 and some searches empty, it sends the question back to the planner and names the subject as a gap. It allows at most 2 rounds.
4. **Responder.** It writes the answer from the sources that mention the subject, deletes any citation number that matches no retrieved source, and lists the sources it cites.

The planner and responder call a reasoner, not a model directly. `OllamaReasoner` uses a local model, and its plan is checked against a Pydantic schema. `HeuristicReasoner` uses rules and needs nothing installed. If a model call fails or returns an invalid plan, that step falls back to the heuristic.

The tools are:

| Tool | Searches | Falls back to |
| --- | --- | --- |
| `web_search` | DuckDuckGo | `wikipedia`, then `doc_search` |
| `wikipedia` | the Wikipedia search API | `web_search`, then `doc_search` |
| `doc_search` | local Markdown and PDF files, ranked with BM25 | nothing, since it runs locally |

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
| Graceful error handling | Tool outages fall back to other tools, empty results trigger another round, model errors fall back to the offline reasoner, and a plan step naming an unknown tool is skipped |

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

The first line of output names the reasoner in use and, if the agent fell back, why.

```powershell
ollama pull qwen3:8b
python main.py          # prints "reasoner: local Ollama (qwen3:8b)"
```

`qwen3:8b` is about 5 GB and fits a GPU with 8 GB of memory. On a laptop RTX 5070, a research turn takes 10 to 21 seconds once the model is loaded. The first call of a session loads the model, which took 79 seconds. On a smaller machine, try `RA_OLLAMA_MODEL=qwen3:4b` or `llama3.2:3b`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RA_LLM` | `auto` | `auto`, `ollama` or `heuristic` |
| `RA_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `RA_OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `RA_EXTRA_DOCS` | unset | Extra `.md`, `.txt` or `.pdf` files or folders for `doc_search`, separated by `;` |
| `RA_OFFLINE` | off | `1` turns off `web_search` and `wikipedia` |
| `RA_FAIL_TOOLS` | unset | Comma-separated tool names that fail on purpose, for demos |
| `RA_MAX_ITERATIONS` | `2` | Research rounds per question |
| `RA_MAX_RESULTS` | `3` | Results each tool returns per call |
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
python -m pytest -q                     # 35 tests
python -m eval.run_eval                 # retrieval and conversation checks
python -m eval.run_eval --llm ollama    # the same checks against the local model
```

The tests cover routing, persistence across a restart, tool fallbacks and outages, the round limit, off-topic sources and the Ollama client. They and the default eval need no network access. The Ollama tests use a fake HTTP server, so they pass without Ollama installed.

The eval in `eval/cases.json` scores two parts separately, so a failure points at the step that caused it:

| Part | What it checks | Offline heuristic | `qwen3:8b` |
| --- | --- | --- | --- |
| Retrieval | `doc_search` returns the expected section in its top 3 | 15/15 | 15/15 |
| Conversation | Each turn takes the expected route, cites only sources it retrieved and skips research for small talk | 8/8 | 8/8 |

Three more retrieval cases need the book PDF, which isn't in the repo. With the book indexed through `RA_EXTRA_DOCS`, both reasoners score 18/18.

## Known limitations

- The eval checks behaviour, not answer quality. In one run, the local model cited a source for a claim the source doesn't make, and no check caught it. Catching that needs a faithfulness check, which is the first item in the write-up's improvements.
- BM25 matches words, not meaning, so `doc_search` misses paraphrases.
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
  nodes.py       planner, researcher, evaluator, responder and the edge routers
  graph.py       StateGraph wiring, SQLite checkpointer, ResearchAgent wrapper
  cli.py         interactive chat with a per-node trace
knowledge_base/  Markdown notes searched by doc_search
eval/            eval cases and runner
tests/           pytest suite
demo.py          scripted demo
WRITEUP.md       architecture, design decisions, improvements, one challenge
```
