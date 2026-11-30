# Research assistant agent (LangGraph)

A research agent built with LangGraph. You give it a topic or question. It plans which tools to call, gathers evidence from the web, Wikipedia and local documents, checks whether it found enough, and answers with numbered citations. Conversations are saved to SQLite after every node, so a thread picks up where it left off, even after a restart.

```
you> What is LangGraph and how does it keep state between steps?
[planner] route=research  topic='LangGraph'
         -> doc_search('langgraph keep state between steps')
         -> web_search('What is LangGraph and how does it keep state between steps?')
         -> wikipedia('LangGraph')
[researcher] ok   doc_search(...) -> 3 results
[researcher] ok   web_search(...) -> 3 results
[researcher] ok   wikipedia(...) -> 3 results
[evaluator] round 1 -> respond
[responder] answer written
...answer with [1][2] citations, then a Sources list...
```

## How it maps to the brief

| Requirement | Where |
| --- | --- |
| Takes a research topic as input | `python main.py`, then type a question; or `--ask "..."` |
| At least 2 tools | `web_search` (DuckDuckGo), `wikipedia` (MediaWiki API), `doc_search` (BM25 over local Markdown and PDF files) in [research_agent/tools.py](research_agent/tools.py) |
| State across turns | `messages`, `sources` and `topic` in [research_agent/state.py](research_agent/state.py), saved by `SqliteSaver` per `thread_id` |
| Sources for answers | Numbered citations; the responder appends only the sources the answer cites |
| 3+ distinct nodes | `planner`, `researcher`, `evaluator`, `responder` in [research_agent/nodes.py](research_agent/nodes.py) |
| Conditional edges | planner goes to research or straight to answer; evaluator loops back to the planner or goes on to answer ([research_agent/graph.py](research_agent/graph.py)) |
| Tool calling mechanism | The planner emits `{"tool", "query"}` steps; `ToolRegistry.run` dispatches by name and returns errors as data |
| State persistence | Ask a question, quit, run again with the same `--thread`; `demo.py` also reloads the thread in a new agent object |
| Graceful error handling | Tool outages fall back to other tools, empty results trigger a retry round, model errors fall back to the offline reasoner, unknown tools in a plan are skipped |

## Setup

Python 3.10 or newer. Tested on Python 3.13 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate` and use `cp`.

### Choosing the model

The planner and responder can run on three reasoners. With `RA_LLM=auto` (the default) the agent picks the first one available:

1. **Claude** (`claude-opus-5-5`) when `ANTHROPIC_API_KEY` is set.
2. **A local model through Ollama** (`qwen3:8b` by default) when the Ollama app is running and the model is pulled. Free, and nothing leaves your machine.
3. **The offline heuristic reasoner**: rule-based planning and an extractive summary with citations. It needs nothing installed, and it is the fallback whenever a model call fails or returns an invalid plan.

The first line of output names the reasoner in use and, if it fell back, why.

To set up the local model, install Ollama from https://ollama.com/download, then:

```powershell
ollama pull qwen3:8b
python main.py          # prints "reasoner: local Ollama (qwen3:8b)"
```

`qwen3:8b` is about 5 GB and fits a GPU with 8 GB of memory. On a laptop RTX 5070 a research turn takes 10 to 21 seconds once the model is loaded; the first call of a session loads it, which took 79 seconds. On a smaller machine, try `RA_OLLAMA_MODEL=qwen3:4b` or `llama3.2:3b`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | unset | Turns on Claude for planning and answering |
| `RA_MODEL` | `claude-opus-5-5` | Claude model id |
| `RA_LLM` | `auto` | `auto`, `claude`, `ollama` or `heuristic` |
| `RA_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `RA_OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `RA_EXTRA_DOCS` | unset | Extra `.md`, `.txt` or `.pdf` files or folders for `doc_search`, separated by `;` |
| `RA_OFFLINE` | off | `1` disables `web_search` and `wikipedia` |
| `RA_FAIL_TOOLS` | unset | Comma-separated tool names that fail on purpose, for demos |
| `RA_MAX_ITERATIONS` | `2` | Research rounds per question |
| `RA_DB_PATH` | `data/checkpoints.sqlite` | Checkpoint database |

### Adding your own documents

`doc_search` always reads `knowledge_base/*.md`. Point `RA_EXTRA_DOCS` at more files to search them too. PDFs are split into ~180-word passages and labelled with page number and chapter (from the PDF's bookmarks), so a citation reads like `Book title, p. 212 (Chapter 6)`. Files are read in place. Don't copy books or other copyrighted PDFs into the repo; `.gitignore` excludes `*.pdf`.

## Usage

```powershell
python main.py                          # chat on thread "default"
python main.py --thread rag-study       # start or resume a named thread
python main.py --thread rag-study --ask "How do you evaluate it?"
python main.py --offline                # local documents only
python demo.py                          # scripted demo for recording
```

Chat commands: `/sources`, `/history`, `/state`, `/threads`, `/thread <name>`, `/quit`.

To see persistence: ask something, type `/quit`, run `python main.py` again with the same `--thread`, and ask a follow-up such as "What are its limitations?". The planner resolves "its" from the saved conversation.

To see error handling: `$env:RA_FAIL_TOOLS="web_search"; python main.py`. The trace shows `web_search` failing, then a fallback tool running, and the answer notes the outage.

## Tests and eval

```powershell
python -m pytest -q       # 21 offline tests: routing, persistence, fallbacks, loop cap, Ollama client
python -m eval.run_eval   # retrieval hit rate and conversation checks from eval/cases.json
```

Both run without network access or an API key. The Ollama tests use a fake HTTP server. `python -m eval.run_eval --llm ollama` runs the conversation checks against the local model, and `--llm claude` against Claude (paid API calls).

## Project layout

```
research_agent/
  config.py      settings from RA_* environment variables
  state.py       the graph state: thread memory and per-turn fields
  tools.py       web_search, wikipedia, doc_search and the ToolRegistry
  reasoners.py   ClaudeReasoner (Anthropic SDK), OllamaReasoner (local model), HeuristicReasoner (offline)
  nodes.py       planner, researcher, evaluator, responder and the edge routers
  graph.py       StateGraph wiring, SQLite checkpointer, ResearchAgent wrapper
  cli.py         interactive chat with a per-node trace
knowledge_base/  Markdown notes searched by doc_search
eval/            eval cases and runner
tests/           pytest suite
demo.py          scripted demo
WRITEUP.md       architecture, design decisions, improvements
```
