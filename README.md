# Research assistant agent (LangGraph)

A research agent built with LangGraph. You ask a question. The agent plans which tools to call, runs them at the same time to gather evidence from the web, Wikipedia and local documents, checks whether it found enough, and answers with numbered citations. By default it checks each model claim against the evidence and checks citations in extractive summaries by word and number overlap. It saves the conversation to SQLite after every step, so a follow-up like "what are its limitations?" knows what "its" means, even after a restart.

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

If Ollama or the chat model is missing, the agent starts with the heuristic reasoner. Web search is enabled by default. Use `python main.py --offline` for local documents only. For written answers from a local model, [install Ollama](https://ollama.com/download) and run `ollama pull qwen3:8b` first. The first line of output says which reasoner is in use.

## Example run

This run uses BM25 on the bundled notes in a fresh thread. Two searches return six hits from five sections. The answer cites the two sections dedicated to the subjects.

```powershell
$env:RA_RETRIEVAL = "bm25"
python main.py --offline --llm heuristic --thread example --ask "Compare ERP and MES"
```

```text
reasoner: offline heuristic | tools: doc_search | docs: 26 chunks from 4 files
doc_search: BM25 | citation check: lexical
[planner] route=research  topic='ERP'
         New question, so gather fresh evidence. Planned 2 tool calls.
         -> doc_search('ERP')
         -> doc_search('MES')
[researcher] ok   doc_search('ERP') -> 3 results (0.0s)
[researcher] ok   doc_search('MES') -> 3 results (0.0s)
         sources this turn: 5, gaps: []
[evaluator] round 1 -> respond
[responder] answer written

- **ERP**: An enterprise resource planning (ERP) system is the business backbone of a company [1]. In manufacturing, the ERP holds the bill of materials, routings, material requirements planning (MRP) and the master production schedule [1].
- **MES**: A manufacturing execution system (MES) manages work on the shop floor [4]. MES data is the basis for metrics such as overall equipment effectiveness (OEE) [4].

(Offline heuristic mode: this is an extractive summary. Run Ollama with a model for a written answer.)

Sources:
[1] Manufacturing Software: ERP, WMS and MES: ERP - knowledge_base/manufacturing_systems.md#erp
[4] Manufacturing Software: ERP, WMS and MES: MES - knowledge_base/manufacturing_systems.md#mes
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

1. **Planner.** It reads the question, the conversation so far and the sources already found, then plans a round of tool calls. A plan is a list of `{tool, query}` steps. Greetings and source lists skip research. A recap can also use conversation memory. The first round always includes a local document search, even if the model didn't plan one.
2. **Researcher.** It runs the round's searches in parallel and assigns citation numbers in plan order. After a tool failure, it keeps trying fallbacks until one returns a nonempty passage or the options run out. An empty primary search goes to the evaluator as a gap.
3. **Evaluator.** For comparisons it checks each subject separately. For other questions it counts passages that share words with the topic or question, plus the strongest qualifying embedding match from a direct local search. It retries when it has no evidence, or when some searches came up empty and fewer than three sources qualified. The default limit is two rounds.
4. **Responder.** It writes the answer from the sources that mention the subject, then checks it sentence by sentence. With the local model writing answers, the same model judges whether the sources support each sentence, cited or not, and sentences no source supports are left out. With the offline reasoner, a cited source must contain at least 40% of the sentence's content words and every standalone number written in digits. If all citations on a sentence fail, the verifier looks for a replacement. The lexical check can leave the sentence uncited. The model check can delete it. The answer notes how many sentences lost all their citations and how many it left out, and lists only the sources it cites. The trace shows every change, including moved citations and single citations dropped from a sentence that keeps others. A recap or a list of sources answers from memory, so it skips the support check, and a citation number no source has is still removed.

The planner and responder call a reasoner, not a model directly. `OllamaReasoner` uses a local model, and its plan is checked against a Pydantic schema. `HeuristicReasoner` uses rules and needs nothing installed. If a model call fails or returns an invalid plan, that step falls back to the heuristic.

The tools are:

| Tool | Searches | Falls back to |
| --- | --- | --- |
| `web_search` | web search providers through `ddgs` | `wikipedia`, then `doc_search` |
| `wikipedia` | the Wikipedia search API | `web_search`, then `doc_search` |
| `doc_search` | local Markdown and PDF files, ranked with BM25 plus embeddings when the embedding model is pulled | nothing, since it runs locally |

The state has two parts. Thread memory (`messages`, `sources`, `topic`, `subject`) grows across turns. Per-turn fields, such as `plan`, `iteration`, `gaps`, `errors` and `tool_log`, start empty for each question. A `SqliteSaver` checkpointer stores the state under a `thread_id` after every node.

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

You need Python 3.11 or newer, because a pinned dependency (`fonttools`) requires it. I tested on Python 3.13 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate` and use `cp` instead of `copy`.

### Choosing the model

With `RA_LLM=auto`, the default, the agent uses the first reasoner available:

1. **A local model through Ollama** (`qwen3:8b` by default), when the Ollama app is running and the model is pulled. With the default address, model calls stay on your machine. Web tools send search queries to external services.
2. **The offline heuristic reasoner.** It plans with rules and answers with the most relevant sentences from the sources, with citations. It needs nothing installed.

The first line of output names the reasoner in use and, if the agent fell back, why. The second names how `doc_search` ranks and which citation check runs.

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text   # optional, about 274 MB: doc_search also matches by meaning
python main.py          # prints "reasoner: local Ollama (qwen3:8b)"
```

With `nomic-embed-text` pulled, `doc_search` ranks chunks by BM25 and by embedding similarity, and merges the two rankings with reciprocal rank fusion. The first search embeds every chunk and caches the vectors in `data/embeddings/`. Later searches rebuild damaged entries, and a cache write failure leaves the live results available. Without the model, `doc_search` uses BM25 alone.

The [eval results](#tests-and-eval) give local answer times for each verification setting. First use can take longer while Ollama loads models and embeds new documents. Online turns also wait for search providers. For smaller machines, set `RA_OLLAMA_MODEL` to a model you have pulled, such as `qwen3:4b`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RA_LLM` | `auto` | `auto`, `ollama` or `heuristic` |
| `RA_OLLAMA_MODEL` | `qwen3:8b` | Ollama model name |
| `RA_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server address. The IPv4 loopback address avoids an IPv6 connection delay seen with `localhost` on Windows |
| `RA_EXTRA_DOCS` | unset | Extra `.md`, `.txt` or `.pdf` files or folders for `doc_search`, separated by `;` |
| `RA_OFFLINE` | off | `1` turns off `web_search` and `wikipedia` |
| `RA_FAIL_TOOLS` | unset | Comma-separated tool names that fail on purpose, for demos |
| `RA_MAX_ITERATIONS` | `2` | Research rounds per question, at least 1 |
| `RA_MAX_RESULTS` | `3` | Results each tool returns per call, at least 1 |
| `RA_VERIFY` | `auto` | How answers are checked against sources: `model` (the local model judges claims), `lexical` (shared words and numbers), `off`, or `auto` (`model` when the local model writes the answer, else `lexical`) |
| `RA_RETRIEVAL` | `auto` | `doc_search` ranking: `auto` (embeddings when the model is pulled), `hybrid` or `bm25` |
| `RA_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for `doc_search` |
| `RA_MIN_SIMILARITY` | `0.6` | Embedding matches below this cosine similarity are ignored |
| `RA_DB_PATH` | `data/checkpoints.sqlite` | Checkpoint database |

### Adding your own documents

`doc_search` always reads the Markdown, text and PDF files in `knowledge_base/`. Point `RA_EXTRA_DOCS` at more files to search them too. Repeated paths are indexed once. Repeated Markdown headings get distinct anchors. Files with the same short name use extra directory names for display. The saved identity uses a hash of the resolved path and the section or page, so changing the order of the paths preserves citation numbers. The agent splits PDFs into passages of about 180 words and labels each with its page number and chapter, taken from the PDF's bookmarks, so a citation reads like `Book title, p. 212 (Chapter 6)`. It reads files in place. Don't copy books or other copyrighted PDFs into the repo; `.gitignore` excludes `*.pdf`.

## Usage

```powershell
python main.py                          # chat on thread "default"
python main.py --thread rag-study       # start or resume a named thread
python main.py --thread rag-study --ask "How do you evaluate it?"
python main.py --offline                # local documents only
python main.py --llm heuristic          # use rule-based answers, embeddings may still run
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

For a two-way comparison, the evaluator checks each subject separately. Three ERP results still leave a gap if none mentions the other subject. The planner tries a new search for the missing side within the existing round limit. If a gap remains, the answer names it and quotes the side it could find. If neither side has evidence, the agent says so. A follow-up like "How does it compare to WMS?" uses the saved subject. After an explicit comparison of two new names, the heuristic treats the first as the subject.

This check recognizes common forms such as "A vs B", "compare A and B" and "the difference between A and B". It drops openers such as "When should I use", so "When should I use RAG versus finetuning?" compares RAG and finetuning. Each subject must be a name of at most four words, without commas, "and" or "or". Anything else gets an ordinary answer instead: "Compare the pros and cons of BM25" is a question about BM25, not about "pros" and "cons". The check looks for the subject's words in a passage or section heading. Alternate names can be missed, and a passing mention can still count.

### When a model leaves out a citation

With model verification enabled, the agent selects one or two passages that match the claim's words and numbers. It adds citations only if the verifier confirms that those passages support the claim on their own. A sentence can stay uncited if only the broader evidence passes the check. If the verifier fails, the agent discards the draft, gives an offline summary with word and number checks, and reports the fallback.

The verifier skips recognized lead-ins, standalone questions, application notes and narrowly defined abstentions. The answer prompt asks for "I couldn't find sources that answer this." when nothing answers the question. For a missing part of an explicit multi-part question it can say "The sources don't cover pricing." A longer or ambiguous statement is checked as a claim. The same parser supplies citation numbers to the source list, `/evidence` and the evals.

### Things to try

| To see | Do this |
| --- | --- |
| A multi-step query | Ask "What is LangGraph and how does it keep state between steps?". The planner plans several tool calls, and the trace shows each one |
| State across turns | Then ask "How does it compare to a plain ReAct loop?". The planner works out what "it" means from the conversation |
| Persistence after a restart | Type `/quit`, run `python main.py` again with the same `--thread`, and type `/history` |
| Error handling | Run `$env:RA_FAIL_TOOLS="web_search"; python main.py`. The trace shows `web_search` failing and a fallback tool running, and the answer notes the outage |
| Small talk | Type "hi". The agent replies without searching or listing sources |

`python demo.py` runs all of these in order: a question, a follow-up, a restart, a simulated `web_search` outage and a source list from memory. With `RA_OFFLINE=1`, the outage step becomes a local search.

## Tests and eval

Run these commands from the repository root. The example uses only the four bundled notes. The tests use simulated services and run without Ollama.

```powershell
python -m pytest -q                              # 306 tests
$env:PYTHON_DOTENV_DISABLED = "1"                # ignore local file overrides for this run
$env:RA_EXTRA_DOCS = ""
$env:RA_RETRIEVAL = "bm25"
python -m eval.run_eval                          # baseline, exits 1 on the six misses below
$env:RA_RETRIEVAL = "hybrid"                     # requires nomic-embed-text
python -m eval.benchmark
python -m eval.run_eval
python -m eval.run_eval --end-to-end
python -m eval.run_eval --llm ollama --end-to-end
python -m eval.quality --judge-only
python -m eval.quality --llm heuristic --verify lexical
python -m eval.quality --llm ollama --verify off
python -m eval.quality --llm ollama --verify lexical
python -m eval.quality --llm ollama --verify auto
```

The evals disable web tools, isolate conversation databases and reuse the document embedding cache. They flag research turns without a successful lookup, unavailable requested models, verification failures and retrieval downgrades. Chat can still fall back when a service fails. Quality reports go in `data/eval/`. To continue a stopped run, use `python -m eval.quality --resume <file.partial.jsonl>`. It checks case order, indexed passages, system prompts, judge and recorded settings before appending. It refuses to overwrite a completed report.

### Retrieval and conversation

The behaviour eval in `eval/cases.json` checks whether any of the top three local hits has the expected filename and section. A no-match case requires a successful search with no results. The conversation cases check routing, follow-up queries, citations and small talk.

| Check | BM25 only | BM25 + embeddings |
| --- | --- | --- |
| Keyword retrieval | 15/15 | 15/15 |
| Paraphrase retrieval | 6/12 | 12/12 |
| No match | 3/3 | 3/3 |
| Heuristic conversation turns | 8/8 | 8/8 |

The `--end-to-end` option asks each retrieval question in a fresh conversation. It checks the citations in the answer body and requires an explicit abstention for unrelated questions. With embeddings, the heuristic and `qwen3:8b` both score 15/15, 12/12 and 3/3, and 8/8 on conversation turns. Three additional probes run only when the index contains PDF pages. They were written for an AI engineering book and accept any PDF page, so use that result only as a check that retrieval reaches the PDF.

BM25 precomputes term weights when it builds the index. Hybrid search scores normalized document vectors together with NumPy. It keeps the last 128 query vectors in memory and ranks the passages again on each search. The benchmark reports the first pass separately because it includes embedding requests.

### Answer quality

The quality eval in `eval/quality_cases.json` asks 44 questions with hybrid retrieval. Of those, 39 have expected sections, one is a follow-up about LangGraph limitations without an expected section, and four are outside the notes. The judge checks each cited claim against its citations and uncited claims against the passages retrieved on that turn. An answer is faithful when it makes at least one claim and every claim passes. Answers that only abstain are excluded.

Each row measures one run with the same notes and retrieval settings. Mean time covers the final question in each case, including any verification. It excludes setup turns and the separate evaluation judge.

| Reasoner and citation check | Cited claims supported | Uncited claims supported | Faithful answers | Relevant answers | Mean time per question |
| --- | --- | --- | --- | --- | --- |
| Offline heuristic, `lexical` | 163/163 | none | 40/40 | 44/44 | 0.1 s |
| `qwen3:8b`, `off` | 84/84 | 20/20 | 40/40 | 44/44 | 3.8 s |
| `qwen3:8b`, `lexical` | 82/82 | 20/20 | 40/40 | 44/44 | 3.7 s |
| `qwen3:8b`, `model` (the `auto` default) | 100/100 | 2/2 | 40/40 | 44/44 | 6.2 s |

With the current prompt, all three `qwen3:8b` settings reach 40/40, so this set no longer shows a faithfulness gain from the `model` check. What it still changes is citations: 2 claims are left uncited instead of 20. The judge agrees with all 20 hand labels in `eval/judge_cases.json`.

## Known limitations

- Regular expressions decide whether a question asks for a recap, a source list or a comparison, and what its subjects are. They cover the common English forms. Another wording can be misread, for example a source-list request that names a topic ("Which sources did you cite in your last answer about ERP?") starts a new search.
- Lexical verification checks word overlap and numbers written as digits. It can miss a contradiction that reuses a source's words, and it leaves uncited claims alone.
- The same 8B model writes, verifies and grades model answers. The cases also informed prompt changes. These scores measure regression coverage on a small, familiar set. They cannot establish correctness on new questions or show how much useful detail an answer omits.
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
  citations.py   answer bodies, sentence splitting and citation numbers
  grounding.py   lexical support, the citation check and the model judge
  ollama_http.py shared connection pool for Ollama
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
