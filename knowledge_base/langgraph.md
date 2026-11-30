# LangGraph Notes

## What LangGraph is

LangGraph is an open-source library from the LangChain team for building stateful, multi-step applications with language models. An application is a graph: nodes are Python functions, edges decide which node runs next, and a shared state object flows through the graph. It is aimed at agents and workflows that need loops, branching and memory, which a straight chain of calls handles poorly.

## State and reducers

The state is usually a TypedDict or a Pydantic model. Each node receives the current state and returns a partial update. By default a returned key overwrites the old value. A reducer changes that: annotating a field as `Annotated[list, operator.add]` makes updates append instead of replace. The built-in `add_messages` reducer merges chat messages by id. Choosing which fields accumulate and which reset each turn is the main state design decision.

## Nodes and edges

`StateGraph.add_node(name, fn)` registers a node. `add_edge(a, b)` always goes from a to b. `add_conditional_edges(source, router, mapping)` calls a router function on the state after `source` runs and follows the edge whose key the router returns. `START` and `END` are special nodes marking entry and exit. A graph must be compiled with `.compile()` before it runs, and compilation checks that every edge points at a real node.

## Checkpointers and threads

A checkpointer saves a snapshot of the state after every node (a "super-step"). `InMemorySaver` keeps snapshots in memory, `SqliteSaver` writes them to a SQLite file and `PostgresSaver` targets Postgres for production. Every call passes a `thread_id` in `config["configurable"]`; snapshots are grouped by thread, so the same graph can serve many independent conversations. Reusing a thread id resumes that conversation, even after a process restart when a persistent saver is used. `graph.get_state(config)` returns the latest snapshot and `get_state_history` returns earlier ones, which enables time travel and debugging.

## Streaming

`graph.stream(input, config, stream_mode="updates")` yields each node's returned update as soon as the node finishes. `stream_mode="values"` yields the full state after each step, and `"messages"` streams model tokens. Streaming updates is a cheap way to show users which step an agent is on.

## Human in the loop

`interrupt()` inside a node pauses the graph and saves state; the caller resumes it later with `Command(resume=value)`. This needs a checkpointer, because the paused state has to live somewhere. Typical uses are approving a tool call or letting a person edit a draft before the agent continues.

## Loops and recursion limit

Conditional edges can point backwards, which is how agents retry or refine. Each run has a `recursion_limit` (25 by default) that stops runaway loops by raising `GraphRecursionError`. A well-designed loop also has its own explicit stop condition, such as a maximum number of research rounds stored in the state.

## Map-reduce with Send

A router can return a list of `Send(node, payload)` objects to run the same node several times in parallel with different inputs, then gather the results with a reducer. This suits fan-out research where each sub-question is handled independently.
