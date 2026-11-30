# Agent Design Patterns

## ReAct

ReAct (reason and act) interleaves reasoning with tool calls: the model thinks about what to do, calls a tool, reads the observation and repeats until it can answer. It is flexible and simple to build, but the model decides every step, so cost and latency are hard to predict and the loop can wander.

## Plan and execute

A planner first writes a list of steps, then an executor runs them, often with a cheaper model or plain code. Separating planning from execution makes behaviour easier to inspect and test, and lets the system re-plan when results come back thin. The trade-off is less flexibility mid-execution than ReAct.

## Reflection and evaluation

An evaluator step checks the work before the agent answers. It can be a model acting as a critic or a deterministic check such as "did every sub-question return at least one source". If the check fails, the graph loops back to planning with a description of the gaps. A cap on the number of rounds prevents endless loops.

## Tool design

Tools work best with narrow, clearly described purposes and simple inputs such as a single query string. Tool errors should come back as data the agent can reason about, not as exceptions that crash the run. A fallback order (for example web search, then an encyclopedia, then local documents) keeps the agent useful when one service is down.

## Memory

Short-term memory is the conversation and working state of the current thread. Long-term memory persists facts across threads, for example user preferences stored in a database. Agents also need a policy for what to forget, because unbounded history grows token cost and can confuse the model.

## Grounding and citations

Research agents should answer only from retrieved evidence and cite it. Numbered citations that map to a source list let readers verify claims. A post-processing step can drop citation numbers that do not match any retrieved source, which catches a common model mistake.

## Failure handling

Common failure modes are tool timeouts, rate limits, empty search results, malformed model output and model refusals. Good agents degrade gracefully: retry with a different tool, fall back to a simpler strategy, tell the user what failed, and never lose the saved conversation state.
