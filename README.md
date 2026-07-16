# agent-loop-from-scratch

I built this to understand the tool-calling agent loop by writing it myself,
against the raw [Anthropic Messages API](https://docs.anthropic.com/en/api/messages) —
no LangChain, no agent framework, no orchestration library. It's the smallest
honest implementation of the pattern that sits underneath every "AI agent"
product: the model asks for a tool, my code runs it, I feed the result back,
and the model keeps going until it has an answer.

It ships with four tools (`calculator`, `read_file`, `list_directory`,
`fetch_url`), a real Anthropic client, a mock client that replays scripted
responses so the whole thing runs (and is tested) with zero API keys, and a
small CLI.

```console
$ python -m agent_loop --mock "What is (2 + 3) * 4?"
  -> calculator({"expression": "(2 + 3) * 4"})
     = 20
(2 + 3) * 4 = 20.
```

## The loop

The entire idea is one `while` loop. Send the conversation; if the response
contains `tool_use` blocks, run each tool and append `tool_result` blocks;
repeat. Stop when the model replies with plain text, or when a hard iteration
cap is hit.

```mermaid
flowchart TD
    A[User task] --> B[client.create messages + tools]
    B --> C{stop_reason == tool_use?}
    C -- no --> D[Return final text]
    C -- yes --> E[Dispatch each tool_use via the registry]
    E --> F[Append tool_result blocks as a user message]
    F --> G{iteration < max?}
    G -- yes --> B
    G -- no --> H[Stop: max_iterations]
```

The same thing in ASCII, since that's what actually renders in a terminal:

```
 task ─▶ create() ─▶ tool_use? ──no──▶ final text
            ▲            │
            │           yes
            │            ▼
            └── run tools, append tool_result blocks (bounded by max_iterations)
```

### Module layout

| File | Responsibility |
|------|----------------|
| `agent_loop/loop.py` | The agentic loop. Provider-agnostic — imports no SDK. |
| `agent_loop/client.py` | `AnthropicClient` (real SDK wrapper) + `MockClient` (scripted replay) + the normalized `Response`. |
| `agent_loop/tools.py` | Tool registry, dispatch, JSON schemas, and the `ast`-based calculator. |
| `agent_loop/cli.py` | Argument parsing, the `--mock` demo, and the live trace. |
| `agent_loop/__main__.py` | Makes `python -m agent_loop` work. |

## Design decisions

**Why no framework.** The point was to learn the loop, and frameworks hide
exactly the part worth understanding. The loop is about 40 lines
(`agent_loop/loop.py`); a framework would have replaced those 40 lines with a
dependency and a mental model I didn't write. For a real product a framework
can earn its keep, but here it would have defeated the purpose.

**Why the loop is provider-agnostic.** `loop.py` never imports `anthropic`. It
talks to any object with `create(messages, tools, system) -> Response`, where
`Response` is a small dataclass whose content blocks mirror the Anthropic wire
format. That single seam is what makes the `MockClient` possible: the tests and
the offline demo drive the *real* loop with scripted turns, so the control flow
I care about is exercised without a network call or a key. Swapping in another
provider means writing one more adapter, not touching the loop.

**Why an `ast`-based calculator instead of `eval`.** `eval` on model-generated
strings is remote code execution waiting to happen — `__import__('os').system(...)`
is a one-liner. Instead the calculator parses the expression with `ast.parse`
and walks the tree, allowing only numeric literals and a fixed set of
arithmetic operators. Names, calls, and attribute access are rejected before
anything is evaluated. There's also a cap on exponents, because `2 ** 10**9` is
valid arithmetic that would otherwise hang the process. This is the one tool
where "the model controls the input" and "we run it" meet, so it's the one that
gets the paranoid treatment.

## Quickstart

Python 3.11+. The only runtime dependency is `anthropic`, and you only need it
for live runs.

### Without an API key (offline demo)

Nothing to install — the mock path uses the standard library only:

```console
$ python -m agent_loop --mock "What is (2 + 3) * 4?"
```

This replays a scripted two-turn conversation: the model calls `calculator`,
reads `20`, and answers. It's the same loop the live client runs.

### With an API key (live)

```console
$ pip install -r requirements.txt
$ export ANTHROPIC_API_KEY=sk-ant-...
$ python -m agent_loop "Read requirements.txt and tell me what it depends on"
```

The model is configurable via `ANTHROPIC_MODEL` (default `claude-sonnet-5`).
If `ANTHROPIC_API_KEY` is unset, a live run prints a clear, friendly error
pointing you at `--mock` rather than a stack trace.

## How I know it works

The test suite uses only the standard library's `unittest` plus the
`MockClient`, so it runs with zero `pip install` and zero keys:

```console
$ python3 -m unittest discover -s tests -v
```

It covers:

- **Tool dispatch** — every tool resolves; unknown tools return an error result
  rather than raising; `read_file` / `list_directory` work against temp files.
- **Calculator safety** — rejects `__import__`, bare names, function calls,
  attribute access, and oversized exponents, while still computing real
  arithmetic.
- **Loop termination on plain text** — a single text response ends the loop.
- **Tool-then-answer** — a `tool_use` turn runs the tool and continues to a
  final answer.
- **`tool_result` shaping** — the message the loop sends back carries the right
  `tool_use_id`, content, and `is_error` flag.
- **Max-iteration cutoff** — a client that always asks for a tool stops at the
  budget instead of looping forever.

I also run `python3 -m py_compile` on every module as a syntax gate.

## Limitations

This is a learning project, and it's honest about what it isn't:

- **No streaming.** Responses are collected whole. Fine for a CLI, not for a
  chat UI that wants tokens as they arrive.
- **No extended thinking.** The live client disables it deliberately so every
  turn is just text and `tool_use` blocks — that keeps the loop simple, at the
  cost of the model's reasoning traces.
- **Tools are unsandboxed** beyond the calculator. `read_file` and
  `list_directory` can touch any path the process can, and `fetch_url` makes
  real network requests (http/https only). There's no path allow-listing or
  approval gate — don't point it at a task where that matters.
- **No retries or rate-limit handling** beyond what the SDK does by default.
- **Single conversation, no persistence.** State lives in memory for one run.
- **The provider abstraction is deliberately thin.** It covers text and
  `tool_use` blocks — enough for this agent, not the full Messages API surface.
