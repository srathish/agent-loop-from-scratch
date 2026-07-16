"""The canonical agentic loop, provider-agnostic.

    send conversation -> if the model asks for tools, run them and append the
    results -> repeat, until the model answers with plain text or the iteration
    budget is exhausted.

Nothing here imports a specific provider. It depends only on a ``client`` that
returns a :class:`~agent_loop.client.Response` and a
:class:`~agent_loop.tools.ToolRegistry` that can produce schemas and dispatch calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .client import Response
from .tools import ToolRegistry

EventHandler = Callable[[str, dict[str, Any]], None]


class _Client(Protocol):
    def create(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str | None = ...,
    ) -> Response: ...


@dataclass
class LoopResult:
    """The outcome of a run.

    ``text`` is the final answer, or ``None`` when the loop hit its iteration
    limit without one. ``messages`` is the full conversation, useful for
    inspection and testing.
    """

    text: str | None
    stop_reason: str  # "completed" | "max_iterations"
    iterations: int
    messages: list[dict[str, Any]]


def run_agent(
    client: _Client,
    registry: ToolRegistry,
    task: str,
    *,
    system: str | None = None,
    max_iterations: int = 10,
    on_event: EventHandler | None = None,
) -> LoopResult:
    """Drive the agentic loop until the model stops calling tools."""

    def emit(kind: str, **data: Any) -> None:
        if on_event is not None:
            on_event(kind, data)

    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    emit("user", text=task)

    for iteration in range(1, max_iterations + 1):
        response = client.create(
            messages=messages, tools=registry.schemas(), system=system
        )
        messages.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.get("type") == "text" and block["text"].strip():
                emit("assistant", text=block["text"])

        # Plain-text response (end_turn / stop_sequence / anything non-tool):
        # the model is done.
        if response.stop_reason != "tool_use":
            return LoopResult(
                text=response.text(),
                stop_reason="completed",
                iterations=iteration,
                messages=messages,
            )

        # Execute every requested tool, then return all results in one user
        # message — the API expects a matching tool_result per tool_use block.
        tool_results: list[dict[str, Any]] = []
        for block in response.content:
            if block.get("type") != "tool_use":
                continue
            emit("tool_call", name=block["name"], input=block["input"])
            result = registry.dispatch(block["name"], block["input"])
            emit(
                "tool_result",
                name=block["name"],
                content=result.content,
                is_error=result.is_error,
            )
            tool_result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": result.content,
            }
            if result.is_error:
                tool_result["is_error"] = True
            tool_results.append(tool_result)

        messages.append({"role": "user", "content": tool_results})

    return LoopResult(
        text=None,
        stop_reason="max_iterations",
        iterations=max_iterations,
        messages=messages,
    )
