"""Provider clients and the normalized response type the loop consumes.

The agentic loop never imports the Anthropic SDK directly. It talks to any
object exposing ``create(messages, tools, system) -> Response``. ``AnthropicClient``
adapts the real SDK; ``MockClient`` replays scripted responses for offline runs
and tests. Both return the same :class:`Response`, whose content blocks mirror
the Anthropic wire format so they can be appended straight back into ``messages``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_MAX_TOKENS = 4096


class MissingAPIKeyError(RuntimeError):
    """Raised when a real API call is requested without ANTHROPIC_API_KEY set."""


@dataclass
class Response:
    """A normalized model turn: why it stopped and the content blocks it produced."""

    stop_reason: str
    content: list[dict[str, Any]]

    def text(self) -> str:
        """Concatenate the text blocks — the agent's plain-language answer."""
        return "".join(
            block["text"] for block in self.content if block.get("type") == "text"
        ).strip()


# --------------------------------------------------------------------------- #
# Content-block / response builders — used by scripts, the demo, and tests.
# --------------------------------------------------------------------------- #


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def tool_use_block(block_id: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": name, "input": tool_input}


def assistant_text(text: str) -> Response:
    """A terminal turn: plain text, no tool calls."""
    return Response(stop_reason="end_turn", content=[text_block(text)])


def assistant_tool_use(
    block_id: str, name: str, tool_input: dict[str, Any], text: str | None = None
) -> Response:
    """A turn that requests a tool call, optionally with a preamble."""
    content: list[dict[str, Any]] = []
    if text:
        content.append(text_block(text))
    content.append(tool_use_block(block_id, name, tool_input))
    return Response(stop_reason="tool_use", content=content)


class AnthropicClient:
    """Thin wrapper over the official ``anthropic`` SDK."""

    def __init__(self, model: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is not set. Export your key with "
                "`export ANTHROPIC_API_KEY=...`, or run with --mock for an offline demo."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "The 'anthropic' package is required for live runs. "
                "Install it with `pip install anthropic`, or use --mock."
            ) from exc

        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens

    def create(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str | None = None,
    ) -> Response:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "tools": tools,
            # Thinking off keeps every turn to text + tool_use blocks, which is
            # exactly what the loop appends back into the conversation.
            "thinking": {"type": "disabled"},
        }
        if system:
            kwargs["system"] = system
        message = self._client.messages.create(**kwargs)
        return _normalize(message)


def _normalize(message: Any) -> Response:
    """Convert an SDK message object into a plain-dict :class:`Response`."""
    content: list[dict[str, Any]] = []
    for block in message.content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            content.append(text_block(block.text))
        elif block_type == "tool_use":
            content.append(tool_use_block(block.id, block.name, dict(block.input)))
    return Response(stop_reason=message.stop_reason, content=content)


@dataclass
class MockClient:
    """Replays a scripted list of :class:`Response` objects, for offline use.

    Every ``create`` call pops the next scripted response and records the
    arguments it was given, so tests can assert on what the loop sent.
    """

    responses: list[Response]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str | None = None,
    ) -> Response:
        self.calls.append({"messages": messages, "tools": tools, "system": system})
        if not self.responses:
            raise RuntimeError("MockClient script exhausted: no scripted response left to return")
        return self.responses.pop(0)
