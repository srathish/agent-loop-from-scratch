"""A tool-calling LLM agent built from scratch on the raw Anthropic Messages API.

Public surface:

- :func:`run_agent` / :class:`LoopResult` — the provider-agnostic agentic loop.
- :class:`ToolRegistry` / :func:`build_default_registry` — tool schemas and dispatch.
- :class:`AnthropicClient` / :class:`MockClient` / :class:`Response` — provider clients.
"""

from .client import (
    AnthropicClient,
    MissingAPIKeyError,
    MockClient,
    Response,
    assistant_text,
    assistant_tool_use,
)
from .loop import LoopResult, run_agent
from .tools import Tool, ToolRegistry, ToolResult, build_default_registry, safe_eval

__version__ = "0.1.0"

__all__ = [
    "AnthropicClient",
    "MockClient",
    "MissingAPIKeyError",
    "Response",
    "assistant_text",
    "assistant_tool_use",
    "run_agent",
    "LoopResult",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "build_default_registry",
    "safe_eval",
]
