"""Command-line entry point: ``python -m agent_loop "your task"``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .client import AnthropicClient, MissingAPIKeyError, MockClient, Response
from .client import assistant_text, assistant_tool_use
from .loop import run_agent
from .tools import build_default_registry


def _demo_script() -> list[Response]:
    """A two-turn conversation showing the loop without any API key.

    The model 'decides' to call the calculator, reads the result, then answers.
    """
    return [
        assistant_tool_use(
            "toolu_demo",
            "calculator",
            {"expression": "(2 + 3) * 4"},
            text="I'll work that out with the calculator tool.",
        ),
        assistant_text("(2 + 3) * 4 = 20."),
    ]


def _trace(kind: str, data: dict[str, Any]) -> None:
    """Render loop events as a readable trace on stderr."""
    if kind == "tool_call":
        print(f"  -> {data['name']}({json.dumps(data['input'])})", file=sys.stderr)
    elif kind == "tool_result":
        marker = "!!" if data["is_error"] else "="
        print(f"     {marker} {data['content']}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent_loop",
        description="A tool-calling agent built on the raw Anthropic Messages API.",
    )
    parser.add_argument("task", nargs="?", help="The task for the agent to work on.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run a scripted offline demo (no API key required).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum model<->tool round trips before giving up (default: 10).",
    )
    args = parser.parse_args(argv)

    registry = build_default_registry()

    if args.mock:
        task = args.task or "What is (2 + 3) * 4?"
        client: Any = MockClient(_demo_script())
    else:
        if not args.task:
            parser.error("a task is required (or pass --mock for the offline demo)")
        try:
            client = AnthropicClient()
        except MissingAPIKeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        task = args.task

    result = run_agent(
        client, registry, task, max_iterations=args.max_iterations, on_event=_trace
    )

    if result.stop_reason == "max_iterations":
        print(
            f"error: stopped after {result.iterations} iterations without a final answer.",
            file=sys.stderr,
        )
        return 1

    print(result.text)
    return 0
