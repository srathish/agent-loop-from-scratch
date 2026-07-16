"""Tool registry, dispatch, and JSON-schema definitions.

Each tool is a small, side-effect-explicit function paired with an Anthropic
tool schema. The registry knows how to hand those schemas to the model and how
to route a ``tool_use`` block back to the right handler.
"""

from __future__ import annotations

import ast
import operator
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

# Tool output is fed straight back into the model's context, so cap it to keep
# a single result from blowing the context window on a large file or web page.
MAX_OUTPUT_CHARS = 4000

# Ceiling on exponents in the calculator. `2 ** 10 ** 9` is a valid arithmetic
# expression that would otherwise hang the process computing a giant integer.
MAX_EXPONENT = 1000

ToolHandler = Callable[[dict[str, Any]], str]


@dataclass(frozen=True)
class Tool:
    """A named handler plus the JSON schema the model sees."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler


@dataclass(frozen=True)
class ToolResult:
    """Outcome of a dispatch, carrying the error flag the API needs."""

    content: str
    is_error: bool = False


class ToolRegistry:
    """Holds the available tools and routes calls to them."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """The tool list passed to the Messages API on every request."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]

    def dispatch(self, name: str, tool_input: dict[str, Any]) -> ToolResult:
        """Run a tool, converting any failure into an error result.

        Tool failures are returned to the model (with ``is_error``) rather than
        raised, so the agent can read the message and recover on the next turn.
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"Unknown tool: {name!r}", is_error=True)
        try:
            return ToolResult(tool.handler(tool_input))
        except Exception as exc:  # noqa: BLE001 - surfaced to the model, not swallowed
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)


# --------------------------------------------------------------------------- #
# calculator — safe arithmetic via the `ast` module (no eval).
# --------------------------------------------------------------------------- #

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda base, exp: _guarded_pow(base, exp),
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _guarded_pow(base: Any, exp: Any) -> Any:
    if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT:
        raise ValueError(f"exponent {exp} exceeds the limit of {MAX_EXPONENT}")
    return operator.pow(base, exp)


def safe_eval(expression: str) -> float:
    """Evaluate an arithmetic expression without executing arbitrary code.

    Only numeric literals and the binary/unary operators in the maps above are
    allowed. Names, calls, attribute access, and everything else raise
    ``ValueError`` — so ``__import__('os')`` or ``abs(-1)`` are rejected before
    any evaluation happens.
    """
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        # bool is a subclass of int; exclude it so `True + 1` is rejected.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"unsupported literal: {node.value!r}")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    raise ValueError(f"unsupported expression: {type(node).__name__}")


def _calculator(tool_input: dict[str, Any]) -> str:
    expression = tool_input["expression"]
    return str(safe_eval(expression))


# --------------------------------------------------------------------------- #
# read_file / list_directory / fetch_url
# --------------------------------------------------------------------------- #


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [truncated, {len(text)} chars total]"


def _read_file(tool_input: dict[str, Any]) -> str:
    path = tool_input["path"]
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return _truncate(handle.read())


def _list_directory(tool_input: dict[str, Any]) -> str:
    path = tool_input.get("path", ".")
    entries = sorted(os.listdir(path))
    if not entries:
        return "(empty directory)"
    lines = []
    for name in entries:
        marker = "/" if os.path.isdir(os.path.join(path, name)) else ""
        lines.append(f"{name}{marker}")
    return "\n".join(lines)


def _fetch_url(tool_input: dict[str, Any]) -> str:
    url = tool_input["url"]
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are supported")
    request = urllib.request.Request(url, headers={"User-Agent": "agent-loop-from-scratch/0.1"})
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - scheme checked above
        raw = response.read(MAX_OUTPUT_CHARS * 4)
    return _truncate(raw.decode("utf-8", errors="replace"))


def build_default_registry() -> ToolRegistry:
    """Register the four tools the CLI agent ships with."""
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="calculator",
            description=(
                "Evaluate a basic arithmetic expression (e.g. '(2 + 3) * 4'). "
                "Supports + - * / // % ** and parentheses over numbers only."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to evaluate.",
                    }
                },
                "required": ["expression"],
            },
            handler=_calculator,
        )
    )
    registry.register(
        Tool(
            name="read_file",
            description="Read a UTF-8 text file from the local filesystem and return its contents.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read."}
                },
                "required": ["path"],
            },
            handler=_read_file,
        )
    )
    registry.register(
        Tool(
            name="list_directory",
            description="List the entries of a directory. Directories are suffixed with '/'.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to list (defaults to the current directory).",
                    }
                },
                "required": [],
            },
            handler=_list_directory,
        )
    )
    registry.register(
        Tool(
            name="fetch_url",
            description="Fetch the body of an http(s) URL. Long responses are truncated.",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The http or https URL to fetch."}
                },
                "required": ["url"],
            },
            handler=_fetch_url,
        )
    )
    return registry
