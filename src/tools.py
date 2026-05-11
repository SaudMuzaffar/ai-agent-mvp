"""Tools the agent can call. Two only: get_current_time and calculate."""

from __future__ import annotations

import ast
import operator
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_SAFE_BIN_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def get_current_time(timezone: str) -> str:
    """Return the current time in the given IANA timezone as an ISO 8601 string."""
    try:
        tz = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return f"Error: unknown timezone '{timezone}'."
    return datetime.now(tz).isoformat(timespec="seconds")


def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression safely.

    Supports + - * / % ** //, unary +/-, parentheses, and numeric literals.
    Rejects anything else (no names, no calls, no attribute access).
    """
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree.body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"Error: {exc}"
    return str(value)


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric literals are allowed")
    if isinstance(node, ast.BinOp):
        op = _SAFE_BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator {type(node.op).__name__} not allowed")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unary operator {type(node.op).__name__} not allowed")
        return op(_eval_node(node.operand))
    raise ValueError(f"expression element {type(node).__name__} not allowed")


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current local time in a given IANA timezone (e.g. 'Asia/Tokyo', 'UTC').",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. 'Asia/Tokyo' or 'UTC'.",
                    }
                },
                "required": ["timezone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression. Supports + - * / % ** // and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression, e.g. '2 * (3 + 4)'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


TOOL_DISPATCH: dict[str, Callable[..., str]] = {
    "get_current_time": get_current_time,
    "calculate": calculate,
}


def run_tool(name: str, args: dict[str, Any]) -> str:
    """Dispatch a tool call by name, returning a string result."""
    func = TOOL_DISPATCH.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'."
    try:
        return func(**args)
    except TypeError as exc:
        return f"Error: bad arguments for {name}: {exc}"
