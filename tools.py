"""
Tool definitions and implementations for the gateway agent.

Tools:
  calculator     — safe arithmetic evaluation
  read_file      — read local file content
  write_file     — write content to a file
  web_search     — search the web (stub — plug in SerpAPI / Tavily)
  run_shell      — run a shell command
  switch_model   — change the active model mid-conversation
  list_models    — show available gateway models by provider
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

# ── Tool JSON schemas (Anthropic format) ─────────────────────────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "calculator",
        "description": "Evaluate a safe arithmetic expression. Supports +, -, *, /, **, %, parentheses.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression, e.g. '(3 + 4) * 2'"},
            },
            "required": ["expression"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the content of a local file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to read."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write text content to a local file, creating parent directories if needed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Destination file path."},
                "content": {"type": "string", "description": "Text content to write."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web for current information. Returns a list of results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "num_results": {"type": "integer", "description": "Number of results (default 5).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command and return its stdout + stderr. Timeout: 30s.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "switch_model",
        "description": (
            "Switch to a different AI model for subsequent responses. "
            "Use provider/model format: 'anthropic/claude-opus-4-7', 'openai/gpt-4o', "
            "'google/gemini-2.5-pro', 'xai/grok-3', 'deepseek/deepseek-r2', "
            "'groq/llama-4-scout-17b-16e-instruct', 'mistral/mistral-large-latest'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "New model ID in provider/model format."},
                "reason": {"type": "string", "description": "Why you are switching models."},
            },
            "required": ["model"],
        },
    },
    {
        "name": "list_models",
        "description": "List available models through the Vercel AI Gateway by provider.",
        "input_schema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": "Filter by provider slug (e.g. 'anthropic', 'openai', 'google'). Leave empty for all.",
                    "default": "",
                },
            },
        },
    },
]

# ── Implementations ───────────────────────────────────────────────────────────

# Cost table: $/1M input tokens (approximate, from public pricing)
_COSTS: dict[str, float] = {
    "anthropic/claude-opus-4-7":      5.00,
    "anthropic/claude-opus-4-6":      5.00,
    "anthropic/claude-sonnet-4-6":    3.00,
    "anthropic/claude-haiku-4-5":     1.00,
    "openai/gpt-4o":                  2.50,
    "openai/gpt-4o-mini":             0.15,
    "openai/gpt-5":                  15.00,
    "google/gemini-2.5-pro":          1.25,
    "google/gemini-2.5-flash":        0.15,
    "xai/grok-3":                     3.00,
    "deepseek/deepseek-r2":           0.14,
    "groq/llama-4-scout-17b-16e-instruct": 0.11,
    "mistral/mistral-large-latest":   2.00,
}

# Known models by provider
_MODELS: dict[str, list[str]] = {
    "anthropic": [
        "anthropic/claude-opus-4-7",
        "anthropic/claude-opus-4-6",
        "anthropic/claude-sonnet-4-6",
        "anthropic/claude-haiku-4-5",
    ],
    "openai": [
        "openai/gpt-5",
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "openai/o3",
        "openai/o4-mini",
    ],
    "google": [
        "google/gemini-2.5-pro",
        "google/gemini-2.5-flash",
        "google/gemini-2.0-flash",
    ],
    "xai": ["xai/grok-3", "xai/grok-3-mini", "xai/grok-4"],
    "deepseek": ["deepseek/deepseek-r2", "deepseek/deepseek-v3"],
    "groq": ["groq/llama-4-scout-17b-16e-instruct", "groq/llama-4-maverick-17b-128e-instruct"],
    "mistral": ["mistral/mistral-large-latest", "mistral/mistral-small-latest"],
    "perplexity": ["perplexity/sonar-pro", "perplexity/sonar-reasoning"],
    "cerebras": ["cerebras/llama-4-scout-17b"],
}


def run_tool(name: str, inputs: dict, model_ref: list[str]) -> str:
    """
    Dispatch a tool call. model_ref is a mutable 1-element list so switch_model
    can update it in place (visible to the caller).
    """
    if name == "calculator":
        return _calculator(inputs["expression"])
    if name == "read_file":
        return _read_file(inputs["path"])
    if name == "write_file":
        return _write_file(inputs["path"], inputs["content"])
    if name == "web_search":
        return _web_search(inputs["query"], inputs.get("num_results", 5))
    if name == "run_shell":
        return _run_shell(inputs["command"])
    if name == "switch_model":
        return _switch_model(inputs["model"], inputs.get("reason", ""), model_ref)
    if name == "list_models":
        return _list_models(inputs.get("provider", ""))
    return f"ERROR: unknown tool '{name}'"


def _calculator(expr: str) -> str:
    allowed = set("0123456789+-*/(). %")
    if not all(c in allowed for c in expr.replace("**", "")):
        return "ERROR: expression contains unsafe characters"
    try:
        result = eval(expr, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"ERROR: {e}"


def _read_file(path: str) -> str:
    p = Path(path).expanduser()
    if not p.exists():
        return f"ERROR: {path} not found"
    try:
        return p.read_text(encoding="utf-8")
    except Exception as e:
        return f"ERROR: {e}"


def _write_file(path: str, content: str) -> str:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Written: {path} ({len(content)} chars)"


def _web_search(query: str, num_results: int = 5) -> str:
    # Plug in SerpAPI, Tavily, Brave, or Exa here
    # Example with Tavily:
    #   import tavily; return json.dumps(tavily.search(query, max_results=num_results))
    return (
        f"[web_search stub] Query: {query!r}\n"
        "To enable real web search, set TAVILY_API_KEY and install tavily-python,\n"
        "or set SERPAPI_KEY and install google-search-results."
    )


def _run_shell(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        out = result.stdout[-2000:] if result.stdout else ""
        err = result.stderr[-500:] if result.stderr else ""
        return (out + ("\nSTDERR:\n" + err if err else "")).strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 30s"
    except Exception as e:
        return f"ERROR: {e}"


def _switch_model(model: str, reason: str, model_ref: list[str]) -> str:
    old = model_ref[0]
    model_ref[0] = model
    cost = _COSTS.get(model, "unknown")
    msg = f"Switched from {old} → {model}"
    if reason:
        msg += f" ({reason})"
    msg += f"\nCost: ${cost}/1M input tokens" if isinstance(cost, float) else ""
    return msg


def _list_models(provider: str = "") -> str:
    if provider:
        models = _MODELS.get(provider.lower(), [])
        if not models:
            return f"Unknown provider '{provider}'. Known: {list(_MODELS.keys())}"
        lines = [f"  {m}" for m in models]
        return f"{provider} models:\n" + "\n".join(lines)
    lines = []
    for p, models in _MODELS.items():
        lines.append(f"\n{p}:")
        for m in models:
            cost = _COSTS.get(m, "?")
            cost_str = f"  ${cost}/1M in" if isinstance(cost, float) else ""
            lines.append(f"    {m}{cost_str}")
    return "\n".join(lines)


def input_cost(model: str, input_tokens: int) -> float:
    rate = _COSTS.get(model, 0.0)
    return rate * input_tokens / 1_000_000
