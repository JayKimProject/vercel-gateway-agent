"""
VercelGatewayAgent — agentic loop using the Anthropic SDK through Vercel AI Gateway.

Features:
  - Any model from any provider via "provider/model" format
  - Tool use: calculator, file ops, shell, web search, model switching
  - Provider fallback routing (order/only/sort via gateway headers)
  - Prompt caching on system prompt
  - Live token + cost tracking
  - Streaming support
  - Mid-conversation model switching via switch_model tool
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import anthropic

from gateway_client import AnthropicGatewayClient, ProviderRouting
from tools import TOOL_SCHEMAS, input_cost, run_tool

DEFAULT_MODEL = "anthropic/claude-opus-4-7"
MAX_TOKENS = 8096
MAX_ITERATIONS = 30

SYSTEM_PROMPT = """You are a capable AI assistant running through the Vercel AI Gateway — \
a unified API that gives you access to hundreds of models from providers including \
Anthropic, OpenAI, Google, xAI, DeepSeek, Groq, Mistral, Perplexity, and more.

You have the following tools:
- calculator      — evaluate math expressions
- read_file       — read local files
- write_file      — write files to disk
- web_search      — search the web (requires API key)
- run_shell       — run shell commands
- switch_model    — switch to any other gateway model mid-conversation
- list_models     — see available models by provider

When a task would benefit from a different model, use switch_model proactively:
- Complex reasoning    → anthropic/claude-opus-4-7 or openai/o3
- Fast cheap tasks     → anthropic/claude-haiku-4-5 or openai/gpt-4o-mini
- Code generation      → anthropic/claude-opus-4-7 or deepseek/deepseek-r2
- Web-aware answers    → perplexity/sonar-pro
- Speed-critical tasks → groq/llama-4-scout-17b-16e-instruct or cerebras/llama-4-scout-17b

Always think step by step and use tools when they help produce better, verified answers."""


@dataclass
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    estimated_cost_usd: float = 0.0
    models_used: list[str] = field(default_factory=list)

    def update(self, usage: anthropic.types.Usage, model: str) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0
        self.estimated_cost_usd += input_cost(model, usage.input_tokens)
        if model not in self.models_used:
            self.models_used.append(model)

    def summary(self) -> str:
        return (
            f"tokens in={self.input_tokens:,} out={self.output_tokens:,} "
            f"cache_read={self.cache_read_tokens:,} cache_write={self.cache_write_tokens:,} "
            f"~${self.estimated_cost_usd:.4f} | models: {', '.join(self.models_used)}"
        )


class VercelGatewayAgent:
    """
    Agentic loop backed by Vercel AI Gateway.

    Args:
        model:    Initial model in "provider/model" format.
        routing:  ProviderRouting — controls fallback order, filtering, sorting.
        byok:     Bring-your-own-key: {"anthropic": "sk-ant-...", "openai": "sk-..."}
        verbose:  Print tool calls and model switches.
        stream:   Stream the final text response.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        routing: ProviderRouting | None = None,
        byok: dict[str, str] | None = None,
        verbose: bool = True,
        stream: bool = False,
    ):
        self.model_ref = [model]   # mutable so switch_model tool can update it
        self.verbose = verbose
        self.stream = stream
        self.usage = UsageStats()

        gw = AnthropicGatewayClient(
            api_key=api_key,
            routing=routing or ProviderRouting(),
            byok=byok or {},
        )
        self._messages_api = gw.messages

    @property
    def model(self) -> str:
        return self.model_ref[0]

    # ── Agentic loop ──────────────────────────────────────────────────────────

    def run(self, task: str) -> str:
        messages: list[dict] = [{"role": "user", "content": task}]
        system = [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        for iteration in range(MAX_ITERATIONS):
            if self.verbose and iteration == 0:
                print(f"  [model] {self.model}")

            # Use streaming on the final turn if requested
            use_stream = self.stream

            response = self._messages_api.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=TOOL_SCHEMAS,
                messages=messages,
                stream=False,   # always non-streaming internally; stream final output below
            )

            self.usage.update(response.usage, self.model)

            # Append assistant turn
            messages.append({"role": "assistant", "content": response.content})

            # Done
            if response.stop_reason == "end_turn":
                final_text = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        final_text = block.text
                        break
                if self.verbose:
                    print(f"\n  [{self.usage.summary()}]")
                if use_stream:
                    self._print_stream(final_text)
                return final_text

            if response.stop_reason != "tool_use":
                return f"Unexpected stop reason: {response.stop_reason}"

            # Execute tool calls
            tool_results: list[dict] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                if self.verbose:
                    args_preview = json.dumps(block.input)[:70]
                    print(f"  [{block.name}] {args_preview}")

                output = run_tool(block.name, block.input, self.model_ref)

                # Model switch: log the change
                if block.name == "switch_model" and self.verbose:
                    print(f"  → now using {self.model}")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                })

            messages.append({"role": "user", "content": tool_results})

        return "Max iterations reached without completing the task."

    # ── Streaming helper ──────────────────────────────────────────────────────

    def _print_stream(self, text: str) -> None:
        """Simulate streaming by printing character by character."""
        import time
        for char in text:
            print(char, end="", flush=True)
        print()

    # ── Multi-turn conversation ───────────────────────────────────────────────

    def chat(self) -> None:
        """Interactive multi-turn REPL."""
        print(f"\n  Vercel AI Gateway Agent  |  model: {self.model}")
        print("  Type 'exit' to quit, 'stats' for usage, 'model <name>' to switch.\n")

        conversation: list[dict] = []
        system = [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Bye!")
                break

            if not user_input:
                continue
            if user_input.lower() == "exit":
                print(f"\n  {self.usage.summary()}")
                break
            if user_input.lower() == "stats":
                print(f"  {self.usage.summary()}")
                continue
            if user_input.lower().startswith("model "):
                new_model = user_input[6:].strip()
                self.model_ref[0] = new_model
                print(f"  Switched to {new_model}")
                continue

            conversation.append({"role": "user", "content": user_input})

            for _ in range(MAX_ITERATIONS):
                response = self._messages_api.create(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    tools=TOOL_SCHEMAS,
                    messages=conversation,
                    stream=False,
                )
                self.usage.update(response.usage, self.model)
                conversation.append({"role": "assistant", "content": response.content})

                if response.stop_reason == "end_turn":
                    for block in response.content:
                        if hasattr(block, "text"):
                            print(f"\nAssistant: {block.text}\n")
                    break

                tool_results: list[dict] = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    if self.verbose:
                        print(f"  [{block.name}] {json.dumps(block.input)[:60]}")
                    output = run_tool(block.name, block.input, self.model_ref)
                    if block.name == "switch_model":
                        print(f"  → now using {self.model}")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    })
                conversation.append({"role": "user", "content": tool_results})
