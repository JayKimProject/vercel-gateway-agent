"""
Vercel AI Gateway client wrappers.

Two SDKs, one gateway:
  - AnthropicGatewayClient  — Anthropic SDK pointed at https://ai-gateway.vercel.sh
  - OpenAIGatewayClient     — OpenAI SDK pointed at https://ai-gateway.vercel.sh/v1

Model format:  "<provider>/<model-name>"
  anthropic/claude-opus-4-7
  openai/gpt-4o
  google/gemini-2.5-pro
  xai/grok-3
  deepseek/deepseek-r2
  groq/llama-4-scout-17b-16e-instruct
  mistral/mistral-large-latest

Provider routing options (passed as extra_headers to Anthropic SDK):
  x-vercel-ai-gateway-order   — comma-separated provider priority, e.g. "bedrock,anthropic,vertex"
  x-vercel-ai-gateway-only    — restrict to listed providers
  x-vercel-ai-gateway-sort    — "cost" | "latency" | "tps"
"""

from __future__ import annotations

import os
from typing import Any

import anthropic
from openai import OpenAI

GATEWAY_BASE = "https://ai-gateway.vercel.sh"
GATEWAY_V1 = f"{GATEWAY_BASE}/v1"


class ProviderRouting:
    """
    Gateway routing configuration passed as extra_headers.

    Examples:
        ProviderRouting(order=["bedrock", "anthropic", "vertex"])
        ProviderRouting(sort="cost")
        ProviderRouting(only=["anthropic"])
    """

    def __init__(
        self,
        order: list[str] | None = None,
        only: list[str] | None = None,
        sort: str | None = None,   # "cost" | "latency" | "tps"
    ):
        self.order = order
        self.only = only
        self.sort = sort

    def to_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.order:
            headers["x-vercel-ai-gateway-order"] = ",".join(self.order)
        if self.only:
            headers["x-vercel-ai-gateway-only"] = ",".join(self.only)
        if self.sort:
            headers["x-vercel-ai-gateway-sort"] = self.sort
        return headers


class AnthropicGatewayClient:
    """
    Anthropic SDK → Vercel AI Gateway.

    Drop-in replacement for anthropic.Anthropic():
      - Set base_url to the gateway
      - Model names use "anthropic/<model>" format through the gateway
      - Supports all Anthropic features: tool use, streaming, prompt caching, thinking
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        routing: ProviderRouting | None = None,
        byok: dict[str, str] | None = None,
    ):
        self.api_key = api_key or os.environ["AI_GATEWAY_API_KEY"]
        self.base_url = (base_url or os.getenv("AI_GATEWAY_BASE_URL", GATEWAY_BASE)).rstrip("/")
        self.routing = routing or ProviderRouting()
        self.byok = byok or {}
        self._client = self._make_client()

    def _make_client(self) -> anthropic.Anthropic:
        extra_headers = self.routing.to_headers()
        # BYOK: inject provider keys as gateway headers
        for provider, key in self.byok.items():
            extra_headers[f"x-vercel-ai-gateway-byok-{provider}"] = key
        return anthropic.Anthropic(
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers=extra_headers,
        )

    @property
    def messages(self) -> anthropic.resources.Messages:
        return self._client.messages


class OpenAIGatewayClient:
    """
    OpenAI SDK → Vercel AI Gateway (OpenAI-compatible endpoint).

    Use this to access any gateway model (including non-OpenAI ones) through
    the familiar openai.ChatCompletion interface.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        routing: ProviderRouting | None = None,
    ):
        self.api_key = api_key or os.environ["AI_GATEWAY_API_KEY"]
        self.base_url = (base_url or os.getenv("AI_GATEWAY_BASE_URL", GATEWAY_BASE)).rstrip("/") + "/v1"
        self.routing = routing or ProviderRouting()
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            default_headers=self.routing.to_headers(),
        )

    @property
    def chat(self):
        return self._client.chat
