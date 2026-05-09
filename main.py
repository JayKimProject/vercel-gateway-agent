"""
Vercel AI Gateway Agent
========================
An AI agent that routes all requests through the Vercel AI Gateway —
one API key for 100+ models from Anthropic, OpenAI, Google, xAI, DeepSeek, Groq, and more.

Features:
  - Model switching mid-conversation (switch_model tool)
  - Provider fallback routing (--order, --sort flags)
  - Tool use: calculator, file ops, shell, web search
  - Prompt caching on the system prompt
  - Token + cost tracking
  - Interactive multi-turn chat mode

Setup:
    pip install -r requirements.txt
    cp .env.example .env
    # Add AI_GATEWAY_API_KEY to .env

Usage:
    # Single task
    python main.py --task "what is 2 ** 32 and is it prime?"

    # Interactive chat
    python main.py --chat

    # Use a specific model
    python main.py --model "openai/gpt-4o" --task "explain transformers"

    # Use the cheapest/fastest provider for a model
    python main.py --sort cost --task "summarize this file"

    # Fallback order: try Bedrock first, then direct Anthropic, then Vertex
    python main.py --order bedrock,anthropic,vertex --task "write a poem"

    # Bring your own Anthropic key through the gateway
    python main.py --byok-anthropic sk-ant-... --task "answer a question"

    # List all available models
    python main.py --list-models
    python main.py --list-models --provider anthropic
"""

import argparse
import os
import sys

from dotenv import load_dotenv

from agent import VercelGatewayAgent, DEFAULT_MODEL
from gateway_client import ProviderRouting
from tools import _list_models

load_dotenv()

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║         VERCEL AI GATEWAY AGENT                                 ║
╚══════════════════════════════════════════════════════════════════╝
  Model   : {model}
  Gateway : https://ai-gateway.vercel.sh
  Routing : {routing}
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AI agent via Vercel AI Gateway.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--task", metavar="TASK", help="Single task to complete.")
    p.add_argument("--chat", action="store_true", help="Start interactive multi-turn chat.")
    p.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Model in provider/model format (default: {DEFAULT_MODEL}).",
    )
    # Provider routing
    p.add_argument("--order", metavar="p1,p2,...",
                   help="Provider priority order, e.g. 'bedrock,anthropic,vertex'.")
    p.add_argument("--only", metavar="p1,p2",
                   help="Restrict to these providers only.")
    p.add_argument("--sort", choices=["cost", "latency", "tps"],
                   help="Sort providers by cost, latency (ttft), or throughput (tps).")
    # BYOK
    p.add_argument("--byok-anthropic", metavar="KEY", help="Bring your own Anthropic API key.")
    p.add_argument("--byok-openai", metavar="KEY", help="Bring your own OpenAI API key.")
    # Output
    p.add_argument("--stream", action="store_true", help="Stream the final response.")
    p.add_argument("--quiet", action="store_true", help="Suppress tool call logs.")
    # Utility
    p.add_argument("--list-models", action="store_true", help="List available gateway models.")
    p.add_argument("--provider", default="", help="Provider filter for --list-models.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_models:
        print(_list_models(args.provider))
        return

    api_key = os.getenv("AI_GATEWAY_API_KEY")
    if not api_key:
        print("ERROR: AI_GATEWAY_API_KEY not set. Copy .env.example → .env and add your key.")
        sys.exit(1)

    routing = ProviderRouting(
        order=args.order.split(",") if args.order else None,
        only=args.only.split(",") if args.only else None,
        sort=args.sort,
    )

    byok: dict[str, str] = {}
    if args.byok_anthropic:
        byok["anthropic"] = args.byok_anthropic
    if args.byok_openai:
        byok["openai"] = args.byok_openai

    routing_desc = (
        f"order={args.order}" if args.order else
        f"sort={args.sort}" if args.sort else
        "default (gateway auto-selects)"
    )

    if not args.quiet:
        print(BANNER.format(model=args.model, routing=routing_desc))

    agent = VercelGatewayAgent(
        api_key=api_key,
        model=args.model,
        routing=routing,
        byok=byok,
        verbose=not args.quiet,
        stream=args.stream,
    )

    if args.chat:
        agent.chat()
        return

    if not args.task:
        print("ERROR: provide --task or --chat.")
        sys.exit(1)

    result = agent.run(task=args.task)

    print("\n" + "─" * 70)
    print(result)
    print("─" * 70)


if __name__ == "__main__":
    main()
