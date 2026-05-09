# Vercel AI Gateway Agent

An AI agent that routes all requests through the [Vercel AI Gateway](https://vercel.com/ai-gateway) — one API key for 100+ models from Anthropic, OpenAI, Google, xAI, DeepSeek, Groq, Mistral, and more.

## What is Vercel AI Gateway?

A unified API layer that sits in front of every major AI provider:

| What it gives you | Details |
|---|---|
| **One key** | Single `AI_GATEWAY_API_KEY` for all providers |
| **One endpoint** | `https://ai-gateway.vercel.sh` |
| **Provider routing** | Order, filter, or sort providers by cost/latency/throughput |
| **Auto-fallback** | Automatically retries on a backup provider if one fails |
| **No markup** | Tokens billed at provider list price, zero gateway surcharge |
| **Observability** | Usage, spend, and traces in Vercel dashboard |

## Architecture

```
User Task
    │
    ▼
VercelGatewayAgent  (agentic loop)
    │  uses Anthropic SDK → base_url=https://ai-gateway.vercel.sh
    │  model: "anthropic/claude-opus-4-7"  (provider/model format)
    │
    ├── calculator          arithmetic
    ├── read_file / write_file / run_shell   local ops
    ├── web_search          current information (requires TAVILY_API_KEY)
    ├── switch_model        switch to any gateway model mid-conversation
    └── list_models         browse all available providers + models

    Provider routing (optional, passed as extra headers):
    x-vercel-ai-gateway-order   → "bedrock,anthropic,vertex"
    x-vercel-ai-gateway-sort    → "cost" | "latency" | "tps"
    x-vercel-ai-gateway-only    → "anthropic,vertex"
```

## Setup

### 1. Get a Vercel AI Gateway API key

1. Go to [vercel.com/ai-gateway](https://vercel.com/ai-gateway)
2. Create an account or sign in
3. Generate an API key in the dashboard

### 2. Install and configure

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set AI_GATEWAY_API_KEY=...
```

## Usage

```bash
# Single task
python main.py --task "what is 2**32 and write a haiku about it"

# Interactive multi-turn chat
python main.py --chat

# Use a different model
python main.py --model "openai/gpt-4o" --task "explain attention mechanisms"
python main.py --model "google/gemini-2.5-pro" --task "analyze this Python file"
python main.py --model "deepseek/deepseek-r2" --task "solve this math problem"

# Route to cheapest available provider
python main.py --sort cost --task "summarize this document"

# Try Bedrock first, fallback to direct Anthropic, then Vertex
python main.py --order bedrock,anthropic,vertex --task "write a poem"

# Restrict to only two providers
python main.py --only anthropic,vertex --task "answer this question"

# Bring your own Anthropic key through the gateway
python main.py --byok-anthropic sk-ant-... --task "complex reasoning task"

# Browse available models
python main.py --list-models
python main.py --list-models --provider openai
python main.py --list-models --provider google

# Quiet mode (no tool logs)
python main.py --task "calculate 12345 * 67890" --quiet
```

## Available Models (sample)

| Provider | Model | Cost/1M in |
|---|---|---|
| `anthropic` | `anthropic/claude-opus-4-7` | $5.00 |
| `anthropic` | `anthropic/claude-haiku-4-5` | $1.00 |
| `openai` | `openai/gpt-4o` | $2.50 |
| `openai` | `openai/gpt-4o-mini` | $0.15 |
| `google` | `google/gemini-2.5-pro` | $1.25 |
| `google` | `google/gemini-2.5-flash` | $0.15 |
| `xai` | `xai/grok-3` | $3.00 |
| `deepseek` | `deepseek/deepseek-r2` | $0.14 |
| `groq` | `groq/llama-4-scout-17b-16e-instruct` | $0.11 |
| `perplexity` | `perplexity/sonar-pro` | web-aware |

Full list: `python main.py --list-models` or [vercel.com/ai-gateway/models](https://vercel.com/ai-gateway/models)

## Model Switching

The agent can switch models mid-conversation using the `switch_model` tool. It does this autonomously based on the task:

```
You: solve this complex math proof, then write a simple haiku

Agent: [switch_model] {"model": "openai/o3", "reason": "complex reasoning needed"}
       ... solves proof with o3 ...
       [switch_model] {"model": "anthropic/claude-haiku-4-5", "reason": "simple creative task"}
       ... writes haiku cheaply ...
```

## Provider Routing

Control which providers handle your requests:

```bash
# Lowest cost first
python main.py --sort cost --task "..."

# Lowest latency first (TTFT)
python main.py --sort latency --task "..."

# Specific provider order with fallback
python main.py --order bedrock,anthropic,vertex --task "..."
```

## Bring Your Own Key (BYOK)

Use your existing provider accounts through the gateway:

```bash
python main.py --byok-anthropic $ANTHROPIC_API_KEY --task "..."
python main.py --byok-openai $OPENAI_API_KEY --task "..."
```

## Web Search

To enable real web search, install `tavily-python` and set `TAVILY_API_KEY`:

```bash
pip install tavily-python
# Add TAVILY_API_KEY=... to .env
```

Then update `tools.py` `_web_search()` to call `tavily.search(query, ...)`.

## Project Structure

```
vercel-gateway-agent/
├── main.py           # CLI entry — task, chat, list-models, routing flags
├── agent.py          # VercelGatewayAgent — agentic loop, usage tracking
├── gateway_client.py # Anthropic + OpenAI SDK wrappers pointing at gateway
├── tools.py          # Tool schemas + implementations
├── requirements.txt
└── .env.example
```

## Claude Code via Vercel AI Gateway

Route Claude Code itself through the gateway:

```bash
# Add to ~/.zshrc
alias claude-vercel='ANTHROPIC_BASE_URL="https://ai-gateway.vercel.sh" \
  ANTHROPIC_AUTH_TOKEN="$AI_GATEWAY_API_KEY" ANTHROPIC_API_KEY="" claude'
```

## Anthropic SDK Integration

The key change from direct Anthropic usage is just `base_url` and model prefix:

```python
import anthropic

client = anthropic.Anthropic(
    api_key=os.environ["AI_GATEWAY_API_KEY"],   # gateway key, not Anthropic key
    base_url="https://ai-gateway.vercel.sh",    # gateway URL
)

response = client.messages.create(
    model="anthropic/claude-opus-4-7",          # note: provider/model prefix
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
)
```
