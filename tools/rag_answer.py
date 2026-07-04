"""
rag_answer.py — Synthesize a natural language answer from Pinecone query results

Takes the output of query_pinecone.py (a JSON array of matches) plus a user question,
builds a context-grounded prompt, and calls an OpenRouter LLM to produce an answer.

Results below --min-score are filtered out before prompting to prevent hallucination
from low-relevance matches.

Usage:
  python tools/rag_answer.py \\
      --question "What do you know about the Eiffel Tower?" \\
      --results-json .tmp/query_results.json

  python tools/rag_answer.py \\
      --question "Show me something related to my uploaded video" \\
      --results-json .tmp/query_results.json \\
      --model "anthropic/claude-3.5-haiku" \\
      --min-score 0.60

Output (stdout):
  Natural language answer synthesized by the LLM.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemini-2.0-flash-001"


def validate_env():
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)


def load_results(source: str) -> list:
    """Accept a file path or inline JSON string."""
    path = Path(source)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        return json.loads(source)
    except json.JSONDecodeError:
        print("ERROR: Could not parse --results-json as a file path or JSON string", file=sys.stderr)
        sys.exit(1)


def build_prompt(question: str, results: list, min_score: float) -> str:
    filtered = [r for r in results if r.get("score", 0) >= min_score]

    if not filtered:
        return (
            f"The user asked: \"{question}\"\n\n"
            "No relevant context items were found in the knowledge base with sufficient confidence. "
            "Politely inform the user that you don't have enough information to answer their question."
        )

    context_lines = []
    for i, item in enumerate(filtered, start=1):
        meta = item.get("metadata", {})
        content_type = meta.get("type", "unknown")
        description = meta.get("description", "(no description)")
        source = meta.get("source", "unknown")
        score = item.get("score", 0)
        ingested_at = meta.get("ingested_at", "unknown")
        context_lines.append(
            f"Item {i}: [{content_type.upper()}] \"{description}\"\n"
            f"  Source: {source} | Similarity: {score:.2f} | Ingested: {ingested_at}"
        )

    context_block = "\n\n".join(context_lines)

    return (
        "You are a helpful assistant. Answer the user's question using ONLY the retrieved context items below. "
        "Do not add information that is not supported by the context. "
        "If the context is insufficient, say so explicitly.\n\n"
        "Retrieved context items (ranked by similarity):\n"
        "---\n"
        f"{context_block}\n"
        "---\n\n"
        f"User question: {question}"
    )


def call_openrouter(prompt: str, model: str) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/embedding-demo",
        "X-Title": "Embedding Demo RAG",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Generate a RAG answer using OpenRouter LLM")
    parser.add_argument("--question", type=str, required=True,
                        help="The user's natural language question")
    parser.add_argument("--results-json", type=str, required=True,
                        help="Path to JSON file or inline JSON from query_pinecone.py")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"OpenRouter model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--min-score", type=float, default=0.70,
                        help="Minimum similarity score to include in context (default 0.70)")
    args = parser.parse_args()

    results = load_results(args.results_json)
    if not isinstance(results, list):
        print("ERROR: results-json must be a JSON array", file=sys.stderr)
        sys.exit(1)

    prompt = build_prompt(args.question, results, args.min_score)

    try:
        answer = call_openrouter(prompt, args.model)
    except requests.HTTPError as e:
        print(f"ERROR: OpenRouter API error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: OpenRouter call failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(answer)


if __name__ == "__main__":
    main()
