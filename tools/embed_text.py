"""
embed_text.py — Embed text using Gemini Embeddings 2 (gemini-embedding-2-preview)

Usage:
  python tools/embed_text.py --text "Your text here"
  python tools/embed_text.py --file .tmp/document.txt
  python tools/embed_text.py --text "query string" --task-type RETRIEVAL_QUERY

Output (stdout, JSON):
  {"embedding": [...], "source": "...", "token_count": N}

Redirect to file:
  python tools/embed_text.py --text "..." > .tmp/embed_out.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-embedding-2-preview"


def validate_env():
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)


def load_text(source: str) -> str:
    """If source is a .txt file path, read it. Otherwise treat as literal string."""
    path = Path(source)
    if path.suffix == ".txt" and path.exists():
        return path.read_text(encoding="utf-8")
    return source


def embed_text(text: str, dimensions: int = 3072, task_type: str = "RETRIEVAL_DOCUMENT") -> list:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.embed_content(
        model=MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=dimensions,
        ),
    )
    return response.embeddings[0].values


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Embed text using Gemini Embeddings 2")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Text string to embed")
    group.add_argument("--file", type=str, help="Path to .txt file to embed")
    parser.add_argument("--dimensions", type=int, default=3072, help="Output dimensions (128–3072, default 3072)")
    parser.add_argument(
        "--task-type",
        type=str,
        default="RETRIEVAL_DOCUMENT",
        choices=["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY", "CLASSIFICATION", "CLUSTERING"],
        help="Embedding task type (use RETRIEVAL_QUERY when embedding a search query)",
    )
    args = parser.parse_args()

    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"ERROR: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                text = path.read_text(encoding=enc).strip()
                break
            except UnicodeDecodeError:
                continue
        else:
            print("ERROR: Could not decode file with any supported encoding", file=sys.stderr)
            sys.exit(1)
        source = path.name
    else:
        text = args.text.strip()
        source = text[:80] + ("..." if len(text) > 80 else "")

    if not text:
        print("ERROR: Input text is empty", file=sys.stderr)
        sys.exit(1)

    # Rough token estimate (4 chars ≈ 1 token)
    token_estimate = len(text) // 4

    try:
        embedding = embed_text(text, dimensions=args.dimensions, task_type=args.task_type)
    except Exception as e:
        print(f"ERROR: Gemini API call failed: {e}", file=sys.stderr)
        sys.exit(1)

    result = {
        "embedding": list(embedding),
        "source": source,
        "token_count": token_estimate,
        "type": "text",
        "dimensions": len(embedding),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
