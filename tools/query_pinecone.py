"""
query_pinecone.py — Query Pinecone for semantically similar content

Embeds a text or image query using Gemini Embeddings 2, then searches the
Pinecone index for the most similar stored vectors.

IMPORTANT: Text queries use task_type=RETRIEVAL_QUERY (not RETRIEVAL_DOCUMENT).
This bilinear space distinction significantly improves retrieval quality.

Usage:
  python tools/query_pinecone.py --query "Famous towers in Europe" --type text
  python tools/query_pinecone.py --query "Famous towers in Europe" --type text --top-k 10
  python tools/query_pinecone.py --query .tmp/search.jpg --type image --filter-type image
  python tools/query_pinecone.py --query "show me videos" --type text --filter-type video

Output (stdout, JSON array):
  [
    {"id": "text-eiffel-fact-a1b2c3d4", "score": 0.94,
     "metadata": {"type": "text", "source": "...", "description": "...", "ingested_at": "..."}},
    ...
  ]

Redirect to file:
  python tools/query_pinecone.py --query "..." --type text > .tmp/query_results.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "multimodal-embeddings")
MODEL = "gemini-embedding-2-preview"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def validate_env():
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not PINECONE_API_KEY:
        missing.append("PINECONE_API_KEY")
    if missing:
        print(f"ERROR: Missing env vars: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)


def embed_text_query(text: str, dimensions: int, client: genai.Client) -> list:
    """Embed a text query using RETRIEVAL_QUERY task type."""
    response = client.models.embed_content(
        model=MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=dimensions,
        ),
    )
    return response.embeddings[0].values


def embed_image_query(image_path: str, dimensions: int, client: genai.Client) -> list:
    """Embed an image query using inline base64."""
    path = Path(image_path)
    mime_type = IMAGE_MIME_TYPES[path.suffix.lower()]
    image_bytes = path.read_bytes()
    response = client.models.embed_content(
        model=MODEL,
        contents=types.Content(
            parts=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type)]
        ),
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=dimensions,
        ),
    )
    return response.embeddings[0].values


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Query Pinecone for similar content using Gemini Embeddings 2")
    parser.add_argument("--query", type=str, required=True,
                        help="Text string to search for, or path to an image file")
    parser.add_argument("--type", type=str, required=True, choices=["text", "image"],
                        help="Query modality: 'text' for a string, 'image' for a file path")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of results to return (default 5)")
    parser.add_argument("--filter-type", type=str, default=None,
                        choices=["text", "image", "video"],
                        help="Restrict results to a specific content modality")
    parser.add_argument("--dimensions", type=int, default=3072,
                        help="Embedding dimensions (must match index, default 3072)")
    args = parser.parse_args()

    # Validate image query path
    if args.type == "image":
        path = Path(args.query)
        if not path.exists():
            print(f"ERROR: Image file not found: {args.query}", file=sys.stderr)
            sys.exit(1)
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            print(f"ERROR: Unsupported image type '{path.suffix}'", file=sys.stderr)
            sys.exit(1)

    client = genai.Client(api_key=GEMINI_API_KEY)

    try:
        if args.type == "text":
            embedding = embed_text_query(args.query, args.dimensions, client)
        else:
            embedding = embed_image_query(args.query, args.dimensions, client)
    except Exception as e:
        print(f"ERROR: Gemini embedding failed: {e}", file=sys.stderr)
        sys.exit(1)

    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        print(f"ERROR: Index '{PINECONE_INDEX_NAME}' does not exist. Ingest content first.", file=sys.stderr)
        sys.exit(1)

    index = pc.Index(PINECONE_INDEX_NAME)
    query_filter = {"type": {"$eq": args.filter_type}} if args.filter_type else None

    try:
        response = index.query(
            vector=list(embedding),
            top_k=args.top_k,
            filter=query_filter,
            include_metadata=True,
        )
    except Exception as e:
        print(f"ERROR: Pinecone query failed: {e}", file=sys.stderr)
        sys.exit(1)

    results = [
        {"id": match["id"], "score": round(match["score"], 4), "metadata": match.get("metadata", {})}
        for match in response.get("matches", [])
    ]

    if not results:
        print("WARNING: No results returned. The index may be empty or the query has no close matches.", file=sys.stderr)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
