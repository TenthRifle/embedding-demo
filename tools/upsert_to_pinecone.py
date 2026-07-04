"""
upsert_to_pinecone.py — Store an embedding vector in Pinecone

Reads an embedding JSON (from embed_text.py / embed_image.py / embed_video.py),
adds metadata, and upserts it into the Pinecone index. Creates the index if it
does not exist yet (idempotent).

Usage:
  python tools/upsert_to_pinecone.py \\
      --embedding-json .tmp/embed_out.json \\
      --type text \\
      --source "article-title" \\
      --description "Summary of the article"

  python tools/upsert_to_pinecone.py \\
      --embedding-json .tmp/embed_out.json \\
      --type video \\
      --source "promo-clip.mp4" \\
      --description "Product promo video" \\
      --file-uri "files/abc123"

Output (stdout, JSON):
  {"vector_id": "text-article-title-a1b2c3d4", "upserted_count": 1}
"""

import argparse
import json
import os
import sys
import time
import uuid
import re
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "multimodal-embeddings")
INDEX_DIMENSIONS = 3072
INDEX_METRIC = "cosine"
INDEX_CLOUD = "aws"
INDEX_REGION = "us-east-1"
INDEX_READY_TIMEOUT = 120  # seconds


def validate_env():
    if not PINECONE_API_KEY:
        print("ERROR: PINECONE_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)


def slugify(text: str) -> str:
    """Convert a string to a URL-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower())
    slug = slug.strip("-")
    return slug[:40]  # cap slug length


def build_vector_id(content_type: str, source: str) -> str:
    """Build a human-readable, collision-safe vector ID."""
    slug = slugify(source)
    suffix = uuid.uuid4().hex[:8]
    return f"{content_type}-{slug}-{suffix}"


def get_or_create_index(pc: Pinecone, index_name: str, dimensions: int) -> object:
    """Return the Pinecone Index, creating it first if it doesn't exist."""
    existing = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"Index '{index_name}' not found. Creating...", file=sys.stderr)
        pc.create_index(
            name=index_name,
            dimension=dimensions,
            metric=INDEX_METRIC,
            spec=ServerlessSpec(cloud=INDEX_CLOUD, region=INDEX_REGION),
        )
        # Poll until ready
        deadline = time.time() + INDEX_READY_TIMEOUT
        while time.time() < deadline:
            status = pc.describe_index(index_name).status
            if status.get("ready"):
                print(f"Index '{index_name}' is ready.", file=sys.stderr)
                break
            print("Waiting for index to be ready...", file=sys.stderr)
            time.sleep(3)
        else:
            print(f"ERROR: Index not ready after {INDEX_READY_TIMEOUT}s", file=sys.stderr)
            sys.exit(1)
    return pc.Index(index_name)


def load_embedding_json(source: str) -> dict:
    """Accept a file path or inline JSON string. Returns parsed dict."""
    path = Path(source)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        return json.loads(source)
    except json.JSONDecodeError:
        print(f"ERROR: Could not parse --embedding-json as a file path or JSON string", file=sys.stderr)
        sys.exit(1)


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Upsert an embedding into Pinecone")
    parser.add_argument("--embedding-json", type=str, required=True,
                        help="Path to JSON file or inline JSON string from an embed_*.py tool")
    parser.add_argument("--type", type=str, required=True, choices=["text", "image", "video"],
                        help="Content modality")
    parser.add_argument("--source", type=str, required=True,
                        help="Filename or identifier for this content")
    parser.add_argument("--description", type=str, required=True,
                        help="Human-readable description used as RAG context")
    parser.add_argument("--file-uri", type=str, default=None,
                        help="Gemini Files API URI (video only)")
    parser.add_argument("--dimensions", type=int, default=INDEX_DIMENSIONS,
                        help=f"Embedding dimensions (must match index, default {INDEX_DIMENSIONS})")
    args = parser.parse_args()

    embed_data = load_embedding_json(args.embedding_json)
    embedding = embed_data.get("embedding")
    if not embedding:
        print("ERROR: No 'embedding' key found in input JSON", file=sys.stderr)
        sys.exit(1)

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = get_or_create_index(pc, PINECONE_INDEX_NAME, args.dimensions)

    vector_id = build_vector_id(args.type, args.source)
    metadata = {
        "type": args.type,
        "source": args.source,
        "description": args.description,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.type == "text" and "token_count" in embed_data:
        metadata["token_count"] = embed_data["token_count"]
    if args.file_uri:
        metadata["file_uri"] = args.file_uri

    try:
        response = index.upsert(vectors=[{"id": vector_id, "values": embedding, "metadata": metadata}])
        upserted_count = response.get("upserted_count", 1)
    except Exception as e:
        print(f"ERROR: Pinecone upsert failed: {e}", file=sys.stderr)
        sys.exit(1)

    result = {"vector_id": vector_id, "upserted_count": upserted_count}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
