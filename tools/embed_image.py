"""
embed_image.py — Embed an image using Gemini Embeddings 2 (gemini-embedding-2-preview)

Supports PNG and JPEG. Uses inline base64 encoding (no Files API needed for single images).

Usage:
  python tools/embed_image.py --image path/to/photo.jpg
  python tools/embed_image.py --image path/to/diagram.png --dimensions 512

Output (stdout, JSON):
  {"embedding": [...], "source": "photo.jpg", "type": "image", "dimensions": 3072}

Redirect to file:
  python tools/embed_image.py --image photo.jpg > .tmp/embed_out.json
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
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
MAX_FILE_SIZE_MB = 20


def validate_env():
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)


def embed_image(image_path: str, dimensions: int = 3072) -> list:
    path = Path(image_path)
    mime_type = MIME_TYPES[path.suffix.lower()]
    image_bytes = path.read_bytes()

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.embed_content(
        model=MODEL,
        contents=types.Content(
            parts=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type,
                )
            ]
        ),
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=dimensions,
        ),
    )
    return response.embeddings[0].values


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Embed an image using Gemini Embeddings 2")
    parser.add_argument("--image", type=str, required=True, help="Path to PNG or JPEG image file")
    parser.add_argument("--dimensions", type=int, default=3072, help="Output dimensions (128–3072, default 3072)")
    args = parser.parse_args()

    path = Path(args.image)

    if not path.exists():
        print(f"ERROR: File not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"ERROR: Unsupported file type '{path.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}", file=sys.stderr)
        sys.exit(1)

    file_size_mb = path.stat().st_size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        print(f"WARNING: File is {file_size_mb:.1f} MB. Large files may fail with inline encoding.", file=sys.stderr)

    try:
        embedding = embed_image(args.image, dimensions=args.dimensions)
    except Exception as e:
        print(f"ERROR: Gemini API call failed: {e}", file=sys.stderr)
        sys.exit(1)

    result = {
        "embedding": list(embedding),
        "source": path.name,
        "type": "image",
        "dimensions": len(embedding),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
