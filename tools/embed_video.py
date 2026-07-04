"""
embed_video.py — Embed a video using Gemini Embeddings 2 (gemini-embedding-2-preview)

Uploads the video via Gemini Files API, polls until state is ACTIVE,
then calls the embedding API. Gemini samples 32 frames evenly across the video.

Constraints:
  - Max video length: 120 seconds
  - Supported formats: MP4, MOV
  - Polling timeout: 300 seconds

Usage:
  python tools/embed_video.py --video path/to/clip.mp4
  python tools/embed_video.py --video path/to/clip.mp4 --dimensions 512

Output (stdout, JSON):
  {"embedding": [...], "source": "clip.mp4", "type": "video",
   "file_uri": "files/abc123", "dimensions": 3072}

Redirect to file:
  python tools/embed_video.py --video clip.mp4 > .tmp/embed_out.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-embedding-2-preview"
SUPPORTED_EXTENSIONS = {".mp4", ".mov"}
MIME_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}
POLL_INTERVAL = 5   # seconds between state checks
POLL_TIMEOUT = 300  # seconds before giving up


def validate_env():
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY not set in .env", file=sys.stderr)
        sys.exit(1)


def upload_video(path: str, client: genai.Client) -> object:
    """Upload video to Gemini Files API and return the File object."""
    print(f"Uploading {Path(path).name} to Gemini Files API...", file=sys.stderr)
    video_file = client.files.upload(file=path)
    print(f"Upload complete. File name: {video_file.name}", file=sys.stderr)
    return video_file


def wait_for_active(file_name: str, client: genai.Client) -> object:
    """Poll until file state is ACTIVE. Returns final File object."""
    print("Waiting for file to be processed", file=sys.stderr, end="")
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        file_obj = client.files.get(name=file_name)
        if file_obj.state.name == "ACTIVE":
            print(" ready.", file=sys.stderr)
            return file_obj
        if file_obj.state.name == "FAILED":
            print("", file=sys.stderr)
            raise RuntimeError(f"Gemini Files API processing failed for {file_name}")
        print(".", end="", flush=True, file=sys.stderr)
        time.sleep(POLL_INTERVAL)
    print("", file=sys.stderr)
    raise TimeoutError(f"Video not ACTIVE after {POLL_TIMEOUT}s. Try a shorter clip.")


def embed_video(file_uri: str, mime_type: str, client: genai.Client, dimensions: int = 3072) -> list:
    """Embed video using its Files API URI. Retries on FAILED_PRECONDITION (service agents provisioning)."""
    max_retries = 6
    retry_delay = 60  # seconds — GCP service agents can take several minutes to provision
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.embed_content(
                model=MODEL,
                contents=types.Content(
                    parts=[
                        types.Part.from_uri(
                            file_uri=file_uri,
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
        except Exception as e:
            if "FAILED_PRECONDITION" in str(e) and attempt < max_retries:
                print(f"\nService agents still provisioning. Waiting {retry_delay}s (attempt {attempt}/{max_retries})...", file=sys.stderr)
                time.sleep(retry_delay)
            else:
                raise


def main():
    validate_env()

    parser = argparse.ArgumentParser(description="Embed a video using Gemini Embeddings 2")
    parser.add_argument("--video", type=str, required=True, help="Path to MP4 or MOV video file")
    parser.add_argument("--dimensions", type=int, default=3072, help="Output dimensions (128–3072, default 3072)")
    args = parser.parse_args()

    path = Path(args.video)

    if not path.exists():
        print(f"ERROR: File not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"ERROR: Unsupported file type '{path.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}", file=sys.stderr)
        sys.exit(1)

    mime_type = MIME_TYPES[path.suffix.lower()]
    client = genai.Client(api_key=GEMINI_API_KEY)

    try:
        video_file = upload_video(args.video, client)
        active_file = wait_for_active(video_file.name, client)
        embedding = embed_video(active_file.uri, mime_type, client, dimensions=args.dimensions)
    except TimeoutError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    result = {
        "embedding": list(embedding),
        "source": path.name,
        "type": "video",
        "file_uri": active_file.uri,
        "dimensions": len(embedding),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
