"""
app.py — Multimodal RAG Chat Web App

Runs a local Flask server at http://localhost:5000
Chat model: GPT-4o mini via OpenRouter
Retrieval: Gemini Embeddings 2 + Pinecone

Media files in inputs/ are served at /media/<type>/<filename> and rendered
inline in the chat when Pinecone retrieves image or video matches.
"""

import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request, send_from_directory
from google import genai
from google.genai import types
from pinecone import Pinecone

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "multimodal-embeddings")
CHAT_MODEL = "openai/gpt-4o-mini"
EMBED_MODEL = "gemini-embedding-2-preview"
TOP_K = 5
MIN_SCORE_TEXT = 0.50   # text-to-text retrieval scores high
MIN_SCORE_MEDIA = 0.33  # cross-modal (text query → image/video) scores lower

INPUTS_DIR = Path(__file__).parent / "inputs"

for var, name in [
    (GEMINI_API_KEY, "GEMINI_API_KEY"),
    (PINECONE_API_KEY, "PINECONE_API_KEY"),
    (OPENROUTER_API_KEY, "OPENROUTER_API_KEY"),
]:
    if not var:
        print(f"ERROR: {name} not set in .env", file=sys.stderr)
        sys.exit(1)

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

app = Flask(__name__)

# Map content type → subfolder under inputs/
MEDIA_FOLDERS = {"image": "images", "video": "videos", "text": "text"}

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multimodal RAG Chat</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0f0f0f;
    color: #e8e8e8;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 16px 24px;
    background: #1a1a1a;
    border-bottom: 1px solid #2a2a2a;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  header h1 { font-size: 18px; font-weight: 600; color: #fff; }
  header .badge {
    font-size: 11px;
    background: #2a2a2a;
    color: #888;
    padding: 3px 8px;
    border-radius: 20px;
  }
  #messages {
    flex: 1;
    overflow-y: auto;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .msg {
    display: flex;
    flex-direction: column;
    max-width: 720px;
  }
  .msg.user { align-self: flex-end; align-items: flex-end; }
  .msg.assistant { align-self: flex-start; align-items: flex-start; }
  .bubble {
    padding: 12px 16px;
    border-radius: 16px;
    line-height: 1.6;
    font-size: 15px;
    white-space: pre-wrap;
  }
  .msg.user .bubble {
    background: #2563eb;
    color: #fff;
    border-bottom-right-radius: 4px;
  }
  .msg.assistant .bubble {
    background: #1e1e1e;
    border: 1px solid #2a2a2a;
    border-bottom-left-radius: 4px;
  }
  .media-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 10px;
    max-width: 600px;
  }
  .media-grid img {
    max-width: 280px;
    max-height: 220px;
    border-radius: 10px;
    border: 1px solid #2a2a2a;
    object-fit: cover;
    cursor: pointer;
    transition: opacity 0.15s;
  }
  .media-grid img:hover { opacity: 0.85; }
  .media-grid video {
    max-width: 360px;
    border-radius: 10px;
    border: 1px solid #2a2a2a;
  }
  .media-caption {
    font-size: 11px;
    color: #555;
    margin-top: 3px;
    max-width: 280px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .media-item { display: flex; flex-direction: column; align-items: flex-start; }
  .sources {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .source-chip {
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 20px;
    border: 1px solid #333;
    color: #888;
    background: #181818;
  }
  .source-chip.text { border-color: #3b5998; color: #7aa2f7; }
  .source-chip.image { border-color: #2d6a4f; color: #52b788; }
  .source-chip.video { border-color: #7b2d8b; color: #c084fc; }
  .thinking {
    color: #555;
    font-size: 14px;
    font-style: italic;
    padding: 8px 0;
  }
  #form {
    padding: 16px 24px;
    background: #1a1a1a;
    border-top: 1px solid #2a2a2a;
    display: flex;
    gap: 10px;
  }
  #input {
    flex: 1;
    background: #242424;
    border: 1px solid #333;
    border-radius: 12px;
    padding: 12px 16px;
    color: #e8e8e8;
    font-size: 15px;
    outline: none;
    resize: none;
    min-height: 48px;
    max-height: 160px;
  }
  #input:focus { border-color: #2563eb; }
  #input::placeholder { color: #555; }
  #send {
    background: #2563eb;
    color: #fff;
    border: none;
    border-radius: 12px;
    padding: 0 20px;
    font-size: 15px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s;
    align-self: flex-end;
    height: 48px;
  }
  #send:hover { background: #1d4ed8; }
  #send:disabled { background: #333; color: #666; cursor: default; }
  .empty-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #444;
    gap: 8px;
  }
  .empty-state h2 { font-size: 20px; color: #666; }
  .empty-state p { font-size: 14px; }

  /* Filter tabs */
  #filters {
    display: flex;
    gap: 6px;
    padding: 10px 24px;
    background: #1a1a1a;
    border-bottom: 1px solid #2a2a2a;
  }
  .filter-btn {
    font-size: 12px;
    padding: 4px 12px;
    border-radius: 20px;
    border: 1px solid #333;
    background: transparent;
    color: #888;
    cursor: pointer;
    transition: all 0.15s;
  }
  .filter-btn:hover { border-color: #555; color: #ccc; }
  .filter-btn.active { background: #2563eb; border-color: #2563eb; color: #fff; }
  .filter-btn.active.text { background: #1d4ed8; border-color: #1d4ed8; }
  .filter-btn.active.images { background: #166534; border-color: #166534; }
  .filter-btn.active.videos { background: #6b21a8; border-color: #6b21a8; }

  /* Lightbox */
  #lightbox {
    display: none;
    position: fixed; inset: 0;
    background: rgba(0,0,0,0.85);
    z-index: 1000;
    align-items: center;
    justify-content: center;
    cursor: zoom-out;
  }
  #lightbox.open { display: flex; }
  #lightbox img { max-width: 90vw; max-height: 90vh; border-radius: 8px; }
</style>
</head>
<body>
<header>
  <h1>Multimodal RAG Chat</h1>
  <span class="badge">GPT-4o mini &middot; Gemini Embeddings 2 &middot; Pinecone</span>
</header>

<div id="filters">
  <button class="filter-btn active" data-type="all">All</button>
  <button class="filter-btn text" data-type="text">📄 Text</button>
  <button class="filter-btn images" data-type="image">🖼️ Images</button>
  <button class="filter-btn videos" data-type="video">🎬 Videos</button>
</div>

<div id="messages">
  <div class="empty-state" id="empty">
    <h2>Ask anything</h2>
    <p>Retrieves from your text, images, and videos in Pinecone</p>
  </div>
</div>

<form id="form">
  <textarea id="input" placeholder="Ask about your content..." rows="1"></textarea>
  <button id="send" type="submit">Send</button>
</form>

<div id="lightbox">
  <img id="lightbox-img" src="" alt="">
</div>

<script>
  const messagesEl = document.getElementById("messages");
  const inputEl = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const emptyEl = document.getElementById("empty");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const history = [];
  let activeFilter = "all";

  // Filter tab logic
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.type;
    });
  });

  lightbox.addEventListener("click", () => lightbox.classList.remove("open"));

  function openLightbox(url) {
    lightboxImg.src = url;
    lightbox.classList.add("open");
  }

  function removeEmpty() {
    const e = document.getElementById("empty");
    if (e) e.remove();
  }

  function renderMediaGrid(sources) {
    const mediaSources = sources.filter(s => (s.type === "image" || s.type === "video") && s.file_url);
    if (mediaSources.length === 0) return null;
    const grid = document.createElement("div");
    grid.className = "media-grid";
    mediaSources.forEach(s => {
      const item = document.createElement("div");
      item.className = "media-item";
      if (s.type === "image") {
        const img = document.createElement("img");
        img.src = s.file_url;
        img.alt = s.source;
        img.title = s.description;
        img.addEventListener("click", () => openLightbox(s.file_url));
        item.appendChild(img);
      } else if (s.type === "video") {
        const vid = document.createElement("video");
        vid.src = s.file_url;
        vid.controls = true;
        vid.preload = "metadata";
        item.appendChild(vid);
      }
      const caption = document.createElement("div");
      caption.className = "media-caption";
      caption.textContent = s.source;
      item.appendChild(caption);
      grid.appendChild(item);
    });
    return grid;
  }

  function addMessage(role, text, sources) {
    removeEmpty();
    const div = document.createElement("div");
    div.className = `msg ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    div.appendChild(bubble);

    if (role === "assistant" && sources && sources.length > 0) {
      // Render media inline
      const grid = renderMediaGrid(sources);
      if (grid) div.appendChild(grid);

      // Source chips
      const sourceRow = document.createElement("div");
      sourceRow.className = "sources";
      sources.forEach(s => {
        const chip = document.createElement("span");
        chip.className = `source-chip ${s.type}`;
        chip.title = s.description + " | Score: " + s.score;
        chip.textContent = `${s.type === "text" ? "📄" : s.type === "image" ? "🖼️" : "🎬"} ${s.source} (${s.score})`;
        sourceRow.appendChild(chip);
      });
      div.appendChild(sourceRow);
    }

    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return bubble;
  }

  function addThinking() {
    removeEmpty();
    const div = document.createElement("div");
    div.className = "msg assistant";
    div.id = "thinking";
    const p = document.createElement("div");
    p.className = "thinking";
    p.textContent = "Searching knowledge base...";
    div.appendChild(p);
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }

  inputEl.addEventListener("input", () => {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
  });

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("form").requestSubmit();
    }
  });

  document.getElementById("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = inputEl.value.trim();
    if (!query) return;

    inputEl.value = "";
    inputEl.style.height = "auto";
    sendBtn.disabled = true;

    addMessage("user", query, []);
    history.push({ role: "user", content: query });

    const thinkingEl = addThinking();

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, history: history.slice(0, -1), filter_type: activeFilter === "all" ? null : activeFilter }),
      });
      const data = await res.json();
      thinkingEl.remove();

      if (data.error) {
        addMessage("assistant", "Error: " + data.error, []);
      } else {
        addMessage("assistant", data.answer, data.sources);
        history.push({ role: "assistant", content: data.answer });
      }
    } catch (err) {
      thinkingEl.remove();
      addMessage("assistant", "Network error: " + err.message, []);
    }

    sendBtn.disabled = false;
    inputEl.focus();
  });
</script>
</body>
</html>"""


@app.route("/media/<content_type>/<path:filename>")
def serve_media(content_type, filename):
    """Serve files from inputs/<type>/ directory."""
    folder = MEDIA_FOLDERS.get(content_type)
    if not folder:
        return "Not found", 404
    directory = INPUTS_DIR / folder
    return send_from_directory(directory, filename)


def embed_query(text: str) -> list:
    response = gemini_client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=3072,
        ),
    )
    return response.embeddings[0].values


def query_pinecone(embedding: list, filter_type: str = None) -> list:
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        return []
    index = pc.Index(PINECONE_INDEX_NAME)
    query_filter = {"type": {"$eq": filter_type}} if filter_type else None
    response = index.query(
        vector=list(embedding),
        top_k=TOP_K,
        filter=query_filter,
        include_metadata=True,
    )
    matches = response.get("matches", [])
    print(f"[PINECONE] {len(matches)} matches returned for query (filter={filter_type})", flush=True)
    results = []
    for m in matches:
        content_type = m.get("metadata", {}).get("type", "text")
        threshold = MIN_SCORE_TEXT if content_type == "text" else MIN_SCORE_MEDIA
        source = m.get("metadata", {}).get("source", "unknown")
        print(f"[SCORE] {source} ({content_type}) score={m['score']:.4f} threshold={threshold} {'PASS' if m['score'] >= threshold else 'FILTERED'}", flush=True)
        if m["score"] < threshold:
            continue

        meta = m.get("metadata", {})
        content_type = meta.get("type", "unknown")
        source = meta.get("source", "unknown")

        # Build a URL if the file exists locally
        file_url = None
        folder = MEDIA_FOLDERS.get(content_type)
        if folder:
            local_path = INPUTS_DIR / folder / source
            if local_path.exists():
                file_url = f"/media/{content_type}/{source}"

        results.append({
            "id": m["id"],
            "score": round(m["score"], 3),
            "type": content_type,
            "source": source,
            "description": meta.get("description", ""),
            "file_url": file_url,
        })
    return results


def build_system_prompt(sources: list) -> str:
    if not sources:
        return (
            "You are a retrieval-only assistant. Your ONLY job is to answer from the retrieved context provided. "
            "No relevant context was found in the knowledge base for this query. "
            "You MUST NOT answer from your own training knowledge. "
            "You MUST NOT provide general information about the topic. "
            "Respond only by telling the user that this topic is not in your knowledge base."
        )

    media_sources = [s for s in sources if s["type"] in ("image", "video") and s["file_url"]]
    context_lines = []
    for i, s in enumerate(sources, 1):
        emoji = {"text": "📄", "image": "🖼️", "video": "🎬"}.get(s["type"], "📎")
        context_lines.append(
            f"{i}. {emoji} [{s['type'].upper()}] \"{s['description']}\"\n"
            f"   Source: {s['source']} | Similarity: {s['score']}"
        )
    context_block = "\n".join(context_lines)

    if media_sources:
        names = ", ".join(f'"{s["source"]}"' for s in media_sources)
        media_note = (
            f"\n\nCRITICAL INSTRUCTION: The file(s) {names} are being rendered directly in the chat UI "
            "as inline images/videos RIGHT NOW — the user can already see them. "
            "Do NOT say you cannot display or show images. Do NOT suggest external websites. "
            "Instead, respond as if you just pulled them up: briefly introduce what's shown "
            "and describe each item based on its description above."
        )
    else:
        media_note = ""

    return (
        "You are a retrieval-only assistant. Answer ONLY from the retrieved context items below. "
        "You MUST NOT use your training knowledge to supplement, extend, or fill gaps in the context. "
        "If the retrieved context does not contain enough information to answer the user's question, "
        "say so explicitly — do not invent an answer.\n\n"
        "Retrieved context:\n"
        "---\n"
        f"{context_block}\n"
        "---"
        f"{media_note}"
    )


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    query = data.get("query", "").strip()
    history = data.get("history", [])
    filter_type = data.get("filter_type")  # "text", "image", "video", or None

    if not query:
        return jsonify({"error": "Empty query"}), 400

    try:
        embedding = embed_query(query)
    except Exception as e:
        return jsonify({"error": f"Embedding failed: {e}"}), 500

    sources = query_pinecone(embedding, filter_type=filter_type)
    system_prompt = build_system_prompt(sources)

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history[-10:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Multimodal RAG Chat",
            },
            json={"model": CHAT_MODEL, "messages": messages},
            timeout=60,
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]
    except requests.HTTPError as e:
        return jsonify({"error": f"LLM error {e.response.status_code}: {e.response.text}"}), 500
    except Exception as e:
        return jsonify({"error": f"LLM call failed: {e}"}), 500

    return jsonify({"answer": answer, "sources": sources})


if __name__ == "__main__":
    print("Starting Multimodal RAG Chat at http://localhost:5000")
    app.run(debug=True, port=5000)
