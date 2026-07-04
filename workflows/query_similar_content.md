# Workflow: Query Similar Content and Generate RAG Answer

## Objective
Given a user's question or a query input (text or image), find the most semantically similar content stored in Pinecone and synthesize a grounded natural language answer using an LLM via OpenRouter.

---

## Required Inputs

| Input | Description | Example |
|---|---|---|
| `query` | Text string OR path to an image | `"What does the Eiffel Tower look like?"` |
| `query_type` | `text` or `image` | `text` |
| `user_question` | The full question to answer (can be same as query or more specific) | `"Tell me everything you know about the Eiffel Tower"` |
| `top_k` | Number of results to retrieve (optional, default 5) | `5` |

---

## Tools Used (in order)

1. `tools/query_pinecone.py` — embed the query and retrieve top-k similar vectors
2. `tools/rag_answer.py` — synthesize an answer from the retrieved context

---

## Steps

### Step 1: Confirm Inputs
- Identify whether the query is a text string or an image file path
- Confirm the Pinecone index has been populated (if the index is empty, tell the user to run the ingest workflow first)
- Clarify if the user wants to restrict results to a specific modality (use `--filter-type text/image/video` if so)

### Step 2: Query Pinecone
```bash
python tools/query_pinecone.py \
    --query "your query text or image path" \
    --type text \
    --top-k 5 \
    > .tmp/query_results.json

# To search only within a specific modality:
python tools/query_pinecone.py \
    --query "your query" \
    --type text \
    --filter-type image \
    --top-k 5 \
    > .tmp/query_results.json

# Image query:
python tools/query_pinecone.py \
    --query path/to/search_image.jpg \
    --type image \
    --top-k 5 \
    > .tmp/query_results.json
```

Always save to `.tmp/query_results.json` before proceeding to Step 3.

### Step 3: Review Results
- Open `.tmp/query_results.json` and check the `score` values
- **If all scores are below 0.60:** Tell the user the index doesn't contain closely related content for this query. Do not proceed to RAG — low-score matches produce hallucinated answers.
- **If scores are between 0.60–0.70:** Proceed but note to the user that confidence is moderate
- **If any score is above 0.70:** Proceed to Step 4 normally

### Step 4: Generate RAG Answer
```bash
python tools/rag_answer.py \
    --question "The user's full question here" \
    --results-json .tmp/query_results.json

# To use a different LLM:
python tools/rag_answer.py \
    --question "..." \
    --results-json .tmp/query_results.json \
    --model "anthropic/claude-3.5-haiku"

# To lower the score threshold (accept more results):
python tools/rag_answer.py \
    --question "..." \
    --results-json .tmp/query_results.json \
    --min-score 0.60
```

The default model is `google/gemini-2.0-flash-001` via OpenRouter. Change with `--model` if you need more capability or a different provider.

### Step 5: Deliver the Answer
- Print the LLM's answer to the user
- If the answer says it lacks information, suggest the user ingest more relevant content and retry

---

## Edge Cases

| Situation | Action |
|---|---|
| Index does not exist | Tell user to run `ingest_content` workflow first |
| No results returned | Index may be empty, or the query has no close matches. Suggest different wording or check that content was ingested. |
| All scores below 0.60 | Do not call `rag_answer.py`. Tell the user the knowledge base doesn't contain relevant content. |
| OpenRouter rate limit | Wait 30 seconds and retry; switch to a different model if the primary is unavailable |
| OpenRouter API error 402 | User needs to add credits to their OpenRouter account |
| LLM says it lacks context | The ingested descriptions were too vague. Re-ingest with better `--description` values. |

---

## Score Interpretation Guide

| Score Range | Meaning | Action |
|---|---|---|
| 0.90 – 1.00 | Near-identical or very closely related | High confidence; proceed to RAG |
| 0.75 – 0.90 | Strongly related | Good confidence; proceed to RAG |
| 0.60 – 0.75 | Somewhat related | Moderate confidence; proceed with caveat |
| Below 0.60 | Weak or unrelated | Skip RAG; inform user the index lacks relevant content |

---

## Notes
- `query_pinecone.py` uses `task_type=RETRIEVAL_QUERY` when embedding text queries. This is a Gemini-specific optimization — do not change it to `RETRIEVAL_DOCUMENT` for query-time embedding.
- The `--min-score` default of 0.70 in `rag_answer.py` acts as a second filter after Pinecone returns results. This means even if Pinecone returns 5 results, only those scoring ≥ 0.70 will be included in the prompt context.
- Cross-modal queries are supported: you can embed a text query and retrieve image/video results, or vice versa. The embedding space is shared across modalities.
