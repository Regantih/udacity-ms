# Project Report - NASA Mission Intelligence (RAG + RAGAS)

## What was built
A complete RAG system over the Apollo 11, Apollo 13 and Challenger documents: an embedding pipeline that fills a persistent ChromaDB collection, a retrieval layer with mission filtering, an LLM client that answers only from the retrieved context and cites it, a RAGAS evaluator, and a Streamlit chat app with real-time quality scores. See `README.md` for usage.

## Key design decisions
1. **Explicit query embeddings.** The pipeline embeds chunks with OpenAI itself and stores the model name in the collection metadata; `rag_client` embeds the query with the *same* model and calls `collection.query(query_embeddings=...)`. This avoids ChromaDB silently falling back to its default MiniLM embedder (a 384-vs-1536 dimension mismatch) and makes Vocareum base URLs work, because the OpenAI client is created by one shared helper (`openai_config.py`).
2. **One configuration module for keys.** `openai_config` resolves key and endpoint (`OPENAI_BASE_URL` > `voc-` prefix > standard OpenAI) and redacts secrets from errors and logs. Nothing else touches key handling.
3. **Chunking.** 500 characters with 100 overlap (CLI defaults) broken at sentence/paragraph boundaries so a chunk is a readable transcript snippet; chunk offsets are stored for traceability. Transcripts are very repetitive, so small chunks keep retrieval precise.
4. **Throughput and cost.** Embeddings are requested 100 texts per API call with exponential back-off; `--update-mode skip` checks existing IDs in one query per batch and makes **zero** API calls for chunks already indexed. Stable IDs (`mission_source_chunk_0001`) make re-runs idempotent.
5. **Retrieval quality.** The retriever over-fetches (3x), sorts by distance, removes near-duplicate chunks (whitespace/case-insensitive fingerprint) and returns the requested top-k; a mission selection becomes a metadata filter.
6. **Grounded answers.** The system prompt restricts the model to the numbered context, requires [Source N] citations, tells it to admit when the documents do not cover a question, and the last 10 turns of history are included for follow-ups. If nothing is retrieved the model is told so instead of guessing.
7. **Evaluation.** Response Relevancy + Faithfulness run in the app (cheap enough per answer). BLEU/ROUGE/context precision need a reference answer, so they run in the batch evaluator when the optional packages are installed. Bad or empty input returns `{"error": ...}` rather than raising; the batch evaluator scores every question independently so one failure never stops the run.
8. **RAGAS 0.4.3 compatibility.** Importing RAGAS fails on current LangChain (VertexAI import path). Rather than editing `site-packages` (lost whenever the environment is rebuilt), `ragas_evaluator` registers a small compatibility shim at import time.

## Challenges and solutions
| Challenge | Solution |
|---|---|
| ChromaDB default embedding function would mismatch OpenAI vectors | store embedding model in collection metadata, always pass query embeddings |
| Vocareum keys require a different base URL | central `openai_config`; tested with `voc-` keys, `OPENAI_BASE_URL` and standard keys |
| RAGAS import error / optional metric packages missing | import shim + metrics built lazily, missing optional packages skipped |
| 19k chunks must embed quickly and cheaply | batched requests, skip mode, retries |
| `\D*` regex style pitfalls / malformed model output | defensive parsing, every function accepts empty or odd input |
| Not leaking the key | redaction helpers, logging filter, tests that grep code, console output and log file |

## Verification performed
* `py_compile` + `ast.parse` on every `.py` file; >100 pytest tests (chunking, pipeline modes, retrieval, filters, dedupe, context formatting, LLM client, RAGAS single/batch/bad input, the Streamlit app through `AppTest`, CLI, secret-leak checks).
* Full-corpus run (12 files, 19,323 chunks) of the real CLI against a local OpenAI-compatible mock, including a second `skip` run (0 embedding calls), `--stats-only`, the batch evaluation CLI and a headless `streamlit run`.
* The mock only replaces the OpenAI HTTP endpoints, so the quality numbers (relevancy / faithfulness) come from the real evaluation run with a live key in the Udacity workspace, reported below.

## Results from the live run

Live Udacity workspace run (2026-12-23), with the live OpenAI API via the workspace key:

- **Embedding:** 12 files, 19,323 chunks (Apollo 11: 6 files / 10,370; Apollo 13: 3 files / 7,789; Challenger: 3 files / 1,164), 19,323 added, 0 errors, processing time 381.92 seconds. `--stats-only` confirmed 19,323 documents in the collection, and a second `--update-mode skip` run skipped all 19,323 existing chunks (0 added) in 0.54 seconds. All runs exited cleanly (`EMBED_EXIT=0`, `STATS_EXIT=0`, `SKIP_EXIT=0`).
- **RAGAS evaluation:** 9/9 questions evaluated, 0 failed (`EVAL_EXIT=0`).

| Metric | Mean | Min | Max | N |
|---|---|---|---|---|
| Faithfulness | 0.8598 | 0.5 | 1.0 | 9 |
| Response Relevancy | 0.7249 | 0.0 | 1.0 | 9 |

| Q | Category | Response Relevancy | Faithfulness |
|---|---|---|---|
| Q1 | overview (Apollo 11) | 0.9687 | 1.0 |
| Q2 | crew (Apollo 11) | 0.9358 | 0.8333 |
| Q3 | timeline (Apollo 11) | 0.9915 | 0.8571 |
| Q4 | technical (Apollo 11) | 0.9205 | 0.5 |
| Q5 | emergency (Apollo 13) | 0.0 | 1.0 |
| Q6 | technical (Apollo 13) | 0.8653 | 0.8571 |
| Q7 | timeline (Apollo 13) | 0.0 | 0.8333 |
| Q8 | disaster analysis (Challenger) | 0.8424 | 0.8571 |
| Q9 | crew (Challenger) | 1.0 | 1.0 |

**Observations:** Answers are well grounded overall (faithfulness mean 0.8598). Response Relevancy is 0.0 for Q5 and Q7, both Apollo 13 questions, which pulls the relevancy mean down even though their faithfulness is 1.0 and 0.8333. Q4 has the lowest faithfulness (0.5). Full per-question answers are in `evaluation_report.json` / `evaluation_report.md`, and the console log is in `live_evaluation_output.txt`.
- **Streamlit `chat.py` smoke test:** started cleanly, health endpoint OK.
