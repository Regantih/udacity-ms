# NASA Mission Intelligence - RAG Chat System with RAGAS Evaluation

A Retrieval-Augmented Generation (RAG) chat application that answers questions about the **Apollo 11**, **Apollo 13** and **Space Shuttle Challenger (STS-51L)** missions from NASA transcripts and technical documents, and scores every answer in real time with **RAGAS**.

```
 NASA text files ──► embedding_pipeline.py ──► ChromaDB (persistent, OpenAI embeddings)
                                                    │
 user question ──► chat.py (Streamlit) ──► rag_client.py: embed query ► top-k search ► mission filter
                        │                         ► de-duplicate ► sort ► format_context (numbered sources)
                        ├──► llm_client.py: NASA-expert system prompt + context + history ► OpenAI chat model
                        └──► ragas_evaluator.py: Response Relevancy + Faithfulness (+ BLEU/ROUGE/precision) ► sidebar
```

## Project structure

| File | Purpose |
|---|---|
| `embedding_pipeline.py` | CLI: chunking (`--chunk-size`/`--chunk-overlap`), batched OpenAI embeddings, metadata, `--update-mode skip/update/replace`, `--chroma-dir`, `--collection-name`, `--stats-only` |
| `rag_client.py` | ChromaDB backend discovery, `initialize_rag_system`, top-k retrieval with optional mission filter, de-duplication + ranking, `format_context` |
| `llm_client.py` | OpenAI chat wrapper: NASA-expert system prompt that cites sources, context injection, conversation history |
| `ragas_evaluator.py` | RAGAS metrics for one answer (`evaluate_response_quality`) and for a batch with an aggregate summary (`evaluate_batch`) |
| `chat.py` | Streamlit UI: collection, API key, **model selection**, **mission selection**, retrieval size, answers with sources and **real-time scores** |
| `openai_config.py` | Single place for API key / base-URL handling (Vocareum + standard OpenAI) and secret redaction |
| `run_evaluation.py` | Batch evaluation over `test_questions.json` writing `evaluation_report.json` / `.md` |
| `test_questions.json`, `evaluation_dataset.txt` | 9 evaluation questions in 6 categories with expected responses |
| `tests/` | 100+ unit / end-to-end tests that run against a local mock OpenAI server (no network, no key needed) |
| `REPORT.md` | Design decisions, challenges and results |

## 1. Setup

```bash
pip install -r requirements.txt            # pinned versions (chromadb 1.5.7, openai 2.31.0, ragas 0.4.3, streamlit 1.56.0 ...)
export OPENAI_API_KEY="<your key>"         # Udacity budget keys start with voc-
```

**API keys and endpoints (handled automatically in `openai_config.py`)**

| Situation | Endpoint used |
|---|---|
| `OPENAI_BASE_URL` (or legacy `OPENAI_API_BASE`) is set | that URL (always wins) |
| key starts with `voc-` (Udacity / Vocareum) | `https://openai.vocareum.com/v1` |
| any other key | standard OpenAI endpoint |

The key is read from `--openai-key` / the Streamlit field / `OPENAI_API_KEY`. It is **never hard-coded, printed or logged**: exceptions go through `safe_error()`, a logging filter masks anything shaped like `sk-...` / `voc-...`, and a test scans the whole code base and the logs for leaks. Prefer the environment variable over `--openai-key` so the key does not end up in your shell history.

**RAGAS 0.4.3 / VertexAI import problem:** the README of the starter asks you to patch `site-packages/ragas/llms/base.py` with `sed`. This solution does it for you at import time (`ragas_evaluator._install_vertexai_compat_shim` registers the classes from `langchain-google-vertexai` under the old import path), so **no manual edit is needed**. If you already applied the `sed` fix, the shim does nothing.

## 2. Build the vector database (embedding pipeline)

```bash
python embedding_pipeline.py --data-path ./data_text --chroma-dir ./chroma_db_openai --collection-name nasa_space_missions_text
```

Useful options

| Option | Default | Meaning |
|---|---|---|
| `--chunk-size` / `--chunk_size` | 500 | maximum characters per chunk |
| `--chunk-overlap` / `--chunk_overlap` | 100 | characters shared by neighbouring chunks |
| `--update-mode` | skip | `skip` keeps existing chunks (re-runs cost nothing), `update` re-embeds and overwrites, `replace` deletes a file's old chunks first (use after edits) |
| `--batch-size` | 50 | chunks per ChromaDB write |
| `--stats-only` | off | print collection statistics (per mission / category / type) and exit - no key needed |
| `--delete-source <pattern>` | | delete chunks whose source name contains the pattern |
| `--test-query "..."` | | run a sample query after processing |
| `--embedding-model` | text-embedding-3-small | model stored in the collection metadata and reused for queries |

What it does: scans `apollo11/`, `apollo13/`, `challenger/` (a `--data-path` that contains `data_text/` also works) → chunks at sentence boundaries with overlap → embeds chunks in **batches of 100 per API request** with retry/back-off → stores text, vectors and metadata (`source`, `file_path`, `mission`, `data_type`, `document_category`, `chunk_index`, `total_chunks`, offsets ...) under stable IDs `mission_source_chunk_0001`. The full corpus is ~19,300 chunks (about 1.5 M tokens, cents of embedding cost) and takes a few minutes.

## 3. Run the chat app

```bash
streamlit run chat.py
```

Choose the collection, paste your key (pre-filled from `OPENAI_API_KEY`), pick the **model** and the **mission** (All / Apollo 11 / Apollo 13 / Challenger), set how many chunks to retrieve, ask questions. Each answer shows an expandable **Retrieved sources** list and the sidebar shows the RAGAS **Response Relevancy** and **Faithfulness** scores (green ≥ 0.8, orange ≥ 0.6, red below) for the last answer. Evaluation can be switched off to save budget.

## 4. Evaluate the system

```bash
python run_evaluation.py --dataset test_questions.json --use-mission-filter
# -> evaluation_report.json + evaluation_report.md (per-question scores + aggregate mean/min/max)
```

`evaluation_dataset.txt` / `test_questions.json` hold 9 questions (overview, crew, timeline, technical, emergency, disaster analysis) with expected responses. The expected response is used as the reference for the optional BLEU / ROUGE / context-precision metrics. Those need extra packages: `pip install -r requirements-optional.txt`; without them the two core metrics still run.

Programmatic use:

```python
from ragas_evaluator import evaluate_response_quality, evaluate_batch
evaluate_response_quality("What happened on Apollo 13?", answer, [chunk1, chunk2])
# {'response_relevancy': 0.93, 'faithfulness': 0.88}   or   {'error': '...'}  for bad input
```

## 5. Tests (no API key and no network required)

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

The tests start a local OpenAI-compatible mock server (`tests/mock_openai_server.py`) and run the **real** chunking, **real** NASA text, **real** ChromaDB, **real** openai / langchain-openai / RAGAS 0.4.3 clients and the **real** Streamlit app (Streamlit's `AppTest` harness) against it.

## Rubric map

| Rubric area | Where |
|---|---|
| LLM client: model, NASA-expert system prompt with citations, context, history | `llm_client.py` |
| RAG client: ChromaDB connection, configurable top-k, mission filter, formatted context with separators/sources, dedupe/sort | `rag_client.py` |
| Embedding pipeline: configurable chunking + overlap, OpenAI embeddings, metadata, update modes, CLI, stats | `embedding_pipeline.py` |
| RAGAS: Response Relevancy + Faithfulness (+ BLEU / ROUGE / precision), single + batch, bad-input handling | `ragas_evaluator.py` |
| Streamlit chat: model + mission selection, answers, real-time scores | `chat.py` |
| Evaluation dataset (>= 5 questions, categories, expected responses) + report | `evaluation_dataset.txt`, `test_questions.json`, `run_evaluation.py`, `REPORT.md` |
| End-to-end test | `tests/` (and the commands above) |

## Troubleshooting

* **"No ChromaDB backends found"** - run `embedding_pipeline.py` first; the app looks for folders whose name contains `chroma` next to `chat.py` / in the working directory.
* **401 / invalid key** - check the key; `voc-` keys only work with the Vocareum endpoint (selected automatically unless `OPENAI_BASE_URL` points elsewhere).
* **Dimension / embedding errors** - the collection must be queried with the same embedding model it was built with; the model is stored in the collection metadata, so just rebuild with `--update-mode replace` if you change `--embedding-model`.
* **RAGAS returns an error dict** - the evaluator LLM call failed (budget, rate limit); the chat still works and shows the error in the sidebar.
