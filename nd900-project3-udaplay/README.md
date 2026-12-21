# nd900-project3-udaplay

**UdaPlay - An AI Research Agent for the Video Game Industry** (Udacity *Agentic AI*, nd900, Project 3: Market Research Agent).

UdaPlay answers video-game questions by searching an internal vector database first, judging whether the retrieved records actually answer the question, and falling back to a Tavily web search when they do not. Every answer is a structured report with citations, and the agent keeps conversation state across turns.

## Repository layout

```
.
├── Udaplay_01_starter_project.ipynb   # Part 1: offline RAG (load games, build persistent ChromaDB, semantic search)
├── Udaplay_02_starter_project.ipynb   # Part 2: tools, state-machine agent, demo queries, memory demos
├── games/                             # 15 JSON game records (001.json ... 015.json)
├── lib/
│   ├── game_store.py                  # NEW: load/format games, shared embedding function, GameVectorStore manager
│   ├── tools.py                       # NEW: retrieve_game, evaluate_retrieval, game_web_search, EvaluationReport
│   ├── udaplay_agent.py               # NEW: UdaPlayAgent state machine, ResearchReport, citations, memory
│   ├── llm.py                         # course LLM client (Vocareum base URL, gpt-4o-mini, structured outputs)
│   ├── state_machine.py, memory.py, agents.py, messages.py, tooling.py, ...  # course agent library
├── run_live_notebooks.py              # executes both notebooks with live keys and saves outputs
├── tests/                             # pytest suite with mocked OpenAI + Tavily (not needed for submission)
├── requirements.txt
└── .env                               # YOUR keys - never commit this file
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt notebook ipykernel
```

Create `.env` in this folder:

```
OPENAI_API_KEY="voc-..."          # Vocareum key from the Udacity Cloud Resources panel
OPENAI_BASE_URL="https://openai.vocareum.com/v1"
TAVILY_API_KEY="tvly-..."         # free key from https://app.tavily.com/home
```

The LLM client and the embedding function both read `OPENAI_BASE_URL` and default to the Vocareum endpoint. The default chat model is `gpt-4o-mini` (Vocareum rejects `gpt-3.5-turbo`).

## Part 1 - Offline RAG

1. Load and validate all `games/*.json` files (`load_games`).
2. Format each record into an embedding text: `[Platform] Name (Year) - Genre. Publisher. Description`.
3. Create a persistent ChromaDB client at `chromadb/` and the collection `udaplay` (cosine space) with OpenAI embeddings.
4. Upsert all 15 games (re-running the notebook does not duplicate documents).
5. Verify with semantic-search queries, a metadata-filtered search, and a persistence check.

## Part 2 - UdaPlay agent

### Tools (`lib/tools.py`)

| Tool | Purpose |
|---|---|
| `retrieve_game(query)` | Semantic search over the `udaplay` collection; returns Name, Platform, YearOfRelease, Genre, Publisher, Description, similarity and source record. |
| `evaluate_retrieval(question, retrieved_docs)` | LLM-as-judge that returns a structured `EvaluationReport` (`useful`, `confidence`, `description`). |
| `game_web_search(question)` | Tavily web search returning an answer summary and results with URLs for citation. |

### Workflow (`lib/udaplay_agent.py`)

The `UdaPlayAgent` is an explicit state machine built on the course `lib.state_machine`, with each tool as a node:

```
entry -> prepare -> retrieve -> evaluate --+--> answer -> remember -> end
                                           |                ^
                                           +--> web_search -+
```

* **prepare** - resolves follow-up questions ("it", "that game") using the session's conversation history and recalls relevant long-term memories.
* **retrieve** - `retrieve_game` on the internal database.
* **evaluate** - `evaluate_retrieval`; routes to `answer` if useful, otherwise to `web_search`.
* **web_search** - `game_web_search` fallback.
* **answer** - produces a structured `ResearchReport` (answer, reasoning, confidence, citations). Internal answers cite dataset records such as `games/006.json`; web answers cite page URLs.
* **remember** - stores web-derived findings in the persistent `udaplay_long_term_memory` collection.

Conversation state is kept per `session_id` using the course `ShortTermMemory`.

### Demo queries

| Query | Expected path |
|---|---|
| When was Pokemon Gold and Silver released? | internal database (1999, Game Boy Color) |
| Which one was the first 3D platformer Mario game? | internal database (Super Mario 64, 1996) |
| Was Mortal Kombat X released for PlayStation 5? | evaluate -> web search fallback, answer cites URL |
| Follow-ups in one session: "And which platform was it released on?", "Who published that game?" | multi-turn memory |
| Mortal Kombat X again in a new session | answered from long-term memory |

## Running

Run the notebooks in order from this folder, or execute both and save outputs with:

```bash
python run_live_notebooks.py --fresh-db
```

## Tests

```bash
pip install pytest
python -m pytest
```

The tests use a deterministic local embedding function and mocked OpenAI/Tavily clients, so they need no API keys or network.

## Submission

Submit both notebooks **with outputs**, the `lib/` folder, `games/`, `requirements.txt` and this README. Do **not** include `.env`.
