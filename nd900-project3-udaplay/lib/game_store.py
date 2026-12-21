"""
UdaPlay - Part 1 helpers: offline RAG over the video-game JSON dataset.

This module provides a small, reusable vector-store manager for the UdaPlay
project:

* ``load_games`` / ``format_game_document`` - read and format ``games/*.json``.
* ``get_embedding_function`` - the OpenAI embedding function used by BOTH
  notebooks (routed through ``OPENAI_BASE_URL`` so Vocareum keys work).
* ``GameVectorStore`` - wraps a persistent ChromaDB collection (``udaplay`` in
  ``chromadb/``) with indexing, semantic search and pretty printing.

Part 2 imports the same constants so the agent reads exactly the database that
Part 1 builds.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions

# Contract between Part 1 and Part 2 (see the starter notebook comments).
CHROMA_PATH = "chromadb"
COLLECTION_NAME = "udaplay"
LONG_TERM_MEMORY_COLLECTION = "udaplay_long_term_memory"
GAMES_DIR = "games"
DEFAULT_BASE_URL = "https://openai.vocareum.com/v1"
EMBEDDING_MODEL = "text-embedding-ada-002"

REQUIRED_FIELDS = ["Name", "Platform", "Genre", "Publisher", "Description", "YearOfRelease"]


def get_embedding_function(api_key: Optional[str] = None, base_url: Optional[str] = None):
    """Return the OpenAI embedding function shared by Part 1 and Part 2."""
    kwargs = {"api_base": base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
              "model_name": EMBEDDING_MODEL}
    if api_key:
        kwargs["api_key"] = api_key
    else:  # read the key from the environment at call time (nothing stored on disk)
        kwargs["api_key_env_var"] = "OPENAI_API_KEY"
    return embedding_functions.OpenAIEmbeddingFunction(**kwargs)


def load_games(data_dir: str = GAMES_DIR) -> List[Dict[str, Any]]:
    """Load every ``*.json`` game file in ``data_dir`` (sorted by file name).

    Each returned dict is the original game record plus ``id`` (the file name
    without extension, e.g. ``"006"``) and ``file`` (e.g. ``"006.json"``).
    Invalid files are skipped with a warning rather than aborting the load.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Game data directory not found: {data_dir}")

    games: List[Dict[str, Any]] = []
    for file_name in sorted(os.listdir(data_dir)):
        if not file_name.endswith(".json"):
            continue
        file_path = os.path.join(data_dir, file_name)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                game = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[load_games] Skipping {file_name}: {exc}")
            continue
        missing = [k for k in REQUIRED_FIELDS if k not in game]
        if missing:
            print(f"[load_games] Skipping {file_name}: missing fields {missing}")
            continue
        game = dict(game)
        game["id"] = os.path.splitext(file_name)[0]
        game["file"] = file_name
        games.append(game)
    return games


def format_game_document(game: Dict[str, Any]) -> str:
    """Turn a game record into the text that gets embedded and indexed."""
    return (
        f"[{game['Platform']}] {game['Name']} ({game['YearOfRelease']}) - "
        f"Genre: {game['Genre']}. Publisher: {game['Publisher']}. "
        f"{game['Description']}"
    )


def game_metadata(game: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata stored next to each vector (Chroma only accepts scalar values)."""
    meta = {k: game[k] for k in REQUIRED_FIELDS}
    meta["Source"] = f"UdaPlay internal game database (games/{game.get('file', game.get('id', '') + '.json')})"
    return meta


class GameVectorStore:
    """Reusable manager for the persistent UdaPlay ChromaDB collection."""

    def __init__(
        self,
        path: str = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        embedding_function=None,
        client=None,
    ):
        self.path = path
        self.collection_name = collection_name
        self.client = client or chromadb.PersistentClient(path=path)
        self.embedding_function = embedding_function or get_embedding_function()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ index
    def index_games(self, games: List[Dict[str, Any]], reset: bool = False) -> int:
        """Embed and upsert all games. ``upsert`` makes re-running Part 1 safe."""
        if reset and self.count() > 0:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
        if not games:
            return self.count()
        self.collection.upsert(
            ids=[g["id"] for g in games],
            documents=[format_game_document(g) for g in games],
            metadatas=[game_metadata(g) for g in games],
        )
        return self.count()

    def count(self) -> int:
        return self.collection.count()

    def list_collections(self) -> List[str]:
        names = []
        for c in self.client.list_collections():
            names.append(c if isinstance(c, str) else c.name)
        return names

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        n_results: int = 3,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic search. Returns a list of result dicts ordered by similarity."""
        if not query or not query.strip():
            return []
        n_results = max(1, min(n_results, max(self.count(), 1)))
        kwargs: Dict[str, Any] = dict(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where
        raw = self.collection.query(**kwargs)
        return normalize_results(raw)

    def all_games(self) -> List[Dict[str, Any]]:
        data = self.collection.get(include=["documents", "metadatas"])
        rows = []
        for doc_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            rows.append({"id": doc_id, "document": doc, **(meta or {})})
        return sorted(rows, key=lambda r: r["id"])


def normalize_results(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten a Chroma query result into a list of dicts with a similarity score."""
    results: List[Dict[str, Any]] = []
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0] if raw.get("distances") else [None] * len(ids)
    for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        item = {
            "id": doc_id,
            "Name": meta.get("Name"),
            "Platform": meta.get("Platform"),
            "YearOfRelease": meta.get("YearOfRelease"),
            "Genre": meta.get("Genre"),
            "Publisher": meta.get("Publisher"),
            "Description": meta.get("Description"),
            "Source": meta.get("Source", "UdaPlay internal game database"),
            "document": doc,
            "distance": round(float(dist), 4) if dist is not None else None,
            "similarity": round(1.0 - float(dist), 4) if dist is not None else None,
        }
        for k, v in meta.items():  # keep extra metadata (e.g. long-term memory fields)
            item.setdefault(k, v)
        results.append(item)
    return results


def format_search_results(query: str, results: List[Dict[str, Any]]) -> str:
    """Human-readable rendering of semantic-search results for notebook output."""
    lines = [f'Query: "{query}"']
    if not results:
        lines.append("  (no results)")
    for rank, r in enumerate(results, start=1):
        sim = f"{r['similarity']:.3f}" if r.get("similarity") is not None else "n/a"
        lines.append(
            f"  {rank}. {r['Name']} | {r['Platform']} | {r['YearOfRelease']} | "
            f"{r.get('Genre')} | similarity={sim} | id={r['id']}"
        )
    return "\n".join(lines)
