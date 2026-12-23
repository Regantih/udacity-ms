"""RAG client: ChromaDB discovery, semantic retrieval (optional mission filter) and context formatting."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings

import openai_config

logger = logging.getLogger(__name__)

# Mission names shown in the UI -> value stored in the "mission" metadata field
MISSION_OPTIONS: Dict[str, Optional[str]] = {
    "All Missions": None,
    "Apollo 11": "apollo_11",
    "Apollo 13": "apollo_13",
    "Challenger": "challenger",
}
_NO_FILTER_VALUES = {"", "all", "all missions", "any", "none", "*"}

MAX_DOC_CHARS = 1500  # per-document cap when building the LLM context


def _chroma_settings() -> Settings:
    # One consistent Settings object: ChromaDB refuses two clients on one path with different settings
    return Settings(anonymized_telemetry=False)


def _list_collection_names(client) -> List[str]:
    """Collection names across chromadb versions (names or Collection objects)."""
    return [getattr(c, "name", c) for c in client.list_collections()]


def _candidate_directories() -> List[Path]:
    """Directories (cwd and the folder of this file) whose name looks like a ChromaDB store."""
    roots = [Path("."), Path(__file__).resolve().parent]
    found: List[Path] = []
    seen = set()
    for root in roots:
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir() and "chroma" in entry.name.lower() and not entry.name.startswith("."):
                resolved = entry.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(entry)
    return found


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends: Dict[str, Dict[str, str]] = {}

    # Directories that match the criteria (a directory whose name contains "chroma")
    chroma_dirs = _candidate_directories()

    # Loop through each discovered directory
    for directory in chroma_dirs:
        try:
            # Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(path=str(directory), settings=_chroma_settings())

            # Retrieve list of available collections from the database
            collection_names = _list_collection_names(client)

            # Loop through each collection found
            for name in collection_names:
                # Unique key combining directory and collection names
                key = "{}/{}".format(directory.name, name)

                # Document count with fallback for unsupported operations
                try:
                    doc_count = client.get_collection(name).count()
                except Exception:
                    doc_count = "unknown"

                backends[key] = {
                    "directory": str(directory),
                    "collection_name": name,
                    "display_name": "{} / {} ({} docs)".format(directory.name, name, doc_count),
                    "count": str(doc_count),
                }
        except Exception as error:
            # Fallback entry for inaccessible directories, with a truncated error message
            message = openai_config.redact(error)[:60]
            key = "{}/unavailable".format(directory.name)
            backends[key] = {
                "directory": str(directory),
                "collection_name": "",
                "display_name": "{} (error: {})".format(directory.name, message),
                "count": "0",
            }

    return backends


def initialize_rag_system(chroma_dir: str, collection_name: str) -> Tuple[Any, bool, str]:
    """Initialize the RAG system with specified backend (cached for performance)

    Returns `(collection, success, error_message)` - the 3-tuple that `chat.py` unpacks.
    """
    try:
        if not collection_name:
            raise ValueError("No collection selected")
        # Create a chromadb PersistentClient and return the requested collection
        client = chromadb.PersistentClient(path=str(chroma_dir), settings=_chroma_settings())
        collection = client.get_collection(name=collection_name)
        return collection, True, ""
    except Exception as error:
        return None, False, openai_config.redact(error)


def normalize_mission_filter(mission_filter: Optional[str]) -> Optional[str]:
    """Map UI text such as "Apollo 11" / "all" to the stored metadata value (or None = no filter)."""
    if mission_filter is None:
        return None
    text = str(mission_filter).strip().lower()
    if text in _NO_FILTER_VALUES:
        return None
    return re.sub(r"[\s\-]+", "_", text)


def _embedding_model_of(collection) -> str:
    try:
        meta = collection.metadata or {}
        return meta.get("embedding_model") or openai_config.DEFAULT_EMBEDDING_MODEL
    except Exception:
        return openai_config.DEFAULT_EMBEDDING_MODEL


def embed_query(collection, query: str, openai_key: Optional[str] = None) -> Optional[List[float]]:
    """Embed the query with the same OpenAI model the pipeline used for the collection.

    Returns None when no API key is available (the caller then falls back to Chroma's own embedder).
    """
    key = openai_config.resolve_api_key(openai_key)
    if not key:
        return None
    client = openai_config.create_openai_client(key)
    response = client.embeddings.create(model=_embedding_model_of(collection), input=[query])
    return list(response.data[0].embedding)


def _fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.md5(normalized[:400].encode("utf-8")).hexdigest()


def retrieve_documents(collection, query: str, n_results: int = 3,
                       mission_filter: Optional[str] = None,
                       openai_key: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering

    Returns a ChromaDB-style dict (`ids`, `documents`, `metadatas`, `distances`, each a list holding
    one inner list) with duplicate chunks removed and the closest chunks first.
    """
    if collection is None or not isinstance(query, str) or not query.strip():
        return None
    try:
        n_results = max(1, int(n_results))
    except (TypeError, ValueError):
        n_results = 3

    # No filtering by default; build a where-filter only for a real mission selection
    where = None
    mission = normalize_mission_filter(mission_filter)
    if mission:
        where = {"mission": mission}

    # Over-fetch so that after removing duplicates we can still return n_results chunks
    try:
        available = collection.count()
    except Exception:
        available = n_results * 3
    if available == 0:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    fetch_k = max(1, min(max(n_results * 3, n_results + 5), available))

    include = ["documents", "metadatas", "distances"]
    embedding = embed_query(collection, query, openai_key)
    if embedding is not None:
        results = collection.query(query_embeddings=[embedding], n_results=fetch_k, where=where, include=include)
    else:
        results = collection.query(query_texts=[query], n_results=fetch_k, where=where, include=include)

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0] if results.get("distances") else [None] * len(docs)

    rows = []
    for i, doc in enumerate(docs):
        rows.append((
            ids[i] if i < len(ids) else "",
            doc or "",
            (metas[i] if i < len(metas) and metas[i] else {}),
            dists[i] if i < len(dists) else None,
        ))

    # Sort by similarity (smallest distance first; unknown distances last), then drop duplicates
    rows.sort(key=lambda r: (r[3] is None, r[3] if r[3] is not None else 0.0, r[0]))
    seen, unique = set(), []
    for row in rows:
        fingerprint = _fingerprint(row[1])
        if not row[1].strip() or fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(row)
        if len(unique) >= n_results:
            break

    return {
        "ids": [[r[0] for r in unique]],
        "documents": [[r[1] for r in unique]],
        "metadatas": [[r[2] for r in unique]],
        "distances": [[r[3] for r in unique]],
    }


def _pretty(value: Any, fallback: str) -> str:
    text = str(value) if value not in (None, "") else fallback
    return text.replace("_", " ").strip().title()


def format_context(documents: List[str], metadatas: List[Dict], max_doc_chars: int = MAX_DOC_CHARS) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""

    # Header text for the context section
    context_parts = ["Retrieved context from NASA mission documents (cite as [Source N]):"]

    # Loop through paired documents and their metadata using enumeration
    metadatas = metadatas or []
    for i, doc in enumerate(documents, start=1):
        meta = metadatas[i - 1] if i - 1 < len(metadatas) and metadatas[i - 1] else {}

        # Mission / source / category with fallbacks and cleaned-up formatting
        mission = _pretty(meta.get("mission"), "unknown")
        source = str(meta.get("source") or "unknown source")
        category = _pretty(meta.get("document_category"), "general document")

        # Formatted source header with index number
        context_parts.append("--- [Source {}] Mission: {} | Document: {} | Category: {} ---".format(
            i, mission, source, category))

        # Truncate very long documents
        text = (doc or "").strip()
        if len(text) > max_doc_chars:
            text = text[:max_doc_chars].rstrip() + "..."
        context_parts.append(text)

    return "\n".join(context_parts)
