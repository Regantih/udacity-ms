"""
UdaPlay - Part 2 tools.

Three tools power the agent workflow:

1. ``retrieve_game``      - semantic search over the internal ChromaDB collection.
2. ``evaluate_retrieval`` - LLM-as-judge that decides whether the retrieved
   documents are sufficient to answer the question (structured ``EvaluationReport``).
3. ``game_web_search``    - Tavily web search used as a fallback, returning URLs
   so the final answer can cite its sources.

``UdaPlayTools`` bundles the tools with their dependencies (collection, LLM,
Tavily client) so they can be injected in tests and configured once in the
notebook. Each method is also exposed as a ``lib.tooling.Tool`` through
``as_tools()`` so the tools integrate with the course's agent library.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from lib.game_store import normalize_results
from lib.llm import DEFAULT_MODEL, LLM
from lib.messages import SystemMessage, UserMessage
from lib.tooling import Tool


# --------------------------------------------------------------------------- #
# Structured outputs
# --------------------------------------------------------------------------- #
class EvaluationReport(BaseModel):
    """Structured judgement of whether retrieved documents answer the question."""

    useful: bool = Field(
        description=(
            "True only if the retrieved documents contain the specific facts needed "
            "to answer the question completely and directly."
        )
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in this judgement, from 0.0 (none) to 1.0 (certain).",
    )
    description: str = Field(
        description=(
            "Detailed explanation of the evaluation: which documents are relevant, "
            "what facts they provide, and what is missing, so an action "
            "(accept or fall back to web search) can be taken."
        )
    )


EVALUATION_SYSTEM_PROMPT = (
    "You are a strict retrieval evaluator for a video-game research assistant. "
    "Your task is to evaluate if the documents are enough to respond the query. "
    "Give a detailed explanation, so it's possible to take an action to accept it or not.\n"
    "Rules:\n"
    "- useful = true ONLY when the documents explicitly contain the facts needed to answer "
    "the question (e.g. the exact game, and the release year / platform / publisher asked about).\n"
    "- If the game mentioned in the question is not among the documents, useful = false, even if "
    "similar games are present.\n"
    "- If the question asks about a specific platform, edition or fact that the documents do not "
    "state, useful = false.\n"
    "- Do not use outside knowledge to fill gaps; judge only the documents provided.\n"
    "- confidence is your certainty in the judgement (0.0 - 1.0)."
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _coerce_docs(retrieved_docs: Union[str, List[Any], Dict[str, Any], None]) -> List[Any]:
    """Accept docs as a list, a JSON string, or a dict wrapping a list."""
    if retrieved_docs is None:
        return []
    if isinstance(retrieved_docs, str):
        try:
            retrieved_docs = json.loads(retrieved_docs)
        except json.JSONDecodeError:
            return [retrieved_docs]
    if isinstance(retrieved_docs, dict):
        for key in ("results", "documents", "retrieved_docs"):
            if key in retrieved_docs and isinstance(retrieved_docs[key], list):
                return retrieved_docs[key]
        return [retrieved_docs]
    return list(retrieved_docs)


def _doc_to_text(doc: Any) -> str:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        if doc.get("document"):
            extra = ""
            if doc.get("similarity") is not None:
                extra = f" (similarity={doc['similarity']})"
            src = f" [source: {doc['Source']}]" if doc.get("Source") else ""
            return f"{doc['document']}{extra}{src}"
        return json.dumps(doc, ensure_ascii=False)
    return str(doc)


# --------------------------------------------------------------------------- #
# Tool bundle
# --------------------------------------------------------------------------- #
class UdaPlayTools:
    """Holds the dependencies of the three UdaPlay tools."""

    def __init__(
        self,
        collection=None,
        llm: Optional[LLM] = None,
        tavily_client=None,
        n_results: int = 3,
        model: str = DEFAULT_MODEL,
    ):
        self.collection = collection
        self.llm = llm
        self.tavily_client = tavily_client
        self.n_results = n_results
        self.model = model

    # lazy dependencies -----------------------------------------------------
    def _get_llm(self) -> LLM:
        if self.llm is None:
            self.llm = LLM(model=self.model, temperature=0.0)
        return self.llm

    def _get_tavily(self):
        if self.tavily_client is None:
            from tavily import TavilyClient

            api_key = os.getenv("TAVILY_API_KEY")
            if not api_key:
                raise RuntimeError("TAVILY_API_KEY is not set")
            self.tavily_client = TavilyClient(api_key=api_key)
        return self.tavily_client

    # ------------------------------------------------------------ tool 1
    def retrieve_game(self, query: str, n_results: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Semantic search: Finds most relevant results in the vector DB.
        args:
        - query: a question about game industry.

        You'll receive results as list. Each element contains:
        - Platform: like Game Boy, PlayStation 5, Xbox 360...
        - Name: Name of the Game
        - YearOfRelease: Year when that game was released for that platform
        - Description: Additional details about the game
        """
        if self.collection is None:
            raise RuntimeError("retrieve_game: no vector DB collection configured")
        if not query or not str(query).strip():
            return []
        k = n_results or self.n_results
        k = max(1, min(int(k), max(self.collection.count(), 1)))
        raw = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return normalize_results(raw)

    # ------------------------------------------------------------ tool 2
    def evaluate_retrieval(
        self,
        question: str,
        retrieved_docs: Union[str, List[Any], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Based on the user's question and on the list of retrieved documents,
        it will analyze the usability of the documents to respond to that question.
        args:
        - question: original question from user
        - retrieved_docs: retrieved documents most similar to the user query in the Vector Database
        The result includes:
        - useful: whether the documents are useful to answer the question
        - description: description about the evaluation result
        """
        docs = _coerce_docs(retrieved_docs)
        if not docs:
            report = EvaluationReport(
                useful=False,
                confidence=1.0,
                description="No documents were retrieved from the internal database.",
            )
            return report.model_dump()

        docs_text = "\n".join(f"{i}. {_doc_to_text(d)}" for i, d in enumerate(docs, start=1))
        messages = [
            SystemMessage(content=EVALUATION_SYSTEM_PROMPT),
            UserMessage(
                content=(
                    f"# Question:\n{question}\n\n"
                    f"# Retrieved documents:\n{docs_text}\n\n"
                    "Evaluate whether these documents are enough to respond to the question."
                )
            ),
        ]
        try:
            report = self._get_llm().invoke_structured(messages, EvaluationReport)
        except Exception as exc:  # network / parsing failure -> be conservative, fall back to web
            report = EvaluationReport(
                useful=False,
                confidence=0.0,
                description=f"Evaluation failed ({type(exc).__name__}: {exc}); treating retrieval as insufficient.",
            )
        return report.model_dump()

    # ------------------------------------------------------------ tool 3
    def game_web_search(self, question: str, max_results: int = 5) -> Dict[str, Any]:
        """
        Web search: searches the web with Tavily when the vector DB results aren't good enough.
        args:
        - question: a question about game industry.

        Returns the search results, including each page's URL, so the answer can cite its source.
        """
        try:
            client = self._get_tavily()
            search_result = client.search(
                query=question,
                search_depth="advanced",
                include_answer=True,
                include_raw_content=False,
                include_images=False,
                max_results=max_results,
            )
        except Exception as exc:
            return {
                "question": question,
                "answer": "",
                "results": [],
                "error": f"{type(exc).__name__}: {exc}",
                "search_metadata": {"timestamp": datetime.now().isoformat(), "query": question},
            }

        results = []
        for item in search_result.get("results", []) or []:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": item.get("score"),
                }
            )
        return {
            "question": question,
            "answer": search_result.get("answer") or "",
            "results": results,
            "search_metadata": {
                "timestamp": datetime.now().isoformat(),
                "query": question,
                "engine": "tavily",
            },
        }

    # ------------------------------------------------------------ integration
    def as_tools(self) -> List[Tool]:
        """Expose the three tools as course-library Tool objects."""
        return [
            Tool(self.retrieve_game, name="retrieve_game"),
            Tool(self.evaluate_retrieval, name="evaluate_retrieval"),
            Tool(self.game_web_search, name="game_web_search"),
        ]
